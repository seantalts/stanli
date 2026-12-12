// One-op lists per density: value and every parameter gradient must match
// an in-process var-path evaluation of the same call, bitwise.
#include "density_ops.hpp"
#include "expect.hpp"
#include "oplist.hpp"

#include <stanli/density_registry.hpp>
#include <stanli/function_registry.hpp>
#include "oplist.hpp"
#include <stanli/optable.hpp>

#include <stan/math.hpp>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>
#include <functional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

static void expect_nan(const std::string& what, double got, double want) {
  if (!std::isnan(got) || !std::isnan(want)) {
    ++failures;
    std::printf("FAIL %-32s got %.17g want %.17g\n", what.c_str(), got, want);
  }
}
// For comparisons across different instantiation activity. Kernels bind every
// argument as rvar; a reference with data (double) arguments makes stan-math
// take different to_ref_if caching paths, which reassociates shared
// subexpressions. The recorder itself is exact (see the same-activity bitwise
// checks); this bounds the all-rvar evaluation-order divergence.
static void expect_close(const std::string& what, double got, double want) {
  const double tol = 1e-13 * (std::abs(want) > 1 ? std::abs(want) : 1.0);
  if (std::abs(got - want) > tol) {
    ++failures;
    std::printf("FAIL %-32s got %.17g want %.17g (tol %g)\n", what.c_str(), got,
                want, tol);
  }
}

static std::vector<double> ys{1.3, -0.4, 2.2, 0.1, -1.7};
static std::vector<double> pos{0.9, 1.7, 0.35, 2.4, 1.1};
static std::vector<double> unit{0.2, 0.5, 0.75, 0.9, 0.33};
static const int N = 5;

// ---- elementwise variant (bit 6) -------------------------------------------
// The fused elementwise op against the N scalar lane ops it replaces: INDEX
// each vector argument per lane, run the scalar density with the same
// mask/propto bits, SET_INDEX the lp into a threaded vector, SUM_VEC. That is
// the shape that lowering once emitted for a per-observation loop, so values,
// per-element lps, and every gradient must match bitwise.
struct EltRun {
  double value;
  std::vector<double> out;
  std::vector<double> grad;
};

static EltRun run_elt_fused(uint16_t opcode, uint8_t variant, int64_t n,
                            const std::vector<std::vector<double>>& vals,
                            const std::vector<bool>& params,
                            std::vector<int> idata) {
  using namespace stanli;
  OpList g;
  std::vector<int> slots;
  int64_t n_par = 0;
  for (size_t i = 0; i < vals.size(); ++i) {
    slots.push_back(g.add_slot((int64_t)vals[i].size(), params[i]));
    if (params[i]) n_par += (int64_t)vals[i].size();
  }
  const int out = g.add_slot(n, false);
  const int lp = g.add_slot(1, false);
  stanli::Op op;
  op.opcode = opcode;
  op.variant = (uint8_t)(variant | 0x40u);
  op.out = out;
  for (int s : slots) op.in[op.n_in++] = s;
  if (!idata.empty()) {
    g.idata_pool.push_back(std::move(idata));
    op.idata = g.idata_pool.back().data();
    op.n_idata = (int64_t)g.idata_pool.back().size();
  }
  g.ops.push_back(op);
  g.add_op(OP_SUM_VEC, {out}, lp);
  g.result_slot = lp;

  OpListRunner ex(std::move(g));
  for (size_t i = 0; i < vals.size(); ++i)
    for (size_t j = 0; j < vals[i].size(); ++j)
      ex.value_ptr(slots[i])[j] = vals[i][j];
  EltRun r;
  r.grad.assign(n_par, 0.0);
  r.value = ex.gradient(r.grad.data());
  r.out.assign(ex.value_ptr(out), ex.value_ptr(out) + n);
  return r;
}

static EltRun run_elt_lanes(
    uint16_t opcode, uint8_t variant, int64_t n,
    const std::vector<std::vector<double>>& vals,
    const std::vector<bool>& params,
    const std::function<std::vector<int>(int64_t)>& lane_idata) {
  using namespace stanli;
  OpList g;
  std::vector<int> slots;
  int64_t n_par = 0;
  for (size_t i = 0; i < vals.size(); ++i) {
    slots.push_back(g.add_slot((int64_t)vals[i].size(), params[i]));
    if (params[i]) n_par += (int64_t)vals[i].size();
  }
  int vec = g.add_slot(n, false);
  for (int64_t i = 0; i < n; ++i) {
    std::vector<int> args;
    for (int s : slots) {
      if (g.slots[s].len == 1) {
        args.push_back(s);
      } else {
        const int e = g.add_slot(1, false);
        g.add_op(OP_INDEX, {s}, e, {(int)i});
        args.push_back(e);
      }
    }
    const int fi = g.add_slot(1, false);
    stanli::Op op;
    op.opcode = opcode;
    op.variant = variant;
    op.out = fi;
    for (int s : args) op.in[op.n_in++] = s;
    if (lane_idata) {
      auto id = lane_idata(i);
      if (!id.empty()) {
        g.idata_pool.push_back(std::move(id));
        op.idata = g.idata_pool.back().data();
        op.n_idata = (int64_t)g.idata_pool.back().size();
      }
    }
    g.ops.push_back(op);
    const int next = g.add_slot(n, false);
    g.add_op(OP_SET_INDEX, {vec, fi}, next, {(int)i});
    vec = next;
  }
  const int lp = g.add_slot(1, false);
  g.add_op(OP_SUM_VEC, {vec}, lp);
  g.result_slot = lp;

  OpListRunner ex(std::move(g));
  for (size_t i = 0; i < vals.size(); ++i)
    for (size_t j = 0; j < vals[i].size(); ++j)
      ex.value_ptr(slots[i])[j] = vals[i][j];
  EltRun r;
  r.grad.assign(n_par, 0.0);
  r.value = ex.gradient(r.grad.data());
  r.out.assign(ex.value_ptr(vec), ex.value_ptr(vec) + n);
  return r;
}

static void check_elt(
    const std::string& tag, uint16_t opcode, uint8_t variant, int64_t n,
    const std::vector<std::vector<double>>& vals,
    const std::vector<bool>& params, std::vector<int> fused_idata = {},
    const std::function<std::vector<int>(int64_t)>& lane_idata = nullptr) {
  const EltRun f =
      run_elt_fused(opcode, variant, n, vals, params, std::move(fused_idata));
  const EltRun l = run_elt_lanes(opcode, variant, n, vals, params, lane_idata);
  expect_eq(tag + " lp", f.value, l.value);
  for (int64_t i = 0; i < n; ++i)
    expect_eq(tag + " out" + std::to_string(i), f.out[i], l.out[i]);
  for (size_t i = 0; i < f.grad.size(); ++i)
    expect_eq(tag + " g" + std::to_string(i), f.grad[i], l.grad[i]);
}

// Arguments for a reference call: an active input is a var (vector or
// scalar), an inactive one data, matching the activity that the op list gives
// it.
struct DensityArgs {
  using VecV = Eigen::Matrix<stan::math::var, -1, 1>;
  std::vector<std::vector<double>> vals;
  std::vector<bool> active;
  std::vector<VecV> vars;
  DensityArgs(std::vector<std::vector<double>> v, std::vector<bool> a)
      : vals(std::move(v)), active(std::move(a)), vars(vals.size()) {
    for (size_t k = 0; k < vals.size(); ++k)
      if (active[k]) {
        vars[k].resize((Eigen::Index)vals[k].size());
        for (size_t i = 0; i < vals[k].size(); ++i)
          vars[k]((Eigen::Index)i) = vals[k][i];
      }
  }
  void need(int k, bool want_active) const {
    if (active[(size_t)k] != want_active)
      throw std::logic_error("reference binds argument " + std::to_string(k) +
                             " with the wrong activity");
  }
  const VecV& v(int k) const { return need(k, true), vars[(size_t)k]; }
  stan::math::var s(int k) const { return need(k, true), vars[(size_t)k](0); }
  Eigen::Map<Eigen::VectorXd> d(int k) {
    need(k, false);
    return {vals[(size_t)k].data(), (Eigen::Index)vals[(size_t)k].size()};
  }
  double x(int k) const { return need(k, false), vals[(size_t)k][0]; }
};

// With a true value, the value is held to it within max_ulp instead of to
// Stan Math's value: a summed density adds its elements' terms pairwise,
// where Stan Math adds each part over all the elements first.
struct TrueValue {
  double value;
  uint64_t max_ulp;
};

// One density op through the Executor against `ref`, bitwise: the value and
// the gradient of every active input, in slot order.
template <class Ref>
static void check_density(const std::string& tag, uint16_t opcode,
                          const std::vector<std::vector<double>>& vals,
                          const std::vector<bool>& active,
                          const std::vector<int>& idata, Ref ref,
                          const TrueValue* truth = nullptr,
                          uint64_t grad_ulp = 0) {
  const auto r = stanli::testutil::run_density(opcode, vals, active, idata);
  DensityArgs args(vals, active);
  stan::math::var lp = ref(args);
  lp.grad();
  if (truth != nullptr)
    expect_ulp_measured("test_densities", tag + " value", r.value, truth->value,
                        truth->max_ulp);
  else
    expect_eq(tag + " value", r.value, lp.val());
  size_t g = 0;
  for (size_t k = 0; k < vals.size(); ++k)
    if (active[k])
      for (Eigen::Index i = 0; i < args.vars[k].size(); ++i, ++g) {
        const std::string gname =
            tag + " d" + std::to_string(k) + "[" + std::to_string(i) + "]";
        if (grad_ulp > 0)
          expect_ulp(gname, r.grad[g], args.vars[k](i).adj(), grad_ulp);
        else
          expect_eq(gname, r.grad[g], args.vars[k](i).adj());
      }
  if (g != r.grad.size()) {
    ++failures;
    std::printf("FAIL %s: %zu gradients, checked %zu\n", tag.c_str(),
                r.grad.size(), g);
  }
  stan::math::recover_memory();
}

static stanli::testutil::RunResult run_bernoulli_variant(
    uint16_t opcode, uint8_t variant, const std::vector<int>& y,
    const std::vector<double>& theta) {
  using namespace stanli;
  OpList g;
  const int theta_slot = g.add_slot((int64_t)theta.size(), true);
  const int lp = g.add_slot(1, false);
  Op op;
  op.opcode = opcode;
  op.variant = variant;
  op.out = lp;
  op.in[op.n_in++] = theta_slot;
  if (!y.empty()) {
    g.idata_pool.push_back(y);
    op.idata = g.idata_pool.back().data();
    op.n_idata = (int64_t)y.size();
  }
  g.ops.push_back(op);
  g.result_slot = lp;

  OpListRunner ex(std::move(g));
  for (size_t i = 0; i < theta.size(); ++i) ex.params_data()[i] = theta[i];
  stanli::testutil::RunResult r;
  r.grad.assign(theta.size(), 0.0);
  r.value = ex.gradient(r.grad.data());
  return r;
}

static stanli::testutil::RunResult run_bernoulli_scaled(
    uint16_t opcode, uint8_t variant, const std::vector<int>& y, double theta,
    double scale) {
  using namespace stanli;
  OpList g;
  const int theta_slot = g.add_slot(1, true);
  const int scale_slot = g.add_slot(1, false);
  const int lp = g.add_slot(1, false);
  const int result = g.add_slot(1, false);
  Op op;
  op.opcode = opcode;
  op.variant = variant;
  op.out = lp;
  op.in[op.n_in++] = theta_slot;
  if (!y.empty()) {
    g.idata_pool.push_back(y);
    op.idata = g.idata_pool.back().data();
    op.n_idata = (int64_t)y.size();
  }
  g.ops.push_back(op);
  g.add_op(OP_MUL, {lp, scale_slot}, result);
  g.result_slot = result;

  OpListRunner ex(std::move(g));
  ex.params_data()[0] = theta;
  ex.value_ptr(scale_slot)[0] = scale;
  stanli::testutil::RunResult r;
  r.grad.assign(1, 0.0);
  r.value = ex.gradient(r.grad.data());
  return r;
}

struct BernoulliRef {
  double value = 0.0;
  std::vector<double> grad;
};

template <bool Logit, bool Propto, typename Y, typename Theta>
static auto bernoulli_math(const Y& y, const Theta& theta) {
  if constexpr (Logit)
    return stan::math::bernoulli_logit_lpmf<Propto>(y, theta);
  else
    return stan::math::bernoulli_lpmf<Propto>(y, theta);
}

static Eigen::VectorXi as_int_vector(const std::vector<int>& x) {
  Eigen::VectorXi out((Eigen::Index)x.size());
  for (size_t i = 0; i < x.size(); ++i) out((Eigen::Index)i) = x[i];
  return out;
}

template <bool Logit, bool Propto>
static BernoulliRef run_bernoulli_reference(const std::vector<int>& y,
                                            const std::vector<double>& theta,
                                            bool scalar_outcome, bool active) {
  using stan::math::var;
  BernoulliRef r;
  r.grad.assign(theta.size(), 0.0);
  const Eigen::VectorXi y_vec = as_int_vector(y);

  if (!active) {
    if (theta.size() == 1) {
      r.value = scalar_outcome ? bernoulli_math<Logit, Propto>(y[0], theta[0])
                               : bernoulli_math<Logit, Propto>(y_vec, theta[0]);
    } else {
      const Eigen::Map<const Eigen::VectorXd> theta_vec(theta.data(),
                                                        theta.size());
      r.value = scalar_outcome
                    ? bernoulli_math<Logit, Propto>(y[0], theta_vec)
                    : bernoulli_math<Logit, Propto>(y_vec, theta_vec);
    }
    return r;
  }

  if (theta.size() == 1) {
    var theta_var = theta[0];
    var lp;
    if (scalar_outcome)
      lp = bernoulli_math<Logit, Propto>(y[0], theta_var);
    else
      lp = bernoulli_math<Logit, Propto>(y_vec, theta_var);
    lp.grad();
    r.value = lp.val();
    r.grad[0] = theta_var.adj();
  } else {
    Eigen::Matrix<var, -1, 1> theta_var((Eigen::Index)theta.size());
    for (size_t i = 0; i < theta.size(); ++i)
      theta_var((Eigen::Index)i) = theta[i];
    var lp;
    if (scalar_outcome)
      lp = bernoulli_math<Logit, Propto>(y[0], theta_var);
    else
      lp = bernoulli_math<Logit, Propto>(y_vec, theta_var);
    lp.grad();
    r.value = lp.val();
    for (size_t i = 0; i < theta.size(); ++i)
      r.grad[i] = theta_var((Eigen::Index)i).adj();
  }
  stan::math::recover_memory();
  return r;
}

static BernoulliRef run_bernoulli_reference(uint16_t opcode, uint8_t variant,
                                            const std::vector<int>& y,
                                            const std::vector<double>& theta,
                                            bool scalar_outcome) {
  const bool logit = opcode == stanli::OP_BERNOULLI_LOGIT_LPMF;
  const bool propto = (variant & 0x80u) != 0;
  const bool active = (variant & 0x01u) != 0;
  if (logit) {
    if (propto)
      return run_bernoulli_reference<true, true>(y, theta, scalar_outcome,
                                                 active);
    return run_bernoulli_reference<true, false>(y, theta, scalar_outcome,
                                                active);
  }
  if (propto)
    return run_bernoulli_reference<false, true>(y, theta, scalar_outcome,
                                                active);
  return run_bernoulli_reference<false, false>(y, theta, scalar_outcome,
                                               active);
}

// With a true value, the value is held to it within 1 ULP instead of to
// Stan Math's: stanli keeps log1p(exp(z)) below z = -20, which Stan Math
// drops (check_bernoulli_logit_tails).
static void check_bernoulli_run(const std::string& tag, uint16_t opcode,
                                uint8_t variant, const std::vector<int>& y,
                                const std::vector<double>& theta,
                                bool scalar_outcome,
                                const double* true_value = nullptr) {
  const auto got = run_bernoulli_variant(opcode, variant, y, theta);
  const auto want =
      run_bernoulli_reference(opcode, variant, y, theta, scalar_outcome);
  if (true_value != nullptr)
    expect_ulp_measured("test_densities", tag + " value", got.value,
                        *true_value, 1);
  else
    expect_ulp(tag + " value", got.value, want.value, 2);
  expect_true(tag + " grad size", got.grad.size() == want.grad.size());
  const size_t n = std::min(got.grad.size(), want.grad.size());
  for (size_t i = 0; i < n; ++i)
    expect_ulp(tag + " grad" + std::to_string(i), got.grad[i], want.grad[i], 8);
}

template <bool Logit, bool Propto>
static EltRun run_bernoulli_elt_reference(uint8_t variant,
                                          const std::vector<int>& y,
                                          const std::vector<double>& theta) {
  using stan::math::var;
  EltRun r;
  r.out.reserve(y.size());
  r.grad.assign(theta.size(), 0.0);
  // Bit 6 makes an otherwise-zero variant explicit, so elementwise activity
  // always comes from bit 0 rather than the variant == 0 default.
  const bool active = (variant & 0x01u) != 0;
  if (!active) {
    for (size_t i = 0; i < y.size(); ++i) {
      const double theta_i = theta[theta.size() == 1 ? 0 : i];
      r.out.push_back(bernoulli_math<Logit, Propto>(y[i], theta_i));
    }
    r.value = 0.0;
    for (double x : r.out) r.value += x;
    return r;
  }

  var total = 0.0;
  if (theta.size() == 1) {
    var theta_var = theta[0];
    for (size_t i = 0; i < y.size(); ++i) {
      var lane = bernoulli_math<Logit, Propto>(y[i], theta_var);
      r.out.push_back(lane.val());
      total += lane;
    }
    total.grad();
    r.value = total.val();
    r.grad[0] = theta_var.adj();
  } else {
    Eigen::Matrix<var, -1, 1> theta_var((Eigen::Index)theta.size());
    for (size_t i = 0; i < theta.size(); ++i)
      theta_var((Eigen::Index)i) = theta[i];
    for (size_t i = 0; i < y.size(); ++i) {
      var lane =
          bernoulli_math<Logit, Propto>(y[i], theta_var((Eigen::Index)i));
      r.out.push_back(lane.val());
      total += lane;
    }
    total.grad();
    r.value = total.val();
    for (size_t i = 0; i < theta.size(); ++i)
      r.grad[i] = theta_var((Eigen::Index)i).adj();
  }
  stan::math::recover_memory();
  return r;
}

static EltRun run_bernoulli_elt_reference(uint16_t opcode, uint8_t variant,
                                          const std::vector<int>& y,
                                          const std::vector<double>& theta) {
  const bool logit = opcode == stanli::OP_BERNOULLI_LOGIT_LPMF;
  const bool propto = (variant & 0x80u) != 0;
  if (logit) {
    if (propto)
      return run_bernoulli_elt_reference<true, true>(variant, y, theta);
    return run_bernoulli_elt_reference<true, false>(variant, y, theta);
  }
  if (propto)
    return run_bernoulli_elt_reference<false, true>(variant, y, theta);
  return run_bernoulli_elt_reference<false, false>(variant, y, theta);
}

static void check_bernoulli_elt(const std::string& tag, uint16_t opcode,
                                uint8_t variant, const std::vector<int>& y,
                                const std::vector<double>& theta) {
  const EltRun got =
      run_elt_fused(opcode, variant, (int64_t)y.size(), {theta}, {true}, y);
  const EltRun want = run_bernoulli_elt_reference(opcode, variant, y, theta);
  expect_ulp(tag + " value", got.value, want.value, 2);
  expect_true(tag + " out size", got.out.size() == want.out.size());
  const size_t n_out = std::min(got.out.size(), want.out.size());
  for (size_t i = 0; i < n_out; ++i)
    expect_ulp(tag + " out" + std::to_string(i), got.out[i], want.out[i], 2);
  expect_true(tag + " grad size", got.grad.size() == want.grad.size());
  const size_t n_grad = std::min(got.grad.size(), want.grad.size());
  for (size_t i = 0; i < n_grad; ++i)
    expect_ulp(tag + " grad" + std::to_string(i), got.grad[i], want.grad[i], 8);
}

struct CapturedException {
  bool thrown = false;
  std::string kind;
  std::string message;
};

template <typename F>
static CapturedException capture_exception(F&& f) {
  try {
    f();
    return {};
  } catch (const std::domain_error& e) {
    return {true, "domain_error", e.what()};
  } catch (const std::invalid_argument& e) {
    return {true, "invalid_argument", e.what()};
  } catch (const std::runtime_error& e) {
    return {true, "runtime_error", e.what()};
  } catch (const std::exception& e) {
    return {true, "exception", e.what()};
  }
}

static void expect_exception_parity(const std::string& tag,
                                    const CapturedException& got,
                                    const CapturedException& want) {
  if (got.thrown != want.thrown || got.kind != want.kind ||
      got.message != want.message) {
    ++failures;
    std::printf("FAIL %-32s got %s '%s' want %s '%s'\n", tag.c_str(),
                got.kind.c_str(), got.message.c_str(), want.kind.c_str(),
                want.message.c_str());
  }
}

// Exercise one forward context repeatedly. Executor-bound variants and idata
// are immutable, so a direct registered-kernel call is the only focused way
// to prove that a valid call cannot leave partials/connectivity behind for a
// subsequent empty or inactive call using the same scratch bytes.
static void check_bernoulli_scratch_reset(const std::string& tag,
                                          uint16_t opcode) {
  using namespace stanli;
  const Kernel* k = find_kernel(opcode);
  expect_true(tag + " registered",
              k != nullptr && k->forward != nullptr && k->backward != nullptr);
  if (k == nullptr || k->forward == nullptr || k->backward == nullptr) return;

  int y = 1;
  double theta = opcode == OP_BERNOULLI_LPMF ? 0.4 : 0.3;
  double out = 0.0;
  double scratch[2] = {-77.0, -88.0};
  KernelCtx ctx;
  ctx.in[0] = Desc{&theta, 1};
  ctx.n_in = 1;
  ctx.out = Desc{&out, 1};
  ctx.scratch = scratch;
  ctx.idata = &y;
  ctx.n_idata = 1;

  ctx.variant = 0x01u;  // active, full density
  k->forward(ctx);
  expect_eq(tag + " valid connected", scratch[1], 1.0);

  ctx.variant = 0x00u;  // inactive, full density
  k->forward(ctx);
  expect_eq(tag + " inactive partial", scratch[0], 0.0);
  expect_eq(tag + " inactive connected", scratch[1], 0.0);
  double adj = 0.0;
  ctx.in_adj[0] = Desc{&adj, 1};
  ctx.out_adj = std::numeric_limits<double>::infinity();
  k->backward(ctx);
  expect_eq(tag + " inactive pullback", adj, 0.0);

  ctx.variant = 0x01u;
  k->forward(ctx);
  expect_eq(tag + " refill connected", scratch[1], 1.0);
  ctx.n_idata = 0;
  k->forward(ctx);
  expect_eq(tag + " empty value", out, 0.0);
  expect_eq(tag + " empty partial", scratch[0], 0.0);
  expect_eq(tag + " empty connected", scratch[1], 0.0);
  adj = 0.0;
  k->backward(ctx);
  expect_eq(tag + " empty pullback", adj, 0.0);

  ctx.idata = &y;
  ctx.n_idata = 1;
  ctx.variant = 0x81u;  // active propto
  k->forward(ctx);
  expect_eq(tag + " propto connected", scratch[1], 1.0);
  ctx.variant = 0x80u;  // inactive propto drops the only summand
  k->forward(ctx);
  expect_eq(tag + " dropped value", out, 0.0);
  expect_eq(tag + " dropped partial", scratch[0], 0.0);
  expect_eq(tag + " dropped connected", scratch[1], 0.0);
}

static void check_scalar_poisson_lcdf() {
  using namespace stanli;
  const Kernel* kernel = find_kernel(OP_POISSON_LCDF);
  const double inf = std::numeric_limits<double>::infinity();
  auto compare = [](const std::string& label, double a, double b) {
    expect_eq_or_both_nan(label, a, b);
  };
  for (int n : {-1, 0, 1, 2, 7, 32, 1000})
    for (double rate :
         {-1.0, 0.0, std::numeric_limits<double>::denorm_min(), 1e-12, 0.2, 2.0,
          30.0, 1e3, inf, std::numeric_limits<double>::quiet_NaN()})
      for (double seed : {0.0, -0.0, 1.0, -1.3, 1e308, 1e-308, inf}) {
        stan::math::nested_rev_autodiff nested;
        double out = 0, adj = 0, scratch[2] = {-9, -9};
        KernelCtx ctx;
        ctx.variant = DensityMode::all_active(1).byte();
        ctx.n_in = 1;
        ctx.in[0] = Desc{&rate, 1};
        ctx.in_adj[0] = Desc{&adj, 1};
        ctx.out = Desc{&out, 1};
        ctx.out_adj = seed;
        ctx.scratch = scratch;
        ctx.idata = &n;
        ctx.n_idata = 1;
        std::string got_error, ref_error;
        try {
          kernel->forward(ctx);
          kernel->backward(ctx);
        } catch (const std::exception& e) {
          got_error = e.what();
        }
        stan::math::var lambda = rate, ref;
        try {
          // The old kernel binds its single outcome as a container. Keep
          // that instantiation as the oracle for this shape optimization.
          Eigen::Map<const Eigen::VectorXi> counts(&n, 1);
          ref = stan::math::poisson_lcdf(counts, lambda) * seed;
          ref.grad();
        } catch (const std::exception& e) {
          ref_error = e.what();
        }
        expect_true("scalar poisson error", got_error == ref_error);
        if (got_error.empty() && ref_error.empty()) {
          compare("scalar poisson value", out * seed, ref.val());
          compare("scalar poisson derivative", adj, lambda.adj());
        }
      }
}

using WienerValues = std::vector<std::vector<double>>;
using WienerVecV = Eigen::Matrix<stan::math::var, -1, 1>;

template <typename T>
static T wiener_argument(const std::vector<double>& v) {
  if constexpr (std::is_same_v<T, double> ||
                std::is_same_v<T, stan::math::var>) {
    return T(v[0]);
  } else {
    T x((Eigen::Index)v.size());
    for (size_t i = 0; i < v.size(); ++i) x((Eigen::Index)i) = v[i];
    return x;
  }
}

template <typename T>
static void wiener_adjoints(const T& x, std::vector<double>& out) {
  if constexpr (std::is_same_v<T, stan::math::var>) {
    out.push_back(x.adj());
  } else if constexpr (std::is_same_v<T, WienerVecV>) {
    for (Eigen::Index i = 0; i < x.size(); ++i) out.push_back(x(i).adj());
  }
}

template <typename Y, typename A, typename T, typename B, typename D>
static stanli::testutil::RunResult wiener_reference(const WienerValues& vals,
                                                    bool propto, double seed) {
  using stan::math::var;
  stan::math::nested_rev_autodiff nested;
  Y y = wiener_argument<Y>(vals[0]);
  A a = wiener_argument<A>(vals[1]);
  T t = wiener_argument<T>(vals[2]);
  B b = wiener_argument<B>(vals[3]);
  D d = wiener_argument<D>(vals[4]);
  var lp = propto ? stan::math::wiener_lpdf<true>(y, a, t, b, d)
                  : stan::math::wiener_lpdf<false>(y, a, t, b, d);
  stanli::testutil::RunResult r;
  r.value = lp.val();
  var seeded = seed == 1.0 ? lp : lp * seed;
  stan::math::grad(seeded.vi_);
  wiener_adjoints(y, r.grad);
  wiener_adjoints(a, r.grad);
  wiener_adjoints(t, r.grad);
  wiener_adjoints(b, r.grad);
  wiener_adjoints(d, r.grad);
  return r;
}

static stanli::OpListRunner wiener_executor(const WienerValues& vals,
                                            unsigned active, bool propto,
                                            int* slots) {
  using namespace stanli;
  OpList g;
  for (int k = 0; k < 5; ++k)
    slots[k] = g.add_slot((int64_t)vals[(size_t)k].size(), (active >> k) & 1u);
  const int out = g.add_slot(1, false);
  const int lp = g.add_slot(1, false);
  Op op;
  op.opcode = OP_WIENER_LPDF;
  op.variant = (uint8_t)(active | (propto ? 0x80u : 0u));
  op.out = out;
  for (int k = 0; k < 5; ++k) op.in[op.n_in++] = slots[k];
  g.ops.push_back(op);
  g.add_op(OP_ADD_N, {out}, lp);
  g.result_slot = lp;
  OpListRunner ex(std::move(g));
  for (int k = 0; k < 5; ++k)
    for (size_t j = 0; j < vals[(size_t)k].size(); ++j)
      ex.value_ptr(slots[k])[j] = vals[(size_t)k][j];
  return ex;
}

template <typename Y, typename A, typename T, typename B, typename D>
static void check_wiener_activity(const std::string& tag,
                                  const WienerValues& vals, unsigned active,
                                  bool propto) {
  int slots[5];
  for (const double seed : {1.0, 2.5}) {
    const auto want = wiener_reference<Y, A, T, B, D>(vals, propto, seed);
    stanli::OpListRunner ex = wiener_executor(vals, active, propto, slots);
    std::vector<double> grad(want.grad.size());
    for (int k = 0, at = 0; k < 5; ++k)
      if ((active >> k) & 1u)
        for (size_t j = 0; j < vals[(size_t)k].size(); ++j)
          ex.params_data()[at++] = vals[(size_t)k][j];
    const std::string what = tag + (seed == 1.0 ? "" : " weighted");
    expect_eq(what + " value", ex.forward(), want.value);
    ex.reverse(grad.data(), seed);
    const auto unit = wiener_reference<Y, A, T, B, D>(vals, propto, 1.0);
    double largest = 0;
    for (const double g : want.grad) largest = std::max(largest, std::abs(g));
    for (size_t i = 0; i < grad.size(); ++i) {
      const std::string gi = what + " grad " + std::to_string(i);
      if (seed == 1.0) {
        expect_eq(gi, grad[i], want.grad[i]);
      } else {
        expect_eq(gi + " scaled", grad[i], seed * unit.grad[i]);
        expect_ulp_of(gi, grad[i], want.grad[i], largest, 10);
      }
    }
  }
  stanli::OpListRunner ex = wiener_executor(vals, active, propto, slots);
  for (int k = 0, at = 0; k < 5; ++k)
    if ((active >> k) & 1u)
      for (size_t j = 0; j < vals[(size_t)k].size(); ++j)
        ex.params_data()[at++] = vals[(size_t)k][j];
  const auto want = wiener_reference<Y, A, T, B, D>(vals, propto, 1.0);
  expect_eq(tag + " value only", ex.forward_value_only(), want.value);
}

static void check_wiener_single_evaluation() {
  using stan::math::var;
  using Vec = Eigen::VectorXd;
  const WienerValues vec{{1.45, 1.54, 1.2},
                         {1.15, 1.24, 1.31},
                         {0.15, 0.24, 0.2},
                         {0.40, 0.49, 0.45},
                         {0.05, 0.14, -0.3}};
  const WienerValues obs{{1.45, 1.54, 1.2}, {1.15}, {0.15}, {0.40}, {0.05}};
  const WienerValues one{{1.45}, {1.15}, {0.15}, {0.40}, {0.05}};
  for (const bool propto : {false, true}) {
    const std::string p = propto ? " propto" : "";
    check_wiener_activity<Vec, var, var, var, var>("wiener y data" + p, obs,
                                                   0x1eu, propto);
    check_wiener_activity<Vec, double, var, var, var>("wiener alpha data" + p,
                                                      obs, 0x1cu, propto);
    check_wiener_activity<Vec, var, double, double, var>(
        "wiener tau beta data" + p, obs, 0x12u, propto);
    check_wiener_activity<Vec, double, double, double, var>(
        "wiener delta only" + p, obs, 0x10u, propto);
    check_wiener_activity<WienerVecV, var, var, var, var>("wiener y active" + p,
                                                          obs, 0x1fu, propto);
    check_wiener_activity<Vec, WienerVecV, WienerVecV, WienerVecV, WienerVecV>(
        "wiener all vector" + p, vec, 0x1eu, propto);
    check_wiener_activity<Vec, WienerVecV, double, double, WienerVecV>(
        "wiener mixed vector" + p, {vec[0], vec[1], {0.15}, {0.4}, vec[4]},
        0x12u, propto);
    check_wiener_activity<double, var, var, var, var>("wiener scalar" + p, one,
                                                      0x1eu, propto);
    check_wiener_activity<var, var, var, var, var>("wiener scalar y active" + p,
                                                   one, 0x1fu, propto);
    check_wiener_activity<double, double, var, var, var>(
        "wiener scalar alpha data" + p, one, 0x1cu, propto);
    check_wiener_activity<double, var, double, double, var>(
        "wiener scalar tau beta data" + p, one, 0x12u, propto);
    check_wiener_activity<double, double, double, double, var>(
        "wiener scalar delta only" + p, one, 0x10u, propto);
    check_wiener_activity<double, var, var, var, double>(
        "wiener scalar delta data" + p, one, 0x0eu, propto);
  }

  // The backward sweep consumes the partials the forward pass kept, scaled by
  // the output adjoint. Moving an input between the two passes changes the
  // answer only if the density is evaluated again.
  for (const bool scalar : {false, true})
    for (const double seed : {1.0, 2.5}) {
      const WienerValues& values = scalar ? one : obs;
      int slots[5];
      stanli::OpListRunner ex = wiener_executor(values, 0x1eu, false, slots);
      double* params = ex.params_data();
      for (int k = 1, at = 0; k < 5; ++k) params[at++] = values[(size_t)k][0];
      ex.forward();
      // Slot 1 is the first parameter. Change it in the executor's own
      // parameter buffer, which the backward sweep would read.
      ex.executor().params_data()[0] += 0.05;
      double grad[4];
      ex.reverse(grad, seed);
      const auto want = scalar ? wiener_reference<double, var, var, var, var>(
                                     values, false, seed)
                               : wiener_reference<Vec, var, var, var, var>(
                                     values, false, seed);
      double largest = 0;
      for (const double g : want.grad) largest = std::max(largest, std::abs(g));
      for (int i = 0; i < 4; ++i)
        expect_ulp_of(std::string("wiener partials kept from forward") +
                          (scalar ? " scalar " : " ") +
                          (seed == 1.0 ? "" : "weighted ") + std::to_string(i),
                      grad[i], want.grad[(size_t)i], largest,
                      seed == 1.0 ? 0 : 10);
    }
}

// Shared-cutpoint recorder versus the established nested Stan Math tape.
// Per-observation cutpoints exercise the deliberately retained fallback.
static void check_ordered_density(bool array_cuts, bool scalar_location,
                                  bool propto, double weight, int width,
                                  bool probit = false, double shift = 0) {
  using namespace stanli;
  using stan::math::var;
  const int n = scalar_location ? 1 : 4;
  const int nc = array_cuts ? n : 1;
  std::vector<int> y;
  for (int i = 0; i < n; ++i) y.push_back(1 + i % (width + 1));
  const auto layout =
      testutil::vectorized_idata(y, width, {nc}, array_cuts ? 1 : 0);
  OpList g;
  const int ls = g.add_slot(n, true), cs = g.add_slot(width * nc, true);
  const int ws = g.add_slot(1, false), out = g.add_slot(1, false);
  const int scaled = g.add_slot(1, false);
  g.add_op(probit ? OP_ORDERED_PROBIT_LPMF : OP_ORDERED_LOGISTIC_LPMF, {ls, cs},
           out, layout);
  g.ops.back().variant = propto ? 0x83u : 0x03u;
  g.add_op(OP_MUL, {out, ws}, scaled);
  g.result_slot = scaled;
  OpListRunner ex(std::move(g));
  ex.value_ptr(ws)[0] = weight;
  stan::math::nested_rev_autodiff nested;
  Eigen::Matrix<var, -1, 1> location(n);
  std::vector<Eigen::Matrix<var, -1, 1>> cuts(nc);
  for (int i = 0; i < n; ++i)
    location(i) = ex.param_ptr(ls)[i] = shift - 0.6 + 0.7 * i;
  for (int j = 0; j < nc; ++j) {
    cuts[j].resize(width);
    for (int k = 0; k < width; ++k)
      cuts[j](k) = ex.param_ptr(cs)[j * width + k] = -1.2 + k + 0.1 * j;
  }
  std::vector<double> grad(n + width * nc);
  const double got = ex.gradient(grad.data());
  const auto call = [&](const auto& l, const auto& c) {
    if (probit)
      return propto ? stan::math::ordered_probit_lpmf<true>(y, l, c)
                    : stan::math::ordered_probit_lpmf<false>(y, l, c);
    return propto ? stan::math::ordered_logistic_lpmf<true>(y, l, c)
                  : stan::math::ordered_logistic_lpmf<false>(y, l, c);
  };
  var density;
  if (array_cuts)
    density = scalar_location ? call(location(0), cuts) : call(location, cuts);
  else
    density =
        scalar_location ? call(location(0), cuts[0]) : call(location, cuts[0]);
  var ref = density * weight;
  stan::math::grad(ref.vi_);
  expect_eq_or_both_nan("ordered value", got, ref.val());
  const auto compare_gradient = [&](const char* name, double actual,
                                    double expected) {
    // The recorder and var CDF instantiations can differ in the far-tail
    // approximation's rounding; at +/-30 the observed relative error is
    // 6e-14. Keep a stricter gate than the 1e-9 external corpus oracle.
    if (probit && std::isfinite(expected))
      expect_eq_or_both_nan(
          name, std::abs(actual - expected) <= 1e-12 * (1 + std::abs(expected)),
          true);
    else
      expect_eq_or_both_nan(name, actual, expected);
  };
  for (int i = 0; i < n; ++i)
    compare_gradient("ordered location", grad[i], location(i).adj());
  for (int j = 0; j < nc; ++j)
    for (int k = 0; k < width; ++k)
      compare_gradient("ordered cutpoint", grad[n + j * width + k],
                       cuts[j](k).adj());

  // Validation must still run, including after a preceding successful call.
  if (width > 1) {
    ex.param_ptr(cs)[1] = ex.param_ptr(cs)[0];
    bool threw = false;
    try {
      ex.gradient(grad.data());
    } catch (const std::domain_error&) {
      threw = true;
    }
    expect_eq_or_both_nan("ordered invalid cutpoints", threw, true);
    ex.param_ptr(cs)[1] += 1.0;
    expect_eq_or_both_nan("ordered recovery after error",
                          ex.gradient(grad.data()), got);
  }
}

// Compare full/proportional values and weighted gradients with the all-var
// oracle, including simplex boundaries, inactive edges and invalid inputs.
static void check_multinomial_density() {
  using namespace stanli;
  using stan::math::var;
  for (bool propto : {false, true})
    for (bool active : {false, true})
      for (double weight : {1.0, -2.75, 0.0, 1e308, 1e-308,
                            std::numeric_limits<double>::infinity()})
        for (const auto& values : std::vector<std::vector<double>>{
                 {0.2, 0.3, 0.5}, {0.0, 0.5, 0.5}, {1.0}}) {
          const int n = values.size();
          std::vector<int> counts(n);
          for (int i = 0; i < n; ++i) counts[i] = i == 2 ? 4 : i;
          OpList g;
          const int theta = g.add_slot(n, active), w = g.add_slot(1, false);
          const int out = g.add_slot(1, false), scaled = g.add_slot(1, false);
          const int coefficient = g.add_slot(1, false);
          const bool planned = !propto && weight == 1.0;
          if (planned)
            stanli::testutil::add_density(g, OP_MULTINOMIAL_LPMF,
                                          {theta, coefficient}, out, counts);
          else
            stanli::testutil::add_density(g, OP_MULTINOMIAL_LPMF, {theta}, out,
                                          counts);
          g.ops.back().variant = (propto ? 0x80u : 0u) | (active ? 0x1u : 0u);
          g.add_op(OP_MUL, {out, w}, scaled);
          g.result_slot = scaled;
          OpListRunner ex(std::move(g));
          std::copy(values.begin(), values.end(), ex.value_ptr(theta));
          ex.value_ptr(w)[0] = weight;
          ex.value_ptr(coefficient)[0] = multinomial_coefficient(
              OP_MULTINOMIAL_LPMF, counts.data(), (int64_t)counts.size());
          std::vector<double> grad(active ? n : 1);
          const double got = ex.gradient(grad.data());
          stan::math::nested_rev_autodiff nested;
          Eigen::Matrix<var, -1, 1> probabilities(n);
          for (int i = 0; i < n; ++i) probabilities(i) = values[i];
          var density =
              propto
                  ? stan::math::multinomial_lpmf<true>(counts, probabilities)
                  : stan::math::multinomial_lpmf<false>(counts, probabilities);
          if (propto && !active)
            density = stan::math::multinomial_lpmf<true>(
                counts, Eigen::VectorXd(probabilities.val()));
          var ref = density * weight;
          stan::math::grad(ref.vi_);
          expect_eq_or_both_nan("multinomial value", got, ref.val());
          if (active)
            for (int i = 0; i < n; ++i)
              expect_eq_or_both_nan("multinomial weighted gradient", grad[i],
                                    probabilities(i).adj());
          ex.value_ptr(theta)[0] = -0.1;
          bool threw = false;
          try {
            ex.gradient(grad.data());
          } catch (const std::domain_error&) {
            threw = true;
          }
          expect_eq_or_both_nan("multinomial invalid simplex", threw, true);
        }
}

// multinomial_logit_lpmf, bitwise, and multinomial_lpmf(y | softmax(x))
// evaluated from its logits. The softmax form has its own arithmetic for
// finite logits: within 2 ULP of the terms that it sums, and of N times the
// output adjoint for the gradient. It is Stan's multinomial_lpmf of
// softmax(x) otherwise, including its messages.
static void check_multinomial_logit_densities() {
  using namespace stanli;
  using stan::math::var;
  const double inf = std::numeric_limits<double>::infinity();
  const double nan = std::numeric_limits<double>::quiet_NaN();
  struct Case {
    std::vector<double> x;
    std::vector<int> counts;
  };
  const std::vector<Case> cases{{{0.2, -1.3, 2.5}, {1, 0, 4}},
                                {{-40.0, 30.0, 0.0, 1e-3}, {2, 7, 0, 1}},
                                {{1.5}, {3}},
                                {{0.0, 0.0}, {0, 0}},
                                {{-inf, 0.5, 1.0}, {0, 2, 1}},
                                {{-inf, 0.5, 1.0}, {1, 2, 1}},
                                {{nan, 0.5}, {1, 2}},
                                {{inf, 0.5}, {1, 2}},
                                {{-inf, -inf}, {1, 2}},
                                {{}, {}},
                                {{0.1, 0.2}, {1, -1}},
                                {{0.1, 0.2}, {1, 2, 3}}};
  for (bool softmax : {false, true})
    for (bool propto : {false, true})
      for (bool active : {false, true})
        for (bool planned : {false, true})
          for (double weight : {1.0, -2.75, 0.0, 1e308})
            for (const Case& c : cases) {
              if (planned && propto) continue;
              const uint16_t opcode = softmax ? OP_MULTINOMIAL_SOFTMAX_LPMF
                                              : OP_MULTINOMIAL_LOGIT_LPMF;
              const int n = (int)c.x.size();
              OpList g;
              const int x = g.add_slot(n, active), w = g.add_slot(1, false);
              const int out = g.add_slot(1, false),
                        scaled = g.add_slot(1, false);
              const int coefficient = g.add_slot(1, false);
              if (planned)
                stanli::testutil::add_density(g, opcode, {x, coefficient}, out,
                                              c.counts);
              else
                stanli::testutil::add_density(g, opcode, {x}, out, c.counts);
              g.ops.back().variant =
                  (propto ? 0x80u : 0u) | (active ? 0x1u : 0u);
              g.add_op(OP_MUL, {out, w}, scaled);
              g.result_slot = scaled;
              OpListRunner ex(std::move(g));
              std::copy(c.x.begin(), c.x.end(), ex.value_ptr(x));
              ex.value_ptr(w)[0] = weight;
              ex.value_ptr(coefficient)[0] = multinomial_coefficient(
                  opcode, c.counts.data(), (int64_t)c.counts.size());
              std::vector<double> grad(active ? std::max(n, 1) : 1);
              std::string got_error, ref_error;
              double got = 0;
              try {
                got = ex.gradient(grad.data());
              } catch (const std::exception& error) {
                got_error = error.what();
              }
              stan::math::nested_rev_autodiff nested;
              Eigen::Matrix<var, -1, 1> logits(n);
              for (int i = 0; i < n; ++i) logits(i) = c.x[i];
              const bool finite =
                  std::all_of(c.x.begin(), c.x.end(),
                              [](double v) { return std::isfinite(v); });
              var ref;
              try {
                const auto call = [&](const auto& v) -> var {
                  if (softmax)
                    return propto ? stan::math::multinomial_lpmf<true>(
                                        c.counts, stan::math::softmax(v))
                                  : stan::math::multinomial_lpmf<false>(
                                        c.counts, stan::math::softmax(v));
                  return propto ? stan::math::multinomial_logit_lpmf<true>(
                                      c.counts, v)
                                : stan::math::multinomial_logit_lpmf<false>(
                                      c.counts, v);
                };
                ref = active || !propto ? call(logits) : var(0.0);
                if (!active && propto)
                  (void)call(Eigen::VectorXd(logits.val()));
                ref = ref * weight;
                stan::math::grad(ref.vi_);
              } catch (const std::exception& error) {
                ref_error = error.what();
              }
              const std::string name =
                  std::string(softmax ? "softmax" : "logit") +
                  (propto ? " propto" : "") + (active ? " active" : "") +
                  (planned ? " planned" : "") + " n=" + std::to_string(n);
              expect_eq_or_both_nan((name + " error: " + got_error).c_str(),
                                    got_error == ref_error, true);
              if (!ref_error.empty() || !got_error.empty()) continue;
              if (softmax && finite && n > 0) {
                if (std::abs(weight) > 1e300) continue;
                double terms = 0.0, total = 0.0;
                const double m = *std::max_element(c.x.begin(), c.x.end());
                for (int i = 0; i < n; ++i) {
                  terms += c.counts[i] * (std::abs(c.x[i] - m) + n);
                  total += c.counts[i];
                }
                const double coefficient =
                    propto ? 0.0
                           : std::abs(multinomial_coefficient(
                                 opcode, c.counts.data(), n));
                expect_ulp_of(name + " value", got, ref.val(),
                              weight * (terms + coefficient), 2);
                if (active)
                  for (int i = 0; i < n; ++i)
                    expect_ulp_of(name + " gradient", grad[i], logits(i).adj(),
                                  weight * total, 2);
                continue;
              }
              expect_eq_or_both_nan((name + " value").c_str(), got, ref.val());
              if (active)
                for (int i = 0; i < n; ++i)
                  expect_eq_or_both_nan((name + " gradient").c_str(), grad[i],
                                        logits(i).adj());
            }
}

static void check_dirichlet_recorder() {
  using namespace stanli;
  using stan::math::var;
  for (unsigned mask : {0u, 1u, 2u, 3u})
    for (bool propto : {false, true})
      for (bool arrays : {false, true})
        for (double weight : {1.0, -2.75, 0.0}) {
          constexpr int width = 3;
          const int n = arrays ? 2 : 1;
          OpList g;
          const int t = g.add_slot(width * n, true),
                    a = g.add_slot(width, true);
          const int w = g.add_slot(1, false), lp = g.add_slot(1, false);
          const int scaled = g.add_slot(1, false);
          stanli::testutil::add_density(
              g, OP_DIRICHLET_LPDF, {t, a}, lp,
              testutil::vectorized_idata({}, width, {arrays ? n : 1, 1},
                                         arrays ? 1 : 0));
          g.ops.back().variant = 0x40u | mask | (propto ? 0x80u : 0u);
          g.add_op(OP_MUL, {lp, w}, scaled);
          g.result_slot = scaled;
          OpListRunner ex(std::move(g));
          ex.value_ptr(w)[0] = weight;
          stan::math::nested_rev_autodiff nested;
          std::vector<Eigen::Matrix<var, -1, 1>> tv(n);
          std::vector<Eigen::VectorXd> td(n);
          Eigen::Matrix<var, -1, 1> av(width);
          Eigen::VectorXd ad(width);
          for (int j = 0; j < n; ++j) {
            tv[j].resize(width);
            td[j].resize(width);
            for (int k = 0; k < width; ++k)
              tv[j](k) = td[j](k) = ex.param_ptr(t)[j * width + k] =
                  (k + 1) / 6.0;
          }
          for (int k = 0; k < width; ++k)
            av(k) = ad(k) = ex.param_ptr(a)[k] = 0.5 + k;
          var density = 0.0;
          const auto call = [&](const auto& theta, const auto& alpha) {
            density = propto ? stan::math::dirichlet_lpdf<true>(theta, alpha)
                             : stan::math::dirichlet_lpdf<false>(theta, alpha);
          };
          const auto alpha = [&](const auto& theta) {
            if (mask & 2u)
              call(theta, av);
            else
              call(theta, ad);
          };
          if (!(propto && mask == 0)) {
            if (mask & 1u) {
              if (arrays)
                alpha(tv);
              else
                alpha(tv[0]);
            } else {
              if (arrays)
                alpha(td);
              else
                alpha(td[0]);
            }
          }
          var ref = density * weight;
          stan::math::grad(ref.vi_);
          std::vector<double> grad(width * (n + 1));
          expect_eq_or_both_nan("dirichlet recorder value",
                                ex.gradient(grad.data()), ref.val());
          for (int j = 0; j < n; ++j)
            for (int k = 0; k < width; ++k)
              expect_eq_or_both_nan("dirichlet recorder theta",
                                    grad[j * width + k], tv[j](k).adj());
          for (int k = 0; k < width; ++k)
            expect_eq_or_both_nan("dirichlet recorder alpha",
                                  grad[n * width + k], av(k).adj());
          if (!(propto && mask == 0)) {
            ex.param_ptr(a)[0] = -1;
            bool threw = false;
            try {
              ex.gradient(grad.data());
            } catch (const std::domain_error&) {
              threw = true;
            }
            expect_eq_or_both_nan("dirichlet recorder validation", threw, true);
            ex.param_ptr(a)[0] = 0.5;
            expect_eq_or_both_nan("dirichlet recorder error recovery",
                                  ex.gradient(grad.data()), ref.val());
          }
        }
}

static void check_probit_alias() {
  using namespace stanli;
  using stan::math::var;
  for (double weight : {1.0, -2.75, 0.0}) {
    OpList g;
    const int input = g.add_slot(3, true), w = g.add_slot(1, false);
    const int lp = g.add_slot(1, false), scaled = g.add_slot(1, false);
    const std::vector<int> outcomes{1, 2, 4};
    stanli::testutil::add_density(
        g, OP_ORDERED_PROBIT_LPMF, {input, input}, lp,
        testutil::vectorized_idata({1, 2, 4}, 3, {1}, 0));
    g.add_op(OP_MUL, {lp, w}, scaled);
    g.result_slot = scaled;
    OpListRunner ex(std::move(g));
    ex.value_ptr(w)[0] = weight;
    stan::math::nested_rev_autodiff nested;
    Eigen::Matrix<var, -1, 1> locations(3), cuts(3);
    for (int i = 0; i < 3; ++i)
      locations(i) = cuts(i) = ex.param_ptr(input)[i] = -1.0 + 1.5 * i;
    // Bind independent copies, matching the legacy kernel's two input edges,
    // then scatter both into the aliased caller slot.
    for (int i = 0; i < 3; ++i) cuts(i) = cuts(i).val();
    var ref =
        stan::math::ordered_probit_lpmf(outcomes, locations, cuts) * weight;
    stan::math::grad(ref.vi_);
    double gradient[3];
    expect_eq_or_both_nan("probit aliased value", ex.gradient(gradient),
                          ref.val());
    for (int i = 0; i < 3; ++i) {
      const double expected = locations(i).adj() + cuts(i).adj();
      expect_eq_or_both_nan(
          "probit aliased gradient",
          std::abs(gradient[i] - expected) <= 1e-12 * (1 + std::abs(expected)),
          true);
    }
  }
}

static void check_wiener_fixed_observation() {
  using namespace stanli;
  using stan::math::var;
  for (bool propto : {false, true})
    for (int active_mask = 0; active_mask < 4; ++active_mask)
      for (double weight : {1.0, -2.75, 0.0, 1e308, 1e-308,
                            std::numeric_limits<double>::infinity()})
        for (double y : {0.201, 0.8, 2.0}) {
          OpList g;
          std::vector<int> slots;
          for (int i = 0; i < 5; ++i)
            slots.push_back(g.add_slot(1, i == 0   ? (active_mask & 1)
                                          : i == 3 ? (active_mask & 2)
                                                   : true));
          const int w = g.add_slot(1, false), lp = g.add_slot(1, false),
                    scaled = g.add_slot(1, false);
          stanli::testutil::add_density(
              g, OP_WIENER_LPDF,
              {slots[0], slots[1], slots[2], slots[3], slots[4]}, lp);
          // Mark exactly the parameter inputs active. The runner gives no
          // adjoint buffer to an input that does not depend on a parameter.
          const unsigned active_bits = 0x16u |
                                       ((active_mask & 1) ? 0x01u : 0u) |
                                       ((active_mask & 2) ? 0x08u : 0u);
          g.ops.back().variant = (uint8_t)(active_bits | (propto ? 0x80u : 0u));
          g.add_op(OP_MUL, {lp, w}, scaled);
          g.result_slot = scaled;
          OpListRunner ex(std::move(g));
          const double vals[] = {y, 1.4, 0.2, 0.35, -0.4};
          for (int i = 0; i < 5; ++i) ex.value_ptr(slots[i])[0] = vals[i];
          ex.value_ptr(w)[0] = weight;
          stan::math::nested_rev_autodiff nested;
          var v[5];
          for (int i = 0; i < 5; ++i) v[i] = vals[i];
          var ref = (propto ? stan::math::wiener_lpdf<true>(v[0], v[1], v[2],
                                                            v[3], v[4])
                            : stan::math::wiener_lpdf<false>(v[0], v[1], v[2],
                                                             v[3], v[4])) *
                    weight;
          stan::math::grad(ref.vi_);
          std::vector<double> grad(ex.n_params());
          const double got = ex.gradient(grad.data());
          expect_eq_or_both_nan("wiener value", got, ref.val());
          int at = 0;
          for (int i = 0; i < 5; ++i) {
            if ((i == 0 && !(active_mask & 1)) ||
                (i == 3 && !(active_mask & 2)))
              continue;
            const double want = v[i].adj();
            if (std::isfinite(want))
              expect_eq_or_both_nan(
                  "wiener weighted gradient",
                  std::abs(grad[at++] - want) <= 1e-12 * (1 + std::abs(want)),
                  true);
            else if (!std::isfinite(weight))
              expect_eq_or_both_nan("wiener nonfinite seed", grad[at++], want);
            else
              ++at;
          }
          ex.value_ptr(slots[0])[0] = 0.1;
          bool threw = false;
          try {
            ex.gradient(grad.data());
          } catch (const std::domain_error&) {
            threw = true;
          }
          expect_eq_or_both_nan("wiener validation", threw, true);
        }
}

// The typed views over Op::variant: every byte decodes to one mode and back,
// and a lone propto or elementwise bit marks no argument active.
static void check_density_modes() {
  using namespace stanli;
  bool round_trip = true;
  for (unsigned b = 0; b < 256; ++b)
    round_trip = round_trip && DensityMode::of((uint8_t)b).byte() == b &&
                 SolverActivity::of((uint8_t)b).byte() == b;
  expect_true("density and solver modes round trip", round_trip);
  const DensityMode zero = DensityMode::of(0);
  expect_true("zero byte: nothing active, summed, full density",
              zero.active == 0 && !zero.elementwise && !zero.propto);
  const DensityMode propto =
      DensityMode::of(DensityMode{0, false, true}.byte());
  expect_true("propto alone marks nothing active",
              propto.propto && !propto.elementwise && propto.active == 0);
  const DensityMode elt = DensityMode::of(DensityMode{0, true, false}.byte());
  expect_true("elementwise alone marks nothing active",
              elt.elementwise && !elt.propto && elt.active == 0);
  expect_true("all active covers exactly the arguments",
              DensityMode::all_active(3).active == 0x7u &&
                  !DensityMode::all_active(3).propto &&
                  DensityMode::all_active(2, true).propto);
  const DensityMode widened = DensityMode::of(
      elementwise_density(DensityMode{0x6u, false, true}.byte()));
  expect_true("elementwise keeps activity and propto",
              widened.elementwise && widened.propto && widened.active == 0x6u);
  expect_true("elementwise keeps an empty mask empty",
              DensityMode::of(elementwise_density(0)).active == 0);
  expect_true("an empty solver mask is inactive",
              !SolverActivity::of(0).any() &&
                  SolverActivity{0x5u}.is_active(2) &&
                  !SolverActivity{0x5u}.is_active(1));
  bool all_integer = true;
  for (int d = 0; d <= (int)AllIntegerDensity::DiscreteRangeLccdf; ++d)
    for (bool p : {false, true}) {
      const AllIntegerMode m =
          AllIntegerMode::of(AllIntegerMode{(AllIntegerDensity)d, p}.byte());
      all_integer = all_integer && (int)m.density == d && m.propto == p;
    }
  expect_true("all-integer mode round trips", all_integer);
  bool poisson_binomial = true;
  for (int k = 0; k < 4; ++k)
    for (bool a : {false, true}) {
      const PoissonBinomialMode m = PoissonBinomialMode::of(
          PoissonBinomialMode{(PoissonBinomialKind)k, a}.byte());
      poisson_binomial = poisson_binomial && (int)m.kind == k && m.active == a;
    }
  expect_true("poisson_binomial mode round trips", poisson_binomial);

  // A lone propto bit drops every term of a data-only normal; a lone
  // elementwise bit writes each element's full lp with no partials.
  using stan::math::normal_lpdf;
  const std::vector<double> y{0.3, -1.2, 2.5};
  const auto dropped = testutil::run_one_op(OP_NORMAL_LPDF, {y, {0.1}, {1.7}},
                                            {false, false, false}, {},
                                            DensityMode{0, false, true}.byte());
  expect_eq("propto alone drops every term", dropped.value, 0.0);
  const auto each = testutil::run_op_sum(OP_NORMAL_LPDF, 3, {y, {0.1}, {1.7}},
                                         {false, false, false}, {},
                                         DensityMode{0, true, false}.byte());
  double want = 0;
  for (double v : y) want += normal_lpdf<false>(v, 0.1, 1.7);
  expect_ulp("elementwise alone sums to the full density", each.value, want, 2);
}

// neg_binomial_2_lpmf at large n with mu much larger than phi. Stan Math
// adds n * log(mu) and -n * log(mu + phi), two terms near 18000 that cancel
// to about -1, so its value is ~1000 ULP off and its mu partial
// n / mu - (n + phi) / (mu + phi) ~500 ULP off. At phi = 0.9608 its
// binomial_coefficient_log(n + phi - 1, n) also rounds phi to the ULP of n.
// The references are 60-digit mpmath values.
static void check_neg_binomial_2_cancellation() {
  using namespace stanli;
  struct Case {
    int n;
    double mu, phi, value, dmu;
  };
  const Case cases[] = {
      {2196, 4563.25, 1.0, -8.9071927253880491761, -0.00011365811223928233874},
      {2000, 5000.5, 0.625, -9.078324514367591163, -0.000074988127171436421806},
      {1931, 5201.5, 0.9608, -8.9370363792280788957,
       -0.00011612072227810039074},
  };
  for (const Case& c : cases) {
    const std::string tag = "neg_binomial_2 n=" + std::to_string(c.n);
    const auto r = stanli::testutil::run_density(
        OP_NEG_BINOMIAL_2_LPMF, {{c.mu}, {c.phi}}, {true, false}, {c.n});
    expect_ulp(tag + " value", r.value, c.value, 4);
    expect_ulp(tag + " dmu", r.grad[0], c.dmu, 8);
    // With mu data and propto on, Stan Math drops n * log(mu) but keeps
    // -n * log(mu + phi), about -17000. Folding the two terms here would
    // shift lp by n * log(mu); only the binomial coefficient may differ.
    const auto p = stanli::testutil::run_one_op(
        OP_NEG_BINOMIAL_2_LPMF, {{c.mu}, {c.phi}}, {false, true}, {c.n},
        DensityMode{0b10, false, true}.byte());
    stan::math::var phi = c.phi;
    stan::math::var lp = stan::math::neg_binomial_2_lpmf<true>(c.n, c.mu, phi);
    lp.grad();
    expect_ulp(tag + " propto phi-only value", p.value, lp.val(), 2);
    expect_ulp(tag + " propto phi-only dphi", p.grad[0], phi.adj(), 64);
    stan::math::recover_memory();
  }
}

// neg_binomial_2_lpmf at n = 0 is -phi * log1p(mu / phi). The binomial
// coefficient is exactly 0 there; computed as log(phi) - log(phi) from two
// rounded logs it is about one ULP of log(phi), which is relative error 3.6e-5
// at mu = 1e-10, phi = 1e8. The references are 60-digit mpmath values at the
// double arguments.
static void check_neg_binomial_2_zero_count() {
  using namespace stanli;
  struct Case {
    double mu, phi, value, dmu;
  };
  const Case cases[] = {
      {1e-10, 1e8, -1.000000000000000035932197e-10, -0.999999999999999999},
      {1e-3, 1e8, -0.000999999999995000020816715, -0.9999999999900000000001},
      {1.0, 1e8, -0.9999999950000000333333331, -0.999999990000000099999999},
      {1e-10, 10.0, -9.999999999950000364322306e-11, -0.9999999999900000000001},
  };
  for (const Case& c : cases) {
    char tag_buf[64];
    std::snprintf(tag_buf, sizeof tag_buf, "neg_binomial_2 n=0 mu=%g phi=%g",
                  c.mu, c.phi);
    const std::string tag = tag_buf;
    const auto r = stanli::testutil::run_density(
        OP_NEG_BINOMIAL_2_LPMF, {{c.mu}, {c.phi}}, {true, true}, {0});
    expect_ulp_measured("test_densities", tag + " value", r.value, c.value, 2);
    expect_ulp_measured("test_densities", tag + " dmu", r.grad[0], c.dmu, 2);
    const auto v = stanli::testutil::run_density(
        OP_NEG_BINOMIAL_2_LPMF, {{c.mu, c.mu}, {c.phi}}, {false, true}, {0, 0});
    expect_ulp_measured("test_densities", tag + " vector value", v.value,
                        2 * c.value, 2);
  }
}

// The phi partial of neg_binomial_2_lpmf at n = 0 is
// log(phi / (mu + phi)) + mu / (mu + phi) = log1p(-x) + x, x = mu / (mu + phi),
// which cancels for mu < phi: both engines lose up to 1e16 ULP (Stan Math's
// formula is 1e8 ULP off at the median). The references are mpmath values at
// 80 digits; the bound is the largest distance that we measured on macOS
// arm64.
static void check_neg_binomial_2_zero_count_phi() {
  using namespace stanli;
  struct Case {
    double mu, phi, dphi;
  };
  const Case cases[] = {
      {1e-10, 100000000.0, -5.000000000000000357655306e-37},
      {0.001, 100000000.0, -4.9999999999333335415009e-23},
      {1.0, 100000000.0, -4.999999933333334083333325e-17},
      {1e-10, 10.0, -4.999999999933333697656056e-23},
      {5.0, 5.0, -0.1931471805599453094172321},
      {1000.0, 10.0, -3.625021506940269351874297},
  };
  for (const Case& c : cases) {
    char tag_buf[64];
    std::snprintf(tag_buf, sizeof tag_buf, "neg_binomial_2 n=0 mu=%g phi=%g",
                  c.mu, c.phi);
    const std::string tag = tag_buf;
    const auto r = stanli::testutil::run_density(
        OP_NEG_BINOMIAL_2_LPMF, {{c.mu}, {c.phi}}, {true, true}, {0});
    expect_ulp_measured("test_densities", tag + " dphi", r.grad[1], c.dphi, 3);
    const auto v = stanli::testutil::run_density(OP_NEG_BINOMIAL_2_LPMF,
                                                 {{c.mu, c.mu}, {c.phi, c.phi}},
                                                 {true, true}, {0, 3});
    // The second outcome is 3, which keeps its formula.
    expect_ulp_measured("test_densities", tag + " vector dphi", v.grad[2],
                        c.dphi, 3);
  }
}

// bernoulli_logit_lpmf in the tails. With z = (2y - 1) * theta the value is
// log(inv_logit(z)) and the partial (2y - 1) * inv_logit(-z). Stan Math
// drops log1p(exp(z)) below z = -20, takes -exp(-z) for the value and
// exp(-z) for inv_logit(-z) above z = 20, and the sign below z = -20: up to
// 1e7 ULP off at z = +/-20.5. The references are 60-digit mpmath values at
// the double z. Every kernel shape is held to them: one outcome, a summed
// vector, the elementwise form and one theta for several outcomes.
static void check_bernoulli_logit_tails() {
  using namespace stanli;
  struct Tail {
    double z, value, inv_logit_m_z;
  };
  const double above_m20 = std::nextafter(-20.0, -1e300);
  const double above_20 = std::nextafter(20.0, 1e300);
  const Tail tails[] = {
      {-800.0, -800.0, 1.0},
      {-745.0, -745.0, 1.0},
      {-700.0, -700.0, 1.0},
      {-40.0, -40.00000000000000000424835, 0.9999999999999999957516457},
      {-37.0, -37.00000000000000008533048, 0.9999999999999999146695237},
      {-20.5, -20.5000000012501528656053, 0.9999999987498471351761396},
      {above_m20, -20.00000000206115717302805, 0.9999999979388463818098037},
      {-20.0, -20.00000000206115362031438, 0.9999999979388463818097964},
      {-1.5, -1.701413277982752409499483, 0.8175744761936436596072172},
      {0.5, -0.4740769841801066808729974, 0.3775406687981454353610994},
      {20.0, -2.061153620314380703238983e-9, 2.061153618190203581430862e-9},
      {above_20, -2.061153620314373380550329e-9, 2.061153618190196258742224e-9},
      {20.5, -1.250152865605301534921339e-9, 1.250152864823860441556406e-9},
      {37.0, -8.533047625744065430213541e-17, 8.533047625744065066149032e-17},
      {40.0, -4.248354255291588986304978e-18, 4.248354255291588977280721e-18},
      {700.0, -9.859676543759770856705373e-305,
       9.859676543759770856705373e-305},
  };
  std::vector<int> ys;
  std::vector<double> thetas, values, partials;
  for (const Tail& t : tails)
    for (int y = 0; y <= 1; ++y) {
      const double sign = 2.0 * y - 1.0;
      ys.push_back(y);
      thetas.push_back(sign * t.z);
      values.push_back(t.value);
      partials.push_back(sign * t.inv_logit_m_z);
    }
  const size_t n = ys.size();
  const auto tag = [&](const char* shape, size_t i) {
    char buf[96];
    std::snprintf(buf, sizeof buf, "bernoulli_logit %s y=%d theta=%g", shape,
                  ys[i], thetas[i]);
    return std::string(buf);
  };
  for (size_t i = 0; i < n; ++i) {
    const auto one =
        run_bernoulli_variant(OP_BERNOULLI_LOGIT_LPMF, 1, {ys[i]}, {thetas[i]});
    expect_ulp_measured("test_densities", tag("scalar", i) + " value",
                        one.value, values[i], 1);
    expect_ulp_measured("test_densities", tag("scalar", i) + " partial",
                        one.grad[0], partials[i], 1);
  }
  ExactSum total;
  for (double v : values) total.add(v);
  const auto summed =
      run_bernoulli_variant(OP_BERNOULLI_LOGIT_LPMF, 1, ys, thetas);
  expect_ulp_measured("test_densities", "bernoulli_logit summed tails value",
                      summed.value, total.value(), 1);
  const EltRun lanes = run_elt_fused(OP_BERNOULLI_LOGIT_LPMF, 0x01, (int64_t)n,
                                     {thetas}, {true}, ys);
  for (size_t i = 0; i < n; ++i) {
    expect_ulp_measured("test_densities", tag("summed", i) + " partial",
                        summed.grad[i], partials[i], 1);
    expect_ulp_measured("test_densities", tag("elementwise", i) + " value",
                        lanes.out[i], values[i], 1);
    expect_ulp_measured("test_densities", tag("elementwise", i) + " partial",
                        lanes.grad[i], partials[i], 1);
  }
  // One theta for several outcomes: z is theta for y = 1 and -theta for 0,
  // so this takes the tails whose mirror image is also in the table.
  for (const Tail& up : tails)
    for (const Tail& down : tails) {
      if (down.z != -up.z) continue;
      const std::vector<int> y{1, 0, 1, 1, 0};
      ExactSum value, partial;
      for (int yi : y) {
        value.add(yi ? up.value : down.value);
        partial.add(yi ? up.inv_logit_m_z : -down.inv_logit_m_z);
      }
      const auto shared =
          run_bernoulli_variant(OP_BERNOULLI_LOGIT_LPMF, 1, y, {up.z});
      char buf[64];
      std::snprintf(buf, sizeof buf, "bernoulli_logit shared theta=%g", up.z);
      expect_ulp_measured("test_densities", std::string(buf) + " value",
                          shared.value, value.value(), 1);
      expect_ulp_measured("test_densities", std::string(buf) + " partial",
                          shared.grad[0], partial.value(), 1);
    }
}

static void check_fused_cdf_edge_cases() {
  using namespace stanli;
  const double inf = std::numeric_limits<double>::infinity();

  // COR-02: logistic_lccdf with y = {-Inf, 1.0} must treat -Inf as log(1) = 0
  // and still evaluate the remaining elements, and y = {-Inf, +Inf} must be
  // -Inf.
  {
    const auto r_mix =
        testutil::run_one_op(OP_LOGISTIC_LCCDF, {{-inf, 1.0}, {0.2}, {1.5}},
                             {true, true, true}, {}, 0x7u);
    const auto r_one = testutil::run_one_op(
        OP_LOGISTIC_LCCDF, {{1.0}, {0.2}, {1.5}}, {true, true, true}, {}, 0x7u);
    // N=2 uses Eigen block exp/log1p while N=1 uses scalar std::exp/log1p;
    // on x86_64 SSE2 those paths can differ by 1 ULP on the finite element,
    // while the -Inf element must still contribute exact 0 gradient.
    expect_ulp("logistic_lccdf {-Inf, 1.0} value", r_mix.value, r_one.value, 1);
    expect_eq("logistic_lccdf {-Inf, 1.0} dy[0]", r_mix.grad[0], 0.0);
    expect_ulp("logistic_lccdf {-Inf, 1.0} dy[1]", r_mix.grad[1], r_one.grad[0],
               1);
    expect_ulp("logistic_lccdf {-Inf, 1.0} dmu", r_mix.grad[2], r_one.grad[1],
               1);
    expect_ulp("logistic_lccdf {-Inf, 1.0} dsig", r_mix.grad[3], r_one.grad[2],
               1);

    const auto r_both =
        testutil::run_one_op(OP_LOGISTIC_LCCDF, {{-inf, inf}, {0.0}, {1.0}},
                             {true, true, true}, {}, 0x7u);
    expect_eq("logistic_lccdf {-Inf, +Inf} value", r_both.value, -inf);
    for (double g : r_both.grad)
      expect_eq("logistic_lccdf {-Inf, +Inf} zero grad", g, 0.0);

    // Mismatched vector lengths must throw invalid_argument, not read OOB.
    bool threw = false;
    try {
      (void)testutil::run_one_op(OP_LOGISTIC_LCDF,
                                 {{0.1, 0.2}, {0.0, 0.1, 0.2}, {1.0}},
                                 {true, true, true}, {}, 0x7u);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    expect_true("logistic_lcdf mismatched lengths throw", threw);
  }

  // COR-03: poisson_lcdf mismatched lengths must throw invalid_argument, not
  // read OOB.
  {
    bool threw = false;
    try {
      (void)testutil::run_one_op(OP_POISSON_LCDF, {{1.0, 2.0, 3.0}}, {true},
                                 {1, 2}, 0x1u);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    expect_true("poisson_lcdf mismatched lengths throw", threw);
  }
}

// Regression coverage for direct branch-safe oprobit_fwd / oprobit_bwd:
// all piecewise std_normal_lcdf regions, 0-len/1-len/scalar-y shapes,
// NaN/±Inf validation, extreme finite overflow, values_only, multi-call
// Executor state reuse, and parallel cloned-Executor thread safety.
static void check_ordered_probit_edges() {
  using namespace stanli;
  using stan::math::var;
  const double inf = std::numeric_limits<double>::infinity();
  const double nan_v = std::numeric_limits<double>::quiet_NaN();

  // Sweep all 12 piecewise std_normal_lcdf regions (scaled_y from -70 to +30)
  // across y == 1, interior y, and y == width + 1.
  const std::vector<double> locs = {
      -100.0, -45.0, -30.0, -25.0, -18.0, -12.0, -8.0, -5.8, -4.5, -3.5, -2.0,
      -0.5,   0.0,   0.5,   1.5,   2.5,   3.2,   3.8,  5.0,  10.0, 40.0};
  const std::vector<double> cuts = {-1.25, 0.35, 1.85};
  const int width = static_cast<int>(cuts.size());
  for (int y_val : {1, 2, 3, 4}) {
    const int n = static_cast<int>(locs.size());
    std::vector<int> ys((size_t)n, y_val);
    OpList g;
    const int ls = g.add_slot(n, true), cs = g.add_slot(width, true);
    const int out = g.add_slot(1, false);
    g.add_op(OP_ORDERED_PROBIT_LPMF, {ls, cs}, out,
             testutil::vectorized_idata(ys, width, {1}, 0));
    g.ops.back().variant = 0x03u;
    g.result_slot = out;
    OpListRunner ex(std::move(g));
    std::copy(locs.begin(), locs.end(), ex.param_ptr(ls));
    std::copy(cuts.begin(), cuts.end(), ex.param_ptr(cs));

    std::vector<double> grad((size_t)(n + width), 0.0);
    const double got = ex.gradient(grad.data());
    const double got_val_only = ex.forward_value_only();
    expect_eq_or_both_nan("oprobit sweep value-only", got_val_only, got);

    stan::math::nested_rev_autodiff nested;
    Eigen::Matrix<var, -1, 1> lv(n), cv(width);
    for (int i = 0; i < n; ++i) lv(i) = locs[(size_t)i];
    for (int k = 0; k < width; ++k) cv(k) = cuts[(size_t)k];
    var ref = stan::math::ordered_probit_lpmf<false>(ys, lv, cv);
    stan::math::grad(ref.vi_);
    expect_eq_or_both_nan("oprobit sweep value", got, ref.val());
    for (int i = 0; i < n; ++i) {
      const double e = lv(i).adj();
      if (std::isfinite(e))
        expect_eq_or_both_nan(
            "oprobit sweep dloc",
            std::abs(grad[(size_t)i] - e) <= 1e-12 * (1.0 + std::abs(e)), true);
      else
        expect_eq_or_both_nan("oprobit sweep dloc nonfinite", grad[(size_t)i],
                              e);
    }
    for (int k = 0; k < width; ++k) {
      const double e = cv(k).adj();
      if (std::isfinite(e))
        expect_eq_or_both_nan(
            "oprobit sweep dcut",
            std::abs(grad[(size_t)(n + k)] - e) <= 1e-12 * (1.0 + std::abs(e)),
            true);
      else
        expect_eq_or_both_nan("oprobit sweep dcut nonfinite",
                              grad[(size_t)(n + k)], e);
    }
  }

  // 0-len locations (n == 0) must return 0 and zero gradient cleanly.
  {
    OpList g;
    const int ls = g.add_slot(0, true), cs = g.add_slot(2, true);
    const int out = g.add_slot(1, false);
    g.add_op(OP_ORDERED_PROBIT_LPMF, {ls, cs}, out,
             testutil::vectorized_idata({}, 2, {1}, 0));
    g.ops.back().variant = 0x03u;
    g.result_slot = out;
    OpListRunner ex(std::move(g));
    ex.param_ptr(cs)[0] = -0.5;
    ex.param_ptr(cs)[1] = 0.5;
    double grad[2] = {99.0, 99.0};
    expect_eq_or_both_nan("oprobit 0-len val", ex.gradient(grad), 0.0);
    expect_eq_or_both_nan("oprobit 0-len val-only", ex.forward_value_only(),
                          0.0);
    expect_eq_or_both_nan("oprobit 0-len g0", grad[0], 0.0);
    expect_eq_or_both_nan("oprobit 0-len g1", grad[1], 0.0);
  }

  // Multi-call reuse + NaN/±Inf/unordered rejection + recovery + parallel
  // cloned Executors.
  {
    const std::vector<int> ys = {1, 2, 3, 4};
    OpList g;
    const int ls = g.add_slot(4, true), cs = g.add_slot(3, true);
    const int out = g.add_slot(1, false);
    g.add_op(OP_ORDERED_PROBIT_LPMF, {ls, cs}, out,
             testutil::vectorized_idata(ys, 3, {1}, 0));
    g.ops.back().variant = 0x03u;
    g.result_slot = out;
    OpListRunner ex(std::move(g));
    const double base_l[4] = {-0.7, 0.2, 0.9, 1.8};
    const double base_c[3] = {-1.0, 0.4, 1.6};
    // The parameter vector holds the 4 locations, then the 3 cut points.
    auto load_base = [&](auto& e) {
      double* p = e.params_data();
      for (int i = 0; i < 4; ++i) p[i] = base_l[i];
      for (int k = 0; k < 3; ++k) p[4 + k] = base_c[k];
    };
    load_base(ex);
    double g_first[7] = {};
    const double v_first = ex.gradient(g_first);

    const auto expect_throws = [&](const char* label) {
      double tmp[7] = {};
      bool threw = false;
      try {
        (void)ex.gradient(tmp);
      } catch (const std::domain_error&) {
        threw = true;
      }
      expect_eq_or_both_nan(label, threw, true);
    };
    ex.param_ptr(ls)[1] = nan_v;
    expect_throws("oprobit nan loc");
    ex.param_ptr(ls)[1] = inf;
    expect_throws("oprobit +inf loc");
    ex.param_ptr(ls)[1] = -inf;
    expect_throws("oprobit -inf loc");
    load_base(ex);
    ex.param_ptr(cs)[0] = -inf;
    expect_throws("oprobit -inf cut0");
    load_base(ex);
    ex.param_ptr(cs)[2] = inf;
    expect_throws("oprobit +inf cut_last");
    load_base(ex);
    ex.param_ptr(cs)[1] = nan_v;
    expect_throws("oprobit nan cut");
    load_base(ex);
    ex.param_ptr(cs)[1] = ex.param_ptr(cs)[0] - 0.1;
    expect_throws("oprobit unordered cuts");

    load_base(ex);
    double g_rec[7] = {};
    expect_eq_or_both_nan("oprobit recover val", ex.gradient(g_rec), v_first);
    for (int i = 0; i < 7; ++i)
      expect_eq_or_both_nan("oprobit recover grad", g_rec[i], g_first[i]);
    expect_eq_or_both_nan("oprobit val-only", ex.forward_value_only(), v_first);
    ex.param_ptr(ls)[0] = 2.5;
    (void)ex.gradient(g_rec);
    load_base(ex);
    expect_eq_or_both_nan("oprobit reuse val", ex.gradient(g_rec), v_first);
    for (int i = 0; i < 7; ++i)
      expect_eq_or_both_nan("oprobit reuse grad", g_rec[i], g_first[i]);

    std::vector<std::thread> threads;
    double tv[4] = {};
    double tg[4][7] = {};
    for (int t = 0; t < 4; ++t) {
      threads.emplace_back([&, t] {
        Executor copy(ex.executor());
        load_base(copy);
        for (int iter = 0; iter < 50; ++iter) tv[t] = copy.gradient(tg[t]);
      });
    }
    for (auto& th : threads) th.join();
    for (int t = 0; t < 4; ++t) {
      expect_eq_or_both_nan("oprobit mt val", tv[t], v_first);
      for (int i = 0; i < 7; ++i)
        expect_eq_or_both_nan("oprobit mt grad", tg[t][i], g_first[i]);
    }
  }

  // Out-of-range outcome throws std::domain_error.
  for (int bad_y : {0, 5}) {
    OpList g;
    const int ls = g.add_slot(1, true), cs = g.add_slot(3, true);
    const int out = g.add_slot(1, false);
    g.add_op(OP_ORDERED_PROBIT_LPMF, {ls, cs}, out,
             testutil::vectorized_idata({bad_y}, 3, {1}, 0));
    g.ops.back().variant = 0x03u;
    g.result_slot = out;
    OpListRunner ex(std::move(g));
    ex.param_ptr(ls)[0] = 0.0;
    ex.param_ptr(cs)[0] = -1.0;
    ex.param_ptr(cs)[1] = 0.0;
    ex.param_ptr(cs)[2] = 1.0;
    double grad[4] = {};
    bool threw = false;
    try {
      (void)ex.gradient(grad);
    } catch (const std::domain_error&) {
      threw = true;
    }
    expect_eq_or_both_nan("oprobit bad outcome", threw, true);
  }
}

static void check_collapsed_legacy_cdfs() {
  using namespace stanli;
  using stan::math::var;
  auto catch_domain_msg = [](auto&& fn) {
    std::string msg;
    try {
      fn();
    } catch (const std::domain_error& e) {
      msg = e.what();
    }
    return msg;
  };

  // (a) All-scalar domain error messages must say "is ", NOT "[1] is ".
  {
    const std::string m1 = catch_domain_msg([&] {
      (void)testutil::run_one_op(OP_GAMMA_LCDF, {{1.0}, {-1.0}, {1.0}},
                                 {true, true, true}, {}, 0x07u);
    });
    expect_true("gamma_lcdf scalar err",
                m1.find("Shape parameter is -1") != std::string::npos);

    const std::string m2 = catch_domain_msg([&] {
      (void)testutil::run_one_op(OP_BETA_CDF, {{0.5}, {-1.0}, {2.0}},
                                 {true, true, true}, {}, 0x07u);
    });
    expect_true("beta_cdf scalar err",
                m2.find("First shape parameter is -1") != std::string::npos);

    const std::string m3 = catch_domain_msg([&] {
      (void)testutil::run_one_op(OP_STUDENT_T_LCCDF,
                                 {{0.5}, {5.0}, {0.0}, {-1.0}},
                                 {true, true, true, true}, {}, 0x0Fu);
    });
    expect_true("student_t_lccdf scalar err",
                m3.find("Scale parameter is -1") != std::string::npos);

    const std::string m4 = catch_domain_msg([&] {
      (void)testutil::run_one_op(OP_NORMAL_LCCDF, {{0.5}, {0.0}, {-1.0}},
                                 {true, true, true}, {}, 0x07u);
    });
    expect_true("normal_lccdf scalar err",
                m4.find("Scale parameter is -1") != std::string::npos);

    const std::string m5 = catch_domain_msg([&] {
      (void)testutil::run_one_op(OP_BERNOULLI_LCDF, {{2.0}}, {true}, {1},
                                 0x01u);
    });
    expect_true("bernoulli_lcdf scalar err",
                m5.find("Probability parameter is 2") != std::string::npos);

    const std::string m6 = catch_domain_msg([&] {
      (void)testutil::run_one_op(
          OP_BINOMIAL_LCDF, {{0.5}}, {true},
          testutil::int_groups_idata({{{1}, true}, {{-1}, true}}), 0x01u);
    });
    expect_true(
        "binomial_lcdf scalar N err",
        m6.find("Population size parameter is -1") != std::string::npos);
  }

  // (b) Mixed scalar/vector domain error messages: scalar arg omits [1],
  //     vector arg keeps [1].
  {
    const std::string ms = catch_domain_msg([&] {
      (void)testutil::run_one_op(OP_GAMMA_LCDF, {{1.0, 2.0}, {-1.0}, {1.0}},
                                 {true, true, true}, {}, 0x07u);
    });
    expect_true("gamma_lcdf mixed scalar err",
                ms.find("Shape parameter is -1") != std::string::npos);

    const std::string mv = catch_domain_msg([&] {
      (void)testutil::run_one_op(OP_GAMMA_LCDF, {{-1.0, 2.0}, {1.0}, {1.0}},
                                 {true, true, true}, {}, 0x07u);
    });
    expect_true("gamma_lcdf mixed vec err keeps [1]",
                mv.find("Random variable[1] is -1") != std::string::npos);

    const std::string mn = catch_domain_msg([&] {
      (void)testutil::run_one_op(OP_NORMAL_LCCDF, {{1.0, 2.0}, {0.0}, {-1.0}},
                                 {true, true, true}, {}, 0x07u);
    });
    expect_true("normal_lccdf mixed scalar err",
                mn.find("Scale parameter is -1") != std::string::npos);

    const std::string mb = catch_domain_msg([&] {
      (void)testutil::run_one_op(
          OP_BINOMIAL_LCDF, {{0.5}}, {true},
          testutil::int_groups_idata({{{1, 2}}, {{-1}, true}}), 0x01u);
    });
    expect_true(
        "binomial_lcdf mixed scalar N err",
        mb.find("Population size parameter is -1") != std::string::npos);
  }

  // (c) Mixed scalar/vector n = 0, 1, 64, 65 (stack vs heap boundary)
  //     matching Stan Math values and gradients.
  for (int n : {0, 1, 64, 65}) {
    std::vector<double> y_pos((size_t)n), y_unit((size_t)n), y_real((size_t)n);
    std::vector<int> y_bin((size_t)n), y_bern((size_t)n);
    for (int i = 0; i < n; ++i) {
      y_pos[(size_t)i] = 0.5 + 0.03 * i;
      y_unit[(size_t)i] = 0.1 + 0.8 * (i + 0.5) / std::max(1, n);
      y_real[(size_t)i] = -1.5 + 0.05 * i;
      y_bin[(size_t)i] = i % 6;
      y_bern[(size_t)i] = i % 2;
    }

    // gamma_lcdf(y_pos | 2.1, 1.3)
    {
      auto r = testutil::run_one_op(OP_GAMMA_LCDF, {y_pos, {2.1}, {1.3}},
                                    {true, true, true}, {}, 0x07u);
      stan::math::nested_rev_autodiff nested;
      Eigen::Matrix<var, -1, 1> yv(n);
      for (int i = 0; i < n; ++i) yv(i) = y_pos[(size_t)i];
      var a = 2.1, b = 1.3;
      var lp = stan::math::gamma_lcdf(yv, a, b);
      stan::math::grad(lp.vi_);
      const std::string tag = "gamma_lcdf n=" + std::to_string(n);
      expect_true(tag + " val", std::fabs(r.value - lp.val()) <= 1e-11);
      expect_true(tag + " da", std::fabs(r.grad[(size_t)n] - a.adj()) <= 1e-10);
      expect_true(tag + " db",
                  std::fabs(r.grad[(size_t)n + 1] - b.adj()) <= 1e-10);
    }

    // beta_cdf(y_unit | 2.2, 3.1)
    {
      auto r = testutil::run_one_op(OP_BETA_CDF, {y_unit, {2.2}, {3.1}},
                                    {true, true, true}, {}, 0x07u);
      stan::math::nested_rev_autodiff nested;
      Eigen::Matrix<var, -1, 1> yv(n);
      for (int i = 0; i < n; ++i) yv(i) = y_unit[(size_t)i];
      var a = 2.2, b = 3.1;
      var lp = stan::math::beta_cdf(yv, a, b);
      stan::math::grad(lp.vi_);
      const std::string tag = "beta_cdf n=" + std::to_string(n);
      expect_true(tag + " val", std::fabs(r.value - lp.val()) <= 1e-12);
      expect_true(tag + " da", std::fabs(r.grad[(size_t)n] - a.adj()) <= 1e-12);
      expect_true(tag + " db",
                  std::fabs(r.grad[(size_t)n + 1] - b.adj()) <= 1e-12);
    }

    // student_t_lccdf(y_real | 5.0, 0.2, 1.5)
    {
      auto r = testutil::run_one_op(OP_STUDENT_T_LCCDF,
                                    {y_real, {5.0}, {0.2}, {1.5}},
                                    {true, true, true, true}, {}, 0x0Fu);
      stan::math::nested_rev_autodiff nested;
      Eigen::Matrix<var, -1, 1> yv(n);
      for (int i = 0; i < n; ++i) yv(i) = y_real[(size_t)i];
      var nu = 5.0, mu = 0.2, s = 1.5;
      var lp = stan::math::student_t_lccdf(yv, nu, mu, s);
      stan::math::grad(lp.vi_);
      const std::string tag = "student_t_lccdf n=" + std::to_string(n);
      expect_true(tag + " val", std::fabs(r.value - lp.val()) <= 1e-11);
      expect_true(tag + " dnu",
                  std::fabs(r.grad[(size_t)n] - nu.adj()) <= 1e-10);
      expect_true(tag + " dmu",
                  std::fabs(r.grad[(size_t)n + 1] - mu.adj()) <= 1e-10);
      expect_true(tag + " ds",
                  std::fabs(r.grad[(size_t)n + 2] - s.adj()) <= 1e-10);
    }

    // normal_lccdf(y_real | 0.3, 1.2)
    {
      auto r = testutil::run_one_op(OP_NORMAL_LCCDF, {y_real, {0.3}, {1.2}},
                                    {true, true, true}, {}, 0x07u);
      stan::math::nested_rev_autodiff nested;
      Eigen::Matrix<var, -1, 1> yv(n);
      for (int i = 0; i < n; ++i) yv(i) = y_real[(size_t)i];
      var mu = 0.3, s = 1.2;
      var lp = stan::math::normal_lccdf(yv, mu, s);
      stan::math::grad(lp.vi_);
      const std::string tag = "normal_lccdf n=" + std::to_string(n);
      expect_true(tag + " val", std::fabs(r.value - lp.val()) <= 1e-11);
      expect_true(tag + " dmu",
                  std::fabs(r.grad[(size_t)n] - mu.adj()) <= 1e-10);
      expect_true(tag + " ds",
                  std::fabs(r.grad[(size_t)n + 1] - s.adj()) <= 1e-10);
    }

    // bernoulli_lcdf(y_bern | 0.35)
    {
      auto r = testutil::run_one_op(OP_BERNOULLI_LCDF, {{0.35}}, {true}, y_bern,
                                    0x01u);
      stan::math::nested_rev_autodiff nested;
      var th = 0.35;
      var lp = stan::math::bernoulli_lcdf(y_bern, th);
      stan::math::grad(lp.vi_);
      const std::string tag = "bernoulli_lcdf n=" + std::to_string(n);
      expect_true(tag + " val", std::fabs(r.value - lp.val()) <= 1e-11);
      expect_true(tag + " dth", std::fabs(r.grad[0] - th.adj()) <= 1e-10);
    }

    // binomial_lcdf(y_bin | 10, 0.4)
    {
      auto r = testutil::run_one_op(
          OP_BINOMIAL_LCDF, {{0.4}}, {true},
          testutil::int_groups_idata({{y_bin, n == 1}, {{10}, true}}), 0x01u);
      stan::math::nested_rev_autodiff nested;
      var th = 0.4;
      var lp = stan::math::binomial_lcdf(y_bin, 10, th);
      stan::math::grad(lp.vi_);
      const std::string tag = "binomial_lcdf n=" + std::to_string(n);
      expect_true(tag + " val", std::fabs(r.value - lp.val()) <= 1e-11);
      expect_true(tag + " dth", std::fabs(r.grad[0] - th.adj()) <= 1e-10);
    }
  }

  // (d) Empty-vector + invalid scalar parameter must still reject for CDFs
  //     that check domains before size_zero(), and return 1.0 for beta_cdf.
  {
    const std::string mg = catch_domain_msg([&] {
      (void)testutil::run_one_op(OP_GAMMA_LCDF, {{}, {-1.0}, {1.0}},
                                 {true, true, true}, {}, 0x07u);
    });
    expect_true("gamma_lcdf empty+bad scalar rejects",
                mg.find("Shape parameter is -1") != std::string::npos);

    const std::string mb = catch_domain_msg([&] {
      (void)testutil::run_one_op(
          OP_BINOMIAL_LCDF, {{0.5}}, {true},
          testutil::int_groups_idata({{{}}, {{-1}, true}}), 0x01u);
    });
    expect_true(
        "binomial_lcdf empty+bad scalar N rejects",
        mb.find("Population size parameter is -1") != std::string::npos);

    auto rb = testutil::run_one_op(OP_BETA_CDF, {{}, {-1.0}, {1.0}},
                                   {true, true, true}, {}, 0x07u);
    expect_true("beta_cdf empty+bad scalar matches Stan Math (1.0)",
                rb.value == 1.0);

    // 1-int pre-check (poisson_cdf checks before size_zero) vs after-empty
    // int CDF (yule_simon_cdf checks size_zero before domain checks).
    const std::string mp = catch_domain_msg([&] {
      (void)testutil::run_one_op(OP_POISSON_CDF, {{-1.0}}, {true}, {}, 0x01u);
    });
    expect_true("poisson_cdf empty+bad scalar rejects",
                mp.find("Rate parameter is -1") != std::string::npos);

    auto ry =
        testutil::run_one_op(OP_YULE_SIMON_CDF, {{-1.0}}, {true}, {}, 0x01u);
    expect_true("yule_simon_cdf empty+bad scalar matches Stan Math (1.0)",
                ry.value == 1.0);
  }

  // (e) Scalar int y broadcast against a vector parameter, and mismatched
  //     non-scalar container sizes with a scalar argument.
  {
    const std::vector<double> lam = {1.5, 2.5, 3.5};
    auto r = testutil::run_one_op(OP_POISSON_CDF, {lam}, {true}, {3}, 0x01u);
    stan::math::nested_rev_autodiff nested;
    Eigen::Matrix<var, -1, 1> lamv(3);
    for (int i = 0; i < 3; ++i) lamv(i) = lam[(size_t)i];
    var lp = stan::math::poisson_cdf(3, lamv);
    stan::math::grad(lp.vi_);
    expect_true("poisson_cdf scalar int y broadcast val",
                std::fabs(r.value - lp.val()) <= 1e-12);
    for (int i = 0; i < 3; ++i)
      expect_true("poisson_cdf scalar int y broadcast dlam",
                  std::fabs(r.grad[(size_t)i] - lamv(i).adj()) <= 1e-11);

    std::string mm1, mm2;
    try {
      (void)testutil::run_one_op(OP_GAMMA_LCDF,
                                 {{0.5}, {1.0, 2.0, 3.0}, {1.0, 2.0}},
                                 {true, true, true}, {}, 0x07u);
    } catch (const std::invalid_argument& e) {
      mm1 = e.what();
    }
    try {
      (void)testutil::run_one_op(OP_GAMMA_LCDF,
                                 {{0.5}, {1.0, 2.0}, {1.0, 2.0, 3.0}},
                                 {true, true, true}, {}, 0x07u);
    } catch (const std::invalid_argument& e) {
      mm2 = e.what();
    }
    expect_true(
        "gamma_lcdf mismatch (1,3,2) names Inverse scale",
        mm1.find("has size = 3, but Inverse scale parameter has size 2") !=
            std::string::npos);
    expect_true(
        "gamma_lcdf mismatch (1,2,3) names Inverse scale",
        mm2.find("has size = 2, but Inverse scale parameter has size 3") !=
            std::string::npos);
  }
}

static void check_matrix_density_shape_errors() {
  using stanli::density_call_plan;
  using stanli::DensityCallArgument;
  using stanli::DensityCallPlan;
  using stanli::function_spec;
  using stanli::FunctionContainerKind;
  using stanli::FunctionFamily;
  using stanli::FunctionSpec;

  auto mat_arg = [](int64_t r, int64_t c, bool active) {
    DensityCallArgument a;
    a.shape.container = FunctionContainerKind::Matrix;
    a.shape.dimensions = {r, c};
    a.shape.storage_size = r * c;
    a.data_only = !active;
    a.active = active;
    return a;
  };
  auto vec_arg = [](int64_t n, bool active) {
    DensityCallArgument a;
    a.shape.container = FunctionContainerKind::Vector;
    a.shape.dimensions = {n};
    a.shape.storage_size = n;
    a.data_only = !active;
    a.active = active;
    return a;
  };
  auto scalar_arg = [](bool active) {
    DensityCallArgument a;
    a.shape.container = FunctionContainerKind::Scalar;
    a.shape.storage_size = 1;
    a.scalar = true;
    a.data_only = !active;
    a.active = active;
    return a;
  };

  // Build an SPD-like matrix of size r x c (diagonal 2, off-diagonal 0.2).
  auto make_mat = [](int64_t r, int64_t c) {
    Eigen::MatrixXd m(r, c);
    for (int64_t j = 0; j < c; ++j)
      for (int64_t i = 0; i < r; ++i) m(i, j) = (i == j) ? 2.0 : 0.2;
    return m;
  };
  auto flat_mat = [](const Eigen::MatrixXd& m) {
    return std::vector<double>(m.data(), m.data() + m.size());
  };

  struct Outcome {
    int kind = 0;  // 0=ok, 1=invalid_argument, 2=domain_error, 3=other
    std::string msg;
    double val = 0.0;
  };
  auto capture = [](auto&& fn) -> Outcome {
    Outcome o;
    try {
      o.val = fn();
    } catch (const std::invalid_argument& e) {
      o.kind = 1;
      o.msg = e.what();
    } catch (const std::domain_error& e) {
      o.kind = 2;
      o.msg = e.what();
    } catch (const std::exception& e) {
      o.kind = 3;
      o.msg = e.what();
    }
    return o;
  };
  auto expect_same_err = [&](const std::string& tag, const Outcome& got,
                             const Outcome& want, int want_kind) {
    if (got.kind != want_kind || want.kind != want_kind ||
        got.msg != want.msg) {
      ++failures;
      std::printf("FAIL %s: got (kind=%d, \"%s\") want (kind=%d, \"%s\")\n",
                  tag.c_str(), got.kind, got.msg.c_str(), want.kind,
                  want.msg.c_str());
    }
  };

  // 1. wishart_lpdf & inv_wishart_lpdf shape/non-square checks.
  struct WishCase {
    int64_t wr, wc, sr, sc;
  };
  const WishCase wish_cases[] = {
      {3, 3, 2, 2}, {2, 2, 3, 3}, {2, 3, 2, 2},
      {3, 2, 3, 3}, {2, 2, 2, 3}, {3, 3, 3, 2},
  };
  for (bool inv : {false, true}) {
    const char* name = inv ? "inv_wishart_lpdf" : "wishart_lpdf";
    const FunctionSpec* fs = function_spec(name, FunctionFamily::Density);
    expect_true(std::string(name) + " spec found", fs && fs->density());
    const auto& spec = *fs->density();
    for (const WishCase& tc : wish_cases) {
      const Eigen::MatrixXd W = make_mat(tc.wr, tc.wc);
      const Eigen::MatrixXd S = make_mat(tc.sr, tc.sc);
      const double nu = 5.0;
      for (bool propto : {false, true}) {
        for (bool act : {true, false}) {
          const DensityCallPlan plan =
              density_call_plan(spec,
                                {mat_arg(tc.wr, tc.wc, act), scalar_arg(act),
                                 mat_arg(tc.sr, tc.sc, act)},
                                propto);
          const Outcome got = capture([&]() {
            return stanli::testutil::run_one_op(
                       spec.opcode, {flat_mat(W), {nu}, flat_mat(S)},
                       {act, act, act}, plan.idata, plan.variant)
                .value;
          });
          const Outcome want = capture([&]() {
            if (inv)
              return propto ? stan::math::inv_wishart_lpdf<true>(W, nu, S)
                            : stan::math::inv_wishart_lpdf<false>(W, nu, S);
            return propto ? stan::math::wishart_lpdf<true>(W, nu, S)
                          : stan::math::wishart_lpdf<false>(W, nu, S);
          });
          const std::string tag =
              std::string(name) + " W(" + std::to_string(tc.wr) + "x" +
              std::to_string(tc.wc) + ") S(" + std::to_string(tc.sr) + "x" +
              std::to_string(tc.sc) + ")";
          expect_same_err(tag, got, want, 1);
        }
      }
    }
  }

  // 2. lkj_corr_lpdf non-square checks.
  {
    const FunctionSpec* fs =
        function_spec("lkj_corr_lpdf", FunctionFamily::Density);
    expect_true("lkj_corr_lpdf spec found", fs && fs->density());
    const auto& spec = *fs->density();
    const std::pair<int64_t, int64_t> lkj_cases[] = {
        {2, 3}, {3, 2}, {0, 2}, {2, 0}};
    for (const auto& [r, c] : lkj_cases) {
      const Eigen::MatrixXd L = make_mat(r, c);
      const double eta = 2.0;
      for (bool propto : {false, true}) {
        for (bool act : {true, false}) {
          const DensityCallPlan plan = density_call_plan(
              spec, {mat_arg(r, c, act), scalar_arg(act)}, propto);
          const Outcome got = capture([&]() {
            return stanli::testutil::run_one_op(
                       spec.opcode, {flat_mat(L), {eta}}, {act, act},
                       plan.idata, plan.variant)
                .value;
          });
          const Outcome want = capture([&]() {
            return propto ? stan::math::lkj_corr_lpdf<true>(L, eta)
                          : stan::math::lkj_corr_lpdf<false>(L, eta);
          });
          const std::string tag = "lkj_corr_lpdf (" + std::to_string(r) + "x" +
                                  std::to_string(c) + ")";
          expect_same_err(tag, got, want, 1);
        }
      }
    }
  }

  // 3. multi_gp_lpdf shape, non-square, w-length, and K=0 / N=0 checks.
  {
    const FunctionSpec* fs =
        function_spec("multi_gp_lpdf", FunctionFamily::Density);
    expect_true("multi_gp_lpdf spec found", fs && fs->density());
    const auto& spec = *fs->density();
    struct MgpCase {
      int64_t yr, yc, sr, sc, wn;
      int want_kind;
    };
    const MgpCase mgp_cases[] = {
        {2, 3, 2, 2, 2, 1},  // y.cols() != Sigma.rows() (OOB read before fix)
        {2, 2, 3, 3, 2, 1},  // y.cols() != Sigma.rows()
        {2, 3, 3, 2, 2, 1},  // Sigma non-square (OOB read before fix)
        {2, 3, 3, 4, 2, 1},  // Sigma non-square
        {3, 2, 2, 2, 2, 1},  // y.rows() != w.size() (OOB read before fix)
        {2, 2, 2, 2, 3, 1},  // y.rows() != w.size()
        {0, 2, 2, 2, 0, 0},  // K = 0: valid, returns 0
        {2, 0, 0, 0, 2, 2},  // N = 0: domain_error (Kernel rows is 0)
    };
    for (const MgpCase& tc : mgp_cases) {
      const Eigen::MatrixXd y = make_mat(tc.yr, tc.yc);
      const Eigen::MatrixXd S = make_mat(tc.sr, tc.sc);
      const Eigen::VectorXd w = Eigen::VectorXd::Ones(tc.wn);
      const std::vector<double> wv(w.data(), w.data() + w.size());
      for (bool propto : {false, true}) {
        for (bool act : {true, false}) {
          const DensityCallPlan plan = density_call_plan(
              spec,
              {mat_arg(tc.yr, tc.yc, act), mat_arg(tc.sr, tc.sc, act),
               vec_arg(tc.wn, act)},
              propto);
          const Outcome got = capture([&]() {
            return stanli::testutil::run_one_op(
                       spec.opcode, {flat_mat(y), flat_mat(S), wv},
                       {act, act, act}, plan.idata, plan.variant)
                .value;
          });
          const Outcome want = capture([&]() {
            return propto ? stan::math::multi_gp_lpdf<true>(y, S, w)
                          : stan::math::multi_gp_lpdf<false>(y, S, w);
          });
          const std::string tag =
              "multi_gp_lpdf y(" + std::to_string(tc.yr) + "x" +
              std::to_string(tc.yc) + ") S(" + std::to_string(tc.sr) + "x" +
              std::to_string(tc.sc) + ") w(" + std::to_string(tc.wn) + ")";
          if (tc.want_kind == 0) {
            expect_true(tag + " ok", got.kind == 0 && want.kind == 0);
            expect_eq(tag + " val", got.val, want.val);
          } else {
            expect_same_err(tag, got, want, tc.want_kind);
          }
        }
      }
    }
  }

  // 4. lkj_cov_lpdf non-square matrix checks (3x2, 2x3).
  {
    const FunctionSpec* fs =
        function_spec("lkj_cov_lpdf", FunctionFamily::Density);
    expect_true("lkj_cov_lpdf spec found", fs && fs->density());
    const auto& spec = *fs->density();
    const std::pair<int64_t, int64_t> cases[] = {{3, 2}, {2, 3}};
    for (auto [r, c] : cases) {
      const Eigen::MatrixXd S = make_mat(r, c);
      const Eigen::VectorXd mu = Eigen::VectorXd::Zero(r);
      const Eigen::VectorXd sig = Eigen::VectorXd::Ones(r);
      const std::vector<double> muv(mu.data(), mu.data() + mu.size());
      const std::vector<double> sigv(sig.data(), sig.data() + sig.size());
      const double eta = 2.0;
      for (bool propto : {false, true}) {
        for (bool act : {true, false}) {
          const DensityCallPlan plan =
              density_call_plan(spec,
                                {mat_arg(r, c, act), vec_arg(r, act),
                                 vec_arg(r, act), scalar_arg(act)},
                                propto);
          const Outcome got = capture([&]() {
            return stanli::testutil::run_one_op(
                       spec.opcode, {flat_mat(S), muv, sigv, {eta}},
                       {act, act, act, act}, plan.idata, plan.variant)
                .value;
          });
          const Outcome want = capture([&]() {
            return propto ? stan::math::lkj_cov_lpdf<true>(S, mu, sig, eta)
                          : stan::math::lkj_cov_lpdf<false>(S, mu, sig, eta);
          });
          const std::string tag = "lkj_cov_lpdf (" + std::to_string(r) + "x" +
                                  std::to_string(c) + ")";
          expect_same_err(tag, got, want, 1);
        }
      }
    }
  }
}

int main() {
  check_fused_cdf_edge_cases();
  check_neg_binomial_2_cancellation();
  check_bernoulli_logit_tails();
  check_neg_binomial_2_zero_count();
  check_neg_binomial_2_zero_count_phi();
  check_density_modes();
  check_scalar_poisson_lcdf();
  check_wiener_single_evaluation();
  using namespace stanli;
  using stan::math::var;

  // ---- uniform_lpdf out of support: -inf, no partials --------------------
  // stan-math reports out-of-support y through an early return that never
  // reaches the partials sink. This was the first instance caught by the
  // dogs_log reference: CmdStan said -inf while stanli said finite.
  {
    auto r = testutil::run_density(OP_UNIFORM_LPDF, {{0.1}, {-100.0}, {0.0}},
                                   {true, false, false});
    expect_eq("uniform oos value", r.value,
              -std::numeric_limits<double>::infinity());
    expect_eq("uniform oos dy", r.grad[0], 0.0);
    auto r2 = testutil::run_density(OP_UNIFORM_LPDF, {{-0.5}, {-100.0}, {0.0}},
                                    {true, false, false});
    var vy = -0.5;
    var lp = stan::math::uniform_lpdf<false>(vy, -100.0, 0.0);
    lp.grad();
    expect_eq("uniform in value", r2.value, lp.val());
    expect_eq("uniform in dy", r2.grad[0], vy.adj());
    stan::math::recover_memory();
  }

  // ---- inv_gamma_lpdf early return: -inf, no partials ------------------
  // Stan Math returns LOG_ZERO before building its partials propagator when
  // any y is nonpositive. The returned value and zero pullback are both part
  // of the contract: a recorder cannot infer them from a build() call that
  // never happens.
  {
    OpList g;
    const int y = g.add_slot(1, true);
    const int alpha = g.add_slot(1, false);
    const int beta = g.add_slot(1, false);
    const int lp_slot = g.add_slot(1, false);
    stanli::testutil::add_density(g, OP_INV_GAMMA_LPDF, {y, alpha, beta},
                                  lp_slot);
    g.result_slot = lp_slot;
    OpListRunner ex(std::move(g));
    ex.value_ptr(alpha)[0] = 2.0;
    ex.value_ptr(beta)[0] = 3.0;

    // Seed the density scratch with a real derivative, then cross support.
    // The second call must not reuse either the value or that derivative.
    ex.params_data()[0] = 1.5;
    double grad = 0;
    const double valid = ex.gradient(&grad);
    var vy = 1.5;
    var valid_ref = stan::math::inv_gamma_lpdf<false>(vy, 2.0, 3.0);
    valid_ref.grad();
    expect_eq("inv_gamma valid value", valid, valid_ref.val());
    expect_ulp("inv_gamma valid dy", grad, vy.adj(), 2);
    stan::math::recover_memory();

    ex.params_data()[0] = -1.0;
    grad = std::numeric_limits<double>::quiet_NaN();
    const double invalid = ex.gradient(&grad);
    var bad_y = -1.0;
    var invalid_ref = stan::math::inv_gamma_lpdf<false>(bad_y, 2.0, 3.0);
    invalid_ref.grad();
    expect_eq("inv_gamma oos value", invalid, invalid_ref.val());
    expect_eq("inv_gamma oos dy", grad, bad_y.adj());
    stan::math::recover_memory();
  }

  // A vector call returns one LOG_ZERO for the whole density. This is the
  // non-rerolled shape lowering emits for a vectorized sampling statement.
  {
    const std::vector<double> yv{1.5, -1.0, 2.25};
    auto r = testutil::run_density(OP_INV_GAMMA_LPDF, {yv, {2.0}, {3.0}},
                                   {true, false, false});
    Eigen::Matrix<var, -1, 1> y_ref(3);
    for (int i = 0; i < 3; ++i) y_ref(i) = yv[(size_t)i];
    var lp_ref = stan::math::inv_gamma_lpdf<false>(y_ref, 2.0, 3.0);
    lp_ref.grad();
    expect_eq("inv_gamma vector value", r.value, lp_ref.val());
    for (int i = 0; i < 3; ++i)
      expect_eq("inv_gamma vector dy" + std::to_string(i), r.grad[(size_t)i],
                y_ref(i).adj());
    stan::math::recover_memory();
  }

  // A literal early return is disconnected, not merely an edge whose local
  // derivative happens to be zero. Squaring -inf sends an infinite adjoint
  // toward the density; Stan leaves y untouched rather than forming inf * 0.
  {
    OpList g;
    const int y = g.add_slot(1, true);
    const int alpha = g.add_slot(1, false);
    const int beta = g.add_slot(1, false);
    const int lp_slot = g.add_slot(1, false);
    const int squared = g.add_slot(1, false);
    stanli::testutil::add_density(g, OP_INV_GAMMA_LPDF, {y, alpha, beta},
                                  lp_slot);
    g.add_op(OP_SQUARE, {lp_slot}, squared);
    g.result_slot = squared;
    OpListRunner ex(std::move(g));
    ex.value_ptr(alpha)[0] = 2.0;
    ex.value_ptr(beta)[0] = 3.0;
    ex.params_data()[0] = -1.0;
    double grad = std::numeric_limits<double>::quiet_NaN();
    const double value = ex.gradient(&grad);

    var y_ref = -1.0;
    var lp_ref = stan::math::inv_gamma_lpdf<false>(y_ref, 2.0, 3.0);
    var value_ref = stan::math::square(lp_ref);
    value_ref.grad();
    expect_eq("inv_gamma disconnected value", value, value_ref.val());
    expect_eq("inv_gamma disconnected dy", grad, y_ref.adj());
    stan::math::recover_memory();
  }

  // Conversely, a normal build remains connected even when its local
  // derivative happens to be zero. At y=beta/(alpha+1), inv_gamma's d/dy is
  // exactly zero; an infinite upstream adjoint therefore produces NaN on
  // both Stan's edge and the OpList edge. The connectivity flag must not
  // suppress that multiplication.
  {
    OpList g;
    const int y = g.add_slot(1, true);
    const int alpha = g.add_slot(1, false);
    const int beta = g.add_slot(1, false);
    const int infinity = g.add_slot(1, false);
    const int lp_slot = g.add_slot(1, false);
    const int scaled = g.add_slot(1, false);
    stanli::testutil::add_density(g, OP_INV_GAMMA_LPDF, {y, alpha, beta},
                                  lp_slot);
    g.add_op(OP_MUL, {lp_slot, infinity}, scaled);
    g.result_slot = scaled;
    OpListRunner ex(std::move(g));
    ex.value_ptr(alpha)[0] = 2.0;
    ex.value_ptr(beta)[0] = 3.0;
    ex.value_ptr(infinity)[0] = std::numeric_limits<double>::infinity();
    ex.params_data()[0] = 1.0;
    double grad = 0;
    const double value = ex.gradient(&grad);

    var y_ref = 1.0;
    var lp_ref = stan::math::inv_gamma_lpdf<false>(y_ref, 2.0, 3.0);
    var value_ref = lp_ref * std::numeric_limits<double>::infinity();
    value_ref.grad();
    expect_eq("inv_gamma connected value", value, value_ref.val());
    expect_nan("inv_gamma connected dy", grad, y_ref.adj());
    stan::math::recover_memory();
  }

  // The fused elementwise kernel reuses one sink across lanes. An invalid
  // lane between valid lanes must record LOG_ZERO and zero only its own
  // partial, without inheriting the preceding lane's value.
  {
    const std::vector<double> yv{1.5, -1.0, 2.25};
    const EltRun r =
        run_elt_fused(OP_INV_GAMMA_LPDF, 0x01, 3, {yv, {2.0}, {3.0}},
                      {true, false, false}, {});
    double total = 0;
    for (int i = 0; i < 3; ++i) {
      var y_ref = yv[(size_t)i];
      var lp_ref = stan::math::inv_gamma_lpdf<false>(y_ref, 2.0, 3.0);
      lp_ref.grad();
      total += lp_ref.val();
      expect_eq("inv_gamma elt value" + std::to_string(i), r.out[(size_t)i],
                lp_ref.val());
      expect_ulp("inv_gamma elt dy" + std::to_string(i), r.grad[(size_t)i],
                 y_ref.adj(), 1);
      stan::math::recover_memory();
    }
    expect_eq("inv_gamma elt sum", r.value, total);
  }

  // Connectivity is per lane in the fused form: only the invalid lane is
  // disconnected when downstream arithmetic sends it an infinite adjoint.
  {
    const std::vector<double> yv{1.5, -1.0, 2.25};
    OpList g;
    const int y = g.add_slot(3, true);
    const int alpha = g.add_slot(1, false);
    const int beta = g.add_slot(1, false);
    const int lp = g.add_slot(3, false);
    const int squared = g.add_slot(3, false);
    const int total = g.add_slot(1, false);
    Op density;
    density.opcode = OP_INV_GAMMA_LPDF;
    density.variant = 0x41;
    density.out = lp;
    density.in[0] = y;
    density.in[1] = alpha;
    density.in[2] = beta;
    density.n_in = 3;
    g.ops.push_back(density);
    g.add_op(OP_SQUARE, {lp}, squared);
    g.add_op(OP_SUM_VEC, {squared}, total);
    g.result_slot = total;
    OpListRunner ex(std::move(g));
    ex.value_ptr(alpha)[0] = 2.0;
    ex.value_ptr(beta)[0] = 3.0;
    for (int i = 0; i < 3; ++i) ex.params_data()[i] = yv[(size_t)i];
    double grad[3] = {0, 0, 0};
    const double value = ex.gradient(grad);

    double value_ref = 0;
    for (int i = 0; i < 3; ++i) {
      var y_ref = yv[(size_t)i];
      var lp_ref = stan::math::inv_gamma_lpdf<false>(y_ref, 2.0, 3.0);
      var squared_ref = stan::math::square(lp_ref);
      squared_ref.grad();
      value_ref += squared_ref.val();
      expect_ulp("inv_gamma elt disconnected dy" + std::to_string(i), grad[i],
                 y_ref.adj(), 2);
      stan::math::recover_memory();
    }
    expect_eq("inv_gamma elt disconnected value", value, value_ref);
  }

  // Each density's value and active gradients against the same call with
  // the same activity.
  check_density(
      "normal ppp", OP_NORMAL_LPDF, {ys, {0.25}, {1.4}}, {true, true, true}, {},
      [](DensityArgs& a) {
        return stan::math::normal_lpdf<false>(a.v(0), a.s(1), a.s(2));
      },
      nullptr, 20);
  check_density(
      "normal dpp", OP_NORMAL_LPDF, {ys, {0.25}, {1.4}}, {false, true, true},
      {},
      [](DensityArgs& a) {
        return stan::math::normal_lpdf<false>(a.d(0), a.s(1), a.s(2));
      },
      nullptr, 20);
  check_density(
      "normal dpd", OP_NORMAL_LPDF,
      {ys, {0.1, -0.2, 0.3, 0.05, -0.6}, {15, 10, 16, 11, 9}},
      {false, true, false}, {},
      [](DensityArgs& a) {
        return stan::math::normal_lpdf<false>(a.d(0), a.v(1), a.d(2));
      },
      nullptr, 2);
  check_density("cauchy", OP_CAUCHY_LPDF, {{2.3}, {0.0}, {5.0}},
                {true, false, false}, {}, [](DensityArgs& a) {
                  return stan::math::cauchy_lpdf<false>(a.s(0), a.x(1), a.x(2));
                });
  // The true values are 60-digit mpmath sums. Measured distances: gamma 1.2
  // ULP (Stan Math 0.2), beta 12.6 (Stan Math 8.6; the parts of each term,
  // near 2.5, cancel to about -0.3), poisson_log 0.5 (Stan Math 1.5).
  const TrueValue gamma_true{-6.009524254425120677630044, 2};
  check_density(
      "gamma", OP_GAMMA_LPDF, {pos, {2.5}, {1.3}}, {false, true, true}, {},
      [](DensityArgs& a) {
        return stan::math::gamma_lpdf<false>(a.d(0), a.s(1), a.s(2));
      },
      &gamma_true);
  const TrueValue beta_true{-1.391052561855696237877767, 13};
  check_density(
      "beta", OP_BETA_LPDF, {unit, {2.0}, {3.0}}, {false, true, true}, {},
      [](DensityArgs& a) {
        return stan::math::beta_lpdf<false>(a.d(0), a.s(1), a.s(2));
      },
      &beta_true);
  const TrueValue poisson_log_true{-9.551567405713508420507613, 1};
  check_density(
      "poisson_log", OP_POISSON_LOG_LPMF, {{0.2, 0.4, 0.6, 0.8, 1.0}}, {true},
      {2, 0, 5, 1, 3},
      [](DensityArgs& a) {
        return stan::math::poisson_log_lpmf<false>(
            std::vector<int>{2, 0, 5, 1, 3}, a.v(0));
      },
      &poisson_log_true, 8);
  check_density(
      "bernoulli_logit", OP_BERNOULLI_LOGIT_LPMF, {{0.5, -1.2, 0.3, 2.0, -0.7}},
      {true}, {1, 0, 0, 1, 1},
      [](DensityArgs& a) {
        return stan::math::bernoulli_logit_lpmf<false>(
            std::vector<int>{1, 0, 0, 1, 1}, a.v(0));
      },
      nullptr, 2);

  // ---- student_t_lpdf(y_data, nu_ps, mu_ps, sigma_ps) --------------------
  {
    // Every argument marked active, so the kernel promotes y to rvar too.
    auto r = testutil::run_one_op(OP_STUDENT_T_LPDF, {ys, {4.0}, {0.25}, {1.4}},
                                  {false, true, true, true}, {},
                                  DensityMode::all_active(4).byte());
    Eigen::Map<Eigen::VectorXd> ymap(ys.data(), N);
    var vnu = 4.0, vmu = 0.25, vsig = 1.4;
    var lp = stan::math::student_t_lpdf<false>(ymap, vnu, vmu, vsig);
    lp.grad();
    expect_eq("student_t value", r.value, lp.val());
    expect_close("student_t dnu", r.grad[0], vnu.adj());
    expect_close("student_t dmu", r.grad[1], vmu.adj());
    expect_close("student_t dsigma", r.grad[2], vsig.adj());
    stan::math::recover_memory();

    // Same-activity reference: y promoted to var as the kernel promotes it
    // to rvar. The recorder mechanism must be bitwise here.
    Eigen::Matrix<var, -1, 1> vy(N);
    for (int i = 0; i < N; ++i) vy(i) = ys[i];
    var wnu = 4.0, wmu = 0.25, wsig = 1.4;
    var lp2 = stan::math::student_t_lpdf<false>(vy, wnu, wmu, wsig);
    lp2.grad();
    expect_eq("student_t allvar value", r.value, lp2.val());
    expect_ulp("student_t allvar dnu", r.grad[0], wnu.adj(), 2);
    expect_ulp("student_t allvar dmu", r.grad[1], wmu.adj(), 8);
    expect_ulp("student_t allvar dsigma", r.grad[2], wsig.adj(), 2);
    stan::math::recover_memory();
  }

  // ---- native Bernoulli forwards vs the pinned Stan Math checkout --------
  // Bit 0 selects activity and bit 7 propto: the four full/propto x
  // active/inactive cases for a one-real-argument density.
  {
    struct Dist {
      uint16_t opcode;
      const char* tag;
      std::vector<double> vector_theta;
      double scalar_theta;
    };
    const Dist dists[] = {
        {OP_BERNOULLI_LPMF, "bernoulli native", {0.2, 0.7, 0.4, 0.9}, 0.4},
        {OP_BERNOULLI_LOGIT_LPMF,
         "bernoulli_logit native",
         {-2.0, 0.3, 1.4, -0.7},
         0.3}};
    const std::vector<int> y{1, 0, 1, 0};
    struct VariantCase {
      uint8_t variant;
      const char* tag;
    };
    const VariantCase variants[] = {{0x01u, "active full"},
                                    {0x00u, "inactive full"},
                                    {0x81u, "active propto"},
                                    {0x80u, "inactive propto"}};

    for (const Dist& d : dists) {
      check_bernoulli_run(std::string(d.tag) + " scalar/scalar", d.opcode, 1,
                          {1}, {d.scalar_theta}, true);
      check_bernoulli_run(std::string(d.tag) + " vector/vector", d.opcode, 1, y,
                          d.vector_theta, false);
      check_bernoulli_run(std::string(d.tag) + " vector/broadcast", d.opcode, 1,
                          y, {d.scalar_theta}, false);
      for (const VariantCase& c : variants)
        check_bernoulli_run(std::string(d.tag) + " " + c.tag, d.opcode,
                            c.variant, y, d.vector_theta, false);

      // Reroll emits both vector and broadcast elementwise forms. Exercise
      // explicit active and inactive masks under both template flags.
      check_bernoulli_elt(std::string(d.tag) + " elt vector full", d.opcode,
                          0x01u, y, d.vector_theta);
      check_bernoulli_elt(std::string(d.tag) + " elt broadcast full", d.opcode,
                          0x01u, y, {d.scalar_theta});
      check_bernoulli_elt(std::string(d.tag) + " elt vector propto", d.opcode,
                          0x81u, y, d.vector_theta);
      check_bernoulli_elt(std::string(d.tag) + " elt broadcast propto",
                          d.opcode, 0x81u, y, {d.scalar_theta});
      check_bernoulli_elt(std::string(d.tag) + " elt inactive full", d.opcode,
                          0x02u, y, d.vector_theta);
      check_bernoulli_elt(std::string(d.tag) + " elt inactive propto", d.opcode,
                          0x80u, y, {d.scalar_theta});
    }
  }

  // Bernoulli probability endpoints are valid inputs. Pin the exact values
  // and partials on both outcomes at the endpoint, its adjacent representable
  // interior value, and one ordinary interior point.
  {
    const double p[] = {0.0, std::nextafter(0.0, 1.0), 0.4,
                        std::nextafter(1.0, 0.0), 1.0};
    for (int y = 0; y <= 1; ++y)
      for (size_t i = 0; i < sizeof(p) / sizeof(p[0]); ++i)
        check_bernoulli_run(
            "bernoulli p-grid y" + std::to_string(y) + " p" + std::to_string(i),
            OP_BERNOULLI_LPMF, 0, {y}, {p[i]}, true);
  }

  // Stan Math's logit implementation has asymmetric strict cutoff
  // comparisons: value uses z > 20 and z < -20, while the partial's middle
  // arm includes z == -20. Test both exact cutoffs, both outcomes and the
  // accepted infinities against it; the finite points past the cutoffs,
  // where stanli keeps the exact forms, are held to true values in
  // check_bernoulli_logit_tails.
  {
    const double inf = std::numeric_limits<double>::infinity();
    const double z[] = {
        -inf, std::nextafter(-20.0, -inf), -20.0, std::nextafter(-20.0, inf),
        0.0,  std::nextafter(20.0, -inf),  20.0,  std::nextafter(20.0, inf),
        inf};
    for (int y = 0; y <= 1; ++y) {
      const double sign = 2.0 * y - 1.0;
      for (size_t i = 0; i < sizeof(z) / sizeof(z[0]); ++i)
        if (std::abs(z[i]) <= 20.0 || std::isinf(z[i]))
          check_bernoulli_run("bernoulli_logit z-grid y" + std::to_string(y) +
                                  " z" + std::to_string(i),
                              OP_BERNOULLI_LOGIT_LPMF, 0, {y}, {sign * z[i]},
                              true);
    }

    // One summed vector call reaches Eigen's packet exp, reduction, and
    // vector partial assignment. Alternate outcomes while preserving z so
    // every strict cutoff/tail arm appears in that one call.
    std::vector<int> grid_y;
    std::vector<double> grid_theta;
    for (size_t i = 0; i < sizeof(z) / sizeof(z[0]); ++i) {
      const int y = (int)(i & 1u);
      grid_y.push_back(y);
      grid_theta.push_back((2.0 * y - 1.0) * z[i]);
    }
    check_bernoulli_run("bernoulli_logit vector cutoff grid",
                        OP_BERNOULLI_LOGIT_LPMF, 0, grid_y, grid_theta, false);

    // Odd length forces a packet remainder, with terms on both sides of the
    // cutoffs. The true value is a 60-digit mpmath sum.
    const double irregular_true = -114.1978080116728099019022;
    check_bernoulli_run("bernoulli_logit vector irregular",
                        OP_BERNOULLI_LOGIT_LPMF, 0,
                        {1, 0, 1, 1, 0, 0, 1, 0, 1, 0, 1},
                        {-37.25, 0.03125, 19.75, -0.875, 20.125, -19.875, 7.3,
                         -2.6, 0.0, 41.0, -13.125},
                        false, &irregular_true);

    // A longer deterministic spread, with terms on both sides of the
    // cutoffs.
    std::vector<int> random_y;
    std::vector<double> random_theta;
    uint64_t state = 0x243f6a8885a308d3ULL;
    for (int i = 0; i < 257; ++i) {
      state = state * 6364136223846793005ULL + 1442695040888963407ULL;
      random_y.push_back((int)(state & 1u));
      const double unit = static_cast<double>(state >> 11) * 0x1.0p-53;
      random_theta.push_back(80.0 * unit - 40.0);
    }
    // 130 of the 257 terms are past the cutoffs; the true value is a
    // 60-digit mpmath sum.
    const double spread_true = -2829.667205949281750764484;
    check_bernoulli_run("bernoulli_logit vector deterministic spread",
                        OP_BERNOULLI_LOGIT_LPMF, 0, random_y, random_theta,
                        false, &spread_true);
  }

  // Invalid inputs must throw the same exception category and diagnostic as
  // Stan Math, including validation order. The summed kernel binds outcomes
  // as a vector, so the reference does too even for a single invalid lane.
  {
    auto check_bernoulli_exception =
        [&](const std::string& tag, uint16_t opcode, const std::vector<int>& y,
            double theta) {
          const CapturedException got = capture_exception(
              [&] { (void)run_bernoulli_variant(opcode, 1, y, {theta}); });
          const CapturedException want = capture_exception([&] {
            const Eigen::VectorXi y_ref = as_int_vector(y);
            if (opcode == OP_BERNOULLI_LPMF)
              (void)stan::math::bernoulli_lpmf<false>(y_ref, theta);
            else
              (void)stan::math::bernoulli_logit_lpmf<false>(y_ref, theta);
          });
          expect_exception_parity(tag, got, want);
        };
    check_bernoulli_exception("bernoulli invalid y", OP_BERNOULLI_LPMF,
                              {1, 2, 0}, 0.4);
    check_bernoulli_exception("bernoulli probability low", OP_BERNOULLI_LPMF,
                              {1, 0}, -0.1);
    check_bernoulli_exception("bernoulli probability high", OP_BERNOULLI_LPMF,
                              {1, 0}, 1.1);
    check_bernoulli_exception("bernoulli probability nan", OP_BERNOULLI_LPMF,
                              {1, 0}, std::numeric_limits<double>::quiet_NaN());
    check_bernoulli_exception("bernoulli_logit invalid y",
                              OP_BERNOULLI_LOGIT_LPMF, {1, -1, 0}, 0.3);
    check_bernoulli_exception("bernoulli_logit nan", OP_BERNOULLI_LOGIT_LPMF,
                              {1, 0}, std::numeric_limits<double>::quiet_NaN());

    // Empty Bernoulli validates theta before its size-zero return; logit does
    // the size-zero return first. Both orderings are observable and pinned.
    check_bernoulli_exception("bernoulli empty nan", OP_BERNOULLI_LPMF, {},
                              std::numeric_limits<double>::quiet_NaN());
    check_bernoulli_exception("bernoulli_logit empty nan",
                              OP_BERNOULLI_LOGIT_LPMF, {},
                              std::numeric_limits<double>::quiet_NaN());
  }

  // Empty calls return a literal constant, so an infinite downstream
  // adjoint must leave theta at +0 rather than form infinity * 0. Conversely,
  // a valid logit call at +infinity has a connected edge whose local partial
  // is -0, and therefore must produce NaN under the same upstream adjoint.
  {
    const double inf = std::numeric_limits<double>::infinity();
    for (uint16_t opcode : {OP_BERNOULLI_LPMF, OP_BERNOULLI_LOGIT_LPMF}) {
      const auto got = run_bernoulli_scaled(opcode, 1, {}, 0.4, inf);
      Eigen::VectorXi y_ref(0);
      var theta_ref = 0.4;
      var lp_ref =
          opcode == OP_BERNOULLI_LPMF
              ? stan::math::bernoulli_lpmf<false>(y_ref, theta_ref)
              : stan::math::bernoulli_logit_lpmf<false>(y_ref, theta_ref);
      var result_ref = lp_ref * inf;
      result_ref.grad();
      expect_nan(std::string(opcode == OP_BERNOULLI_LPMF ? "bernoulli"
                                                         : "bernoulli_logit") +
                     " empty scaled value",
                 got.value, result_ref.val());
      expect_eq(std::string(opcode == OP_BERNOULLI_LPMF ? "bernoulli"
                                                        : "bernoulli_logit") +
                    " empty scaled grad",
                got.grad[0], theta_ref.adj());
      stan::math::recover_memory();
    }

    const auto got =
        run_bernoulli_scaled(OP_BERNOULLI_LOGIT_LPMF, 1, {1}, inf, inf);
    Eigen::VectorXi y_ref(1);
    y_ref[0] = 1;
    var theta_ref = inf;
    var lp_ref = stan::math::bernoulli_logit_lpmf<false>(y_ref, theta_ref);
    var result_ref = lp_ref * inf;
    result_ref.grad();
    expect_nan("bernoulli_logit connected value", got.value, result_ref.val());
    expect_nan("bernoulli_logit connected grad", got.grad[0], theta_ref.adj());
    stan::math::recover_memory();
  }

  check_bernoulli_scratch_reset("bernoulli scratch", OP_BERNOULLI_LPMF);
  check_bernoulli_scratch_reset("bernoulli_logit scratch",
                                OP_BERNOULLI_LOGIT_LPMF);

  // ---- elementwise variant (bit 6) vs the scalar lanes it replaces --------
  {
    std::vector<double> mus{0.1, -0.2, 0.3, 0.05, -0.6};

    // The gauss_mix shape: y data vector, mu/sigma broadcast scalar params.
    check_elt("elt normal svv", OP_NORMAL_LPDF, 0x06, N, {ys, {0.25}, {1.4}},
              {false, true, true});
    check_elt("elt normal svv propto", OP_NORMAL_LPDF, 0x86, N,
              {ys, {0.25}, {1.4}}, {false, true, true});

    // Every activity mask, propto off and on, all-vector arguments.
    for (unsigned m = 1; m < 8; ++m) {
      check_elt("elt normal mask" + std::to_string(m), OP_NORMAL_LPDF,
                (uint8_t)m, N, {ys, mus, pos}, {true, true, true});
      check_elt("elt normal mask" + std::to_string(m) + " propto",
                OP_NORMAL_LPDF, (uint8_t)(0x80u | m), N, {ys, mus, pos},
                {true, true, true});
    }

    // idata-outcome lpmfs: fused idata is the concatenated outcomes, each
    // lane carries its own element.
    std::vector<int> yb{1, 0, 0, 1, 1};
    std::vector<double> alpha{0.5, -1.2, 0.3, 2.0, -0.7};
    check_elt("elt bern_logit", OP_BERNOULLI_LOGIT_LPMF, 0x81, N, {alpha},
              {true}, yb, [&](int64_t i) { return std::vector<int>{yb[i]}; });
    std::vector<int> counts{3, 0, 7, 1, 2};
    check_elt("elt neg_binom2 vs", OP_NEG_BINOMIAL_2_LPMF, 0x03, N,
              {pos, {3.5}}, {true, true}, counts,
              [&](int64_t i) { return std::vector<int>{counts[i]}; });

    // binomial: int groups; y vector, trials a language-level scalar.
    // The elementwise binomials leave the recorder out entirely, so every
    // shape they branch on is pinned against the lanes: both distributions,
    // propto off and on, and a broadcast probability against a vector one.
    const std::vector<int> fused_b =
        testutil::int_groups_idata({{{3, 0, 7, 1, 2}}, {{20}, true}});
    const auto lane_b = [&](int64_t i) {
      return testutil::int_groups_idata({{{counts[i]}, true}, {{20}, true}});
    };
    for (uint8_t v : {0x01, 0x81}) {
      const std::string tag = v == 0x01 ? "" : " propto";
      check_elt("elt binomial" + tag, OP_BINOMIAL_LPMF, v, N, {unit}, {true},
                fused_b, lane_b);
      check_elt("elt binomial scalar" + tag, OP_BINOMIAL_LPMF, v, N, {{0.4}},
                {true}, fused_b, lane_b);
      check_elt("elt binomial_logit" + tag, OP_BINOMIAL_LOGIT_LPMF, v, N, {mus},
                {true}, fused_b, lane_b);
      check_elt("elt binomial_logit scalar" + tag, OP_BINOMIAL_LOGIT_LPMF, v, N,
                {{-0.3}}, {true}, fused_b, lane_b);
    }
    // n == 0 and n == N are separate branches of the value and the partial.
    std::vector<int> edge{0, 20, 0, 20, 10};
    check_elt(
        "elt binomial edges", OP_BINOMIAL_LPMF, 0x01, N, {unit}, {true},
        testutil::int_groups_idata({{edge}, {{20}, true}}), [&](int64_t i) {
          return testutil::int_groups_idata({{{edge[i]}, true}, {{20}, true}});
        });
  }

  // The two-integer-group cdfs. binomial and beta_binomial carry an
  // outcome group and a trials group, the same IntGroups their lpmfs use,
  // where a language-level scalar broadcasts. Every combination of
  // the three group forms -- vector, scalar, and the array of one that is
  // a container rather than a scalar -- reaches a different stan-math
  // overload, which is why each one is pinned rather than just the vector
  // case.
  {
    const std::vector<double> th3{0.2, 0.5, 0.75};
    const std::vector<double> a3{2.0, 3.0, 4.0};
    const std::vector<double> b3{1.3, 1.4, 1.5};
    auto ivec = [](std::vector<int> v) {
      Eigen::VectorXi x((Eigen::Index)v.size());
      for (size_t i = 0; i < v.size(); ++i) x((Eigen::Index)i) = v[i];
      return x;
    };
    // Both groups vectors.
    check_density("binomial_lcdf vv", OP_BINOMIAL_LCDF, {th3}, {true},
                  testutil::int_groups_idata({{{1, 2, 3}}, {{5, 7, 9}}}),
                  [&](DensityArgs& a) {
                    return stan::math::binomial_lcdf(ivec({1, 2, 3}),
                                                     ivec({5, 7, 9}), a.v(0));
                  });
    // Scalar outcome against a vector of trials.
    check_density("binomial_lcdf sv", OP_BINOMIAL_LCDF, {th3}, {true},
                  testutil::int_groups_idata({{{3}, true}, {{5, 7, 9}}}),
                  [&](DensityArgs& a) {
                    return stan::math::binomial_lcdf(3, ivec({5, 7, 9}),
                                                     a.v(0));
                  });
    // Both groups scalars, broadcast across the real argument's lanes.
    check_density(
        "binomial_lcdf ss", OP_BINOMIAL_LCDF, {th3}, {true},
        testutil::int_groups_idata({{{3}, true}, {{9}, true}}),
        [](DensityArgs& a) { return stan::math::binomial_lcdf(3, 9, a.v(0)); });
    // An array of one is a container: it must not be confused with the
    // scalar form, which is what the scalar flag exists to distinguish.
    check_density(
        "binomial_lccdf 11", OP_BINOMIAL_LCCDF, {{0.4}}, {true},
        testutil::int_groups_idata({{{2}}, {{7}}}), [&](DensityArgs& a) {
          return stan::math::binomial_lccdf(ivec({2}), ivec({7}), a.v(0));
        });
    // beta_binomial: the same two groups, then two real arguments.
    check_density("beta_binomial_cdf vv", OP_BETA_BINOMIAL_CDF, {a3, b3},
                  {true, true},
                  testutil::int_groups_idata({{{1, 2, 3}}, {{5, 7, 9}}}),
                  [&](DensityArgs& a) {
                    return stan::math::beta_binomial_cdf(
                        ivec({1, 2, 3}), ivec({5, 7, 9}), a.v(0), a.v(1));
                  });
    check_density(
        "beta_binomial_lccdf ss", OP_BETA_BINOMIAL_LCCDF, {a3, b3},
        {true, true}, testutil::int_groups_idata({{{3}, true}, {{9}, true}}),
        [](DensityArgs& a) {
          return stan::math::beta_binomial_lccdf(3, 9, a.v(0), a.v(1));
        });
  }

  // wiener with every argument a vector, through the all-active default
  // variant. The activity table in check_wiener_single_evaluation holds the
  // scalar and mixed shapes.
  {
    using stan::math::var;
    using VecV = Eigen::Matrix<var, -1, 1>;
    std::vector<double> wy{1.45, 1.54}, wa{1.15, 1.24}, wt{0.15, 0.24},
        wb{0.40, 0.49}, wd{0.05, 0.14};
    auto vec = [](const std::vector<double>& v) {
      VecV x(v.size());
      for (size_t i = 0; i < v.size(); ++i) x(i) = v[i];
      return x;
    };
    auto grads = [&](const std::string& tag,
                     const std::vector<std::vector<double>>& vals,
                     const std::vector<var*>& scalars,
                     const std::vector<VecV*>& vectors) {
      // Slot order: any vector slot's elements then the next slot's, matching
      // run_op_sum's parameter concatenation.
      auto r = stanli::testutil::run_op_sum(OP_WIENER_LPDF, 1, vals,
                                            std::vector<bool>(5, true), {},
                                            DensityMode::all_active(5).byte());
      size_t gi = 0;
      for (size_t k = 0; k < 5; ++k) {
        if (vectors[k]) {
          for (int i = 0; i < vectors[k]->size(); ++i)
            expect_eq(tag + " g" + std::to_string(gi), r.grad[gi],
                      (*vectors[k])(i).adj()),
                ++gi;
        } else {
          expect_eq(tag + " g" + std::to_string(gi), r.grad[gi],
                    scalars[k]->adj()),
              ++gi;
        }
      }
      return r;
    };
    {
      VecV y = vec(wy), a = vec(wa), t = vec(wt), b = vec(wb), d = vec(wd);
      var lp = stan::math::wiener_lpdf<false>(y, a, t, b, d);
      lp.grad();
      auto r = grads("wiener all-vector", {wy, wa, wt, wb, wd},
                     {nullptr, nullptr, nullptr, nullptr, nullptr},
                     {&y, &a, &t, &b, &d});
      expect_eq("wiener all-vector lp", r.value, lp.val());
      stan::math::recover_memory();
    }
  }

  // The var-tape cdfs: von_mises_{cdf,lcdf,lccdf} and
  // neg_binomial_2_{lcdf,lccdf}. The recorder cannot evaluate these at all
  // -- they do arithmetic on the autodiff scalar rather than going through
  // stan-math's partials propagator -- so the kernel binds every argument
  // as var on a nested tape (matrix_fns.cpp). The reference below binds
  // every argument as var too, so this is same-activity and bitwise: no
  // tolerance, and no evaluation-order divergence to bound.
  {
    using stan::math::var;
    using VecV = Eigen::Matrix<var, -1, 1>;
    auto vec = [](const std::vector<double>& v) {
      VecV x((Eigen::Index)v.size());
      for (size_t i = 0; i < v.size(); ++i) x((Eigen::Index)i) = v[i];
      return x;
    };
    auto ivec = [](std::vector<int> v) {
      Eigen::VectorXi x((Eigen::Index)v.size());
      for (size_t i = 0; i < v.size(); ++i) x((Eigen::Index)i) = v[i];
      return x;
    };
    const std::vector<double> vy{0.30, -0.50}, vmu{0.10, 0.20}, vk{1.50, 2.50};
    // Every argument a vector, then a length-1 slot beside them: that slot
    // has to reach stan-math as a scalar, because its sequence views
    // broadcast a scalar but require a vector to match the others' size.
    struct VonMises {
      uint16_t opcode;
      const char* tag;
      std::function<var(const VecV&, const VecV&, const VecV&)> vvv;
      std::function<var(const VecV&, const var&, const var&)> vss;
      std::function<var(const var&, const var&, const var&)> sss;
    };
    const VonMises kVm[3] = {{OP_VON_MISES_CDF, "von_mises_cdf",
                              [](const VecV& y, const VecV& m, const VecV& k) {
                                return stan::math::von_mises_cdf(y, m, k);
                              },
                              [](const VecV& y, const var& m, const var& k) {
                                return stan::math::von_mises_cdf(y, m, k);
                              },
                              [](const var& y, const var& m, const var& k) {
                                return stan::math::von_mises_cdf(y, m, k);
                              }},
                             {OP_VON_MISES_LCDF, "von_mises_lcdf",
                              [](const VecV& y, const VecV& m, const VecV& k) {
                                return stan::math::von_mises_lcdf(y, m, k);
                              },
                              [](const VecV& y, const var& m, const var& k) {
                                return stan::math::von_mises_lcdf(y, m, k);
                              },
                              [](const var& y, const var& m, const var& k) {
                                return stan::math::von_mises_lcdf(y, m, k);
                              }},
                             {OP_VON_MISES_LCCDF, "von_mises_lccdf",
                              [](const VecV& y, const VecV& m, const VecV& k) {
                                return stan::math::von_mises_lccdf(y, m, k);
                              },
                              [](const VecV& y, const var& m, const var& k) {
                                return stan::math::von_mises_lccdf(y, m, k);
                              },
                              [](const var& y, const var& m, const var& k) {
                                return stan::math::von_mises_lccdf(y, m, k);
                              }}};
    for (const VonMises& c : kVm) {
      {
        auto r = stanli::testutil::run_density(c.opcode, {vy, vmu, vk},
                                               {true, true, true});
        VecV y = vec(vy), m = vec(vmu), k = vec(vk);
        var lp = c.vvv(y, m, k);
        lp.grad();
        expect_eq(std::string(c.tag) + " vvv value", r.value, lp.val());
        for (int i = 0; i < 2; ++i) {
          expect_eq(std::string(c.tag) + " vvv dy" + std::to_string(i),
                    r.grad[(size_t)i], y(i).adj());
          expect_eq(std::string(c.tag) + " vvv dmu" + std::to_string(i),
                    r.grad[(size_t)(2 + i)], m(i).adj());
          expect_eq(std::string(c.tag) + " vvv dk" + std::to_string(i),
                    r.grad[(size_t)(4 + i)], k(i).adj());
        }
        stan::math::recover_memory();
      }
      {
        auto r = stanli::testutil::run_density(
            c.opcode, {vy, {vmu[0]}, {vk[0]}}, {true, true, true});
        VecV y = vec(vy);
        var m = vmu[0], k = vk[0];
        var lp = c.vss(y, m, k);
        lp.grad();
        expect_eq(std::string(c.tag) + " vss value", r.value, lp.val());
        for (int i = 0; i < 2; ++i)
          expect_eq(std::string(c.tag) + " vss dy" + std::to_string(i),
                    r.grad[(size_t)i], y(i).adj());
        expect_eq(std::string(c.tag) + " vss dmu", r.grad[2], m.adj());
        expect_eq(std::string(c.tag) + " vss dk", r.grad[3], k.adj());
        stan::math::recover_memory();
      }
      {
        auto r = stanli::testutil::run_density(
            c.opcode, {{vy[0]}, {vmu[0]}, {vk[0]}}, {true, true, true});
        var y = vy[0], m = vmu[0], k = vk[0];
        var lp = c.sss(y, m, k);
        lp.grad();
        expect_eq(std::string(c.tag) + " sss value", r.value, lp.val());
        expect_eq(std::string(c.tag) + " sss dy", r.grad[0], y.adj());
        expect_eq(std::string(c.tag) + " sss dmu", r.grad[1], m.adj());
        expect_eq(std::string(c.tag) + " sss dk", r.grad[2], k.adj());
        stan::math::recover_memory();
      }
    }
    // neg_binomial_2: the outcome rides in idata, so the real arguments are
    // the only propagator edges. Both a per-lane outcome and the scalar
    // form the lowering replicates to the lane count.
    const std::vector<double> vmn{2.00, 3.00}, vphi{1.50, 2.50};
    struct Nb2 {
      uint16_t opcode;
      const char* tag;
      std::function<var(const Eigen::VectorXi&, const VecV&, const VecV&)> vv;
      std::function<var(const Eigen::VectorXi&, const var&, const var&)> ss;
    };
    const Nb2 kNb[2] = {
        {OP_NEG_BINOMIAL_2_LCDF, "neg_binomial_2_lcdf",
         [](const Eigen::VectorXi& n, const VecV& m, const VecV& p) {
           return stan::math::neg_binomial_2_lcdf(n, m, p);
         },
         [](const Eigen::VectorXi& n, const var& m, const var& p) {
           return stan::math::neg_binomial_2_lcdf(n, m, p);
         }},
        {OP_NEG_BINOMIAL_2_LCCDF, "neg_binomial_2_lccdf",
         [](const Eigen::VectorXi& n, const VecV& m, const VecV& p) {
           return stan::math::neg_binomial_2_lccdf(n, m, p);
         },
         [](const Eigen::VectorXi& n, const var& m, const var& p) {
           return stan::math::neg_binomial_2_lccdf(n, m, p);
         }}};
    for (const Nb2& c : kNb) {
      {
        auto r = stanli::testutil::run_density(c.opcode, {vmn, vphi},
                                               {true, true}, {1, 3});
        VecV m = vec(vmn), p = vec(vphi);
        var lp = c.vv(ivec({1, 3}), m, p);
        lp.grad();
        expect_eq(std::string(c.tag) + " vv value", r.value, lp.val());
        for (int i = 0; i < 2; ++i) {
          expect_eq(std::string(c.tag) + " vv dmu" + std::to_string(i),
                    r.grad[(size_t)i], m(i).adj());
          expect_eq(std::string(c.tag) + " vv dphi" + std::to_string(i),
                    r.grad[(size_t)(2 + i)], p(i).adj());
        }
        stan::math::recover_memory();
      }
      {
        auto r = stanli::testutil::run_density(c.opcode, {{vmn[0]}, {vphi[0]}},
                                               {true, true}, {2});
        var m = vmn[0], p = vphi[0];
        var lp = c.ss(ivec({2}), m, p);
        lp.grad();
        expect_eq(std::string(c.tag) + " ss value", r.value, lp.val());
        expect_eq(std::string(c.tag) + " ss dmu", r.grad[0], m.adj());
        expect_eq(std::string(c.tag) + " ss dphi", r.grad[1], p.adj());
        stan::math::recover_memory();
      }
    }
  }

  // lkj_corr: eta is a differentiable shape parameter. The fixed
  // registry mask used to exclude it, and the kernel bound it as a plain
  // double, so d(lp)/d(eta) was silently zero -- found as a 0.5% CmdStan
  // gradient divergence by the signature-reference gate. Both arguments
  // active; every partial must match the var reference bitwise.
  // lkj_corr_cholesky is a stdlib density, which test_stdlib_matrix covers.
  {
    using stan::math::var;
    const double c = 0.3;
    const std::vector<double> R = {1, c, c, 1};  // a 2x2 correlation
    const std::vector<double> eta = {1.4};
    for (const bool propto : {false, true}) {
      const uint8_t variant = (uint8_t)((propto ? 0x80u : 0u) | 0x3u);
      auto r = stanli::testutil::run_one_op(stanli::OP_LKJ_CORR_LPDF, {R, eta},
                                            {true, true}, {2}, variant);
      stan::math::nested_rev_autodiff nested;
      Eigen::Matrix<var, -1, -1> Mv(2, 2);
      for (int i = 0; i < 4; ++i) Mv.data()[i] = R[(size_t)i];
      var etav = eta[0];
      var lp = propto ? stan::math::lkj_corr_lpdf<true>(Mv, etav)
                      : stan::math::lkj_corr_lpdf<false>(Mv, etav);
      stan::math::grad(lp.vi_);
      const std::string tag =
          std::string("lkj_corr") + (propto ? " propto" : "");
      expect_eq(tag + " value", r.value, lp.val());
      for (int i = 0; i < 4; ++i)
        expect_eq(tag + " dM" + std::to_string(i), r.grad[(size_t)i],
                  Mv.data()[i].adj());
      expect_eq(tag + " deta", r.grad[4], etav.adj());
    }
  }

  for (bool array_cuts : {false, true})
    for (bool scalar_location : {false, true})
      for (bool propto : {false, true})
        for (double weight : {1.0, -2.75, 0.0})
          for (int width : {0, 1, 3}) {
            check_ordered_density(array_cuts, scalar_location, propto, weight,
                                  width);
            if (width)
              for (double shift : {-30.0, 0.0, 30.0})
                check_ordered_density(array_cuts, scalar_location, propto,
                                      weight, width, true, shift);
          }
  check_multinomial_density();
  check_multinomial_logit_densities();
  check_dirichlet_recorder();
  // Pure-double GLM edge cases: scalar Poisson normalization, extreme NB2
  // (phi=1e300, eta=-100 and eta=1000), and scalar intercept NaN diagnostic.
  {
    using namespace stanli;
    using stan::math::var;
    // 1. Scalar y in poisson_log_glm_lpmf (!propto): lgamma(y + 1) subtracted
    //    once (matching Stan Math), not N times.
    {
      const int N = 4, P = 2;
      const std::vector<double> X = {0.1, 0.2, 0.3, 0.4, -0.5, 0.6, -0.7, 0.8};
      const std::vector<double> alpha = {0.25};
      const std::vector<double> beta = {0.5, -0.3};
      std::vector<int> idata = {3, 3, 3, 3};
      append_glm_layout(idata, N, P, kGlmScalarFirstOutcome);
      auto r = testutil::run_one_op(OP_POISSON_LOG_GLM_LPMF, {X, alpha, beta},
                                    {true, true, true}, idata, 0x07u);
      stan::math::nested_rev_autodiff nested;
      Eigen::Matrix<var, -1, -1> Xv(N, P);
      for (int i = 0; i < N * P; ++i) Xv.data()[i] = X[(size_t)i];
      var av = alpha[0];
      Eigen::Matrix<var, -1, 1> bv(P);
      for (int j = 0; j < P; ++j) bv(j) = beta[(size_t)j];
      var lp = stan::math::poisson_log_glm_lpmf<false>(3, Xv, av, bv);
      stan::math::grad(lp.vi_);
      expect_true("poisson_log_glm scalar y lp",
                  std::fabs(r.value - lp.val()) <= 1e-12);
      expect_true("poisson_log_glm scalar y dalpha",
                  std::fabs(r.grad[(size_t)(N * P)] - av.adj()) <= 1e-12);
    }
    // 2. neg_binomial_2_log_glm extreme phi=1e300, eta=-100 (no premature
    //    underflow of exp(eta - log(phi)) before multiplying by y + phi).
    {
      const std::vector<double> X = {0.0};
      const std::vector<double> alpha = {-100.0};
      const std::vector<double> beta = {0.0};
      const std::vector<double> phi = {1e300};
      std::vector<int> idata = {0};
      append_glm_layout(idata, 1, 1, 0);
      auto r = testutil::run_one_op(OP_NEG_BINOMIAL_2_LOG_GLM_LPMF,
                                    {X, alpha, beta, phi},
                                    {false, true, false, false}, idata, 0x02u);
      const double want = -std::exp(-100.0);
      expect_true("nb2_glm phi=1e300 eta=-100 dalpha",
                  std::fabs(r.grad[0] - want) <= std::fabs(want) * 1e-12);
    }
    // 3. neg_binomial_2_log_glm eta=1000: preserves Stan Math NaN pullback.
    {
      const std::vector<double> X = {0.0};
      const std::vector<double> alpha = {1000.0};
      const std::vector<double> beta = {0.0};
      const std::vector<double> phi = {2.0};
      std::vector<int> idata = {1};
      append_glm_layout(idata, 1, 1, 0);
      auto r = testutil::run_one_op(OP_NEG_BINOMIAL_2_LOG_GLM_LPMF,
                                    {X, alpha, beta, phi},
                                    {false, true, false, false}, idata, 0x02u);
      expect_true("nb2_glm eta=1000 dalpha is NaN", std::isnan(r.grad[0]));
    }
    // 4. Scalar NaN intercept diagnostic has no [1] index.
    for (uint16_t op : {OP_BERNOULLI_LOGIT_GLM_LPMF, OP_POISSON_LOG_GLM_LPMF,
                        OP_NEG_BINOMIAL_2_LOG_GLM_LPMF}) {
      const double qnan = std::numeric_limits<double>::quiet_NaN();
      std::vector<std::vector<double>> args = {{1.0}, {qnan}, {0.5}};
      std::vector<bool> active = {false, true, true};
      uint8_t variant = 0x06u;
      if (op == OP_NEG_BINOMIAL_2_LOG_GLM_LPMF) {
        args.push_back({2.0});
        active.push_back(false);
      }
      std::vector<int> idata = {1};
      append_glm_layout(idata, 1, 1, 0);
      std::string msg;
      try {
        (void)testutil::run_one_op(op, args, active, idata, variant);
      } catch (const std::domain_error& e) {
        msg = e.what();
      }
      expect_true("glm scalar NaN intercept message",
                  msg.find("Intercept is nan") != std::string::npos);
    }
    // 5. poisson_log_glm compensated sum precision across 1,024 rows with
    //    one dominant row (eta[0]=37, rest=0): retains all 1,023 unit rows.
    {
      constexpr int N = 1024;
      std::vector<double> X(N, 0.0);
      X[0] = 37.0;
      const std::vector<double> alpha = {0.0};
      const std::vector<double> beta = {1.0};
      std::vector<int> idata(N, 0);
      append_glm_layout(idata, N, 1, 0);
      auto r = testutil::run_one_op(OP_POISSON_LOG_GLM_LPMF, {X, alpha, beta},
                                    {false, true, false}, idata, 0x02u);
      const double want = -std::exp(37.0) - static_cast<double>(N - 1);
      expect_true("poisson_log_glm 1024-row compensated lp",
                  std::fabs(r.value - want) <= 2.0);
      expect_true("poisson_log_glm 1024-row compensated dalpha",
                  std::fabs(r.grad[0] - want) <= 2.0);
    }
  }
  check_probit_alias();
  check_wiener_fixed_observation();
  check_ordered_probit_edges();
  check_collapsed_legacy_cdfs();
  check_matrix_density_shape_errors();
  return finish("test_densities");
}
