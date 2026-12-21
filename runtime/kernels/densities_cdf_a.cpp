// Distribution functions (special-function and discrete CDF/LCDF/LCCDFs).
// Elementary continuous CDFs are Stan functions in runtime/stdlib, inlined
// as StanLIR.
//
// Each remaining CDF uses two all-active recorder instantiations rather than
// the 2^NArgs scalar-vs-vector template grid:
//   1. An all-scalar fast path when every argument is scalar (len == 1, and
//      IntGroup::scalar for grouped integer arguments), passing scalar rvar /
//      int directly to Stan Math with zero Eigen temporaries and exact scalar
//      error messages.
//   2. An all-vector path for vector and mixed scalar/vector calls,
//      broadcasting scalar inputs to length N, summing their N partials back
//      with pairwise_sum, and rewriting Stan Math "[1] is " diagnostics to
//      " is " when a scalar argument triggers a domain error.
#include "densities_impl.hpp"

#include <stanli/density_layout.hpp>
#include <stanli/gamma_inc_double.hpp>
#include <stanli/recorder.hpp>

// Included after <stanli/recorder.hpp> so rvar overloads (e.g. value_of_rec)
// are visible to two-phase lookup inside Stan Math headers.
#include <stan/math/prim/fun/Eigen.hpp>
// Some Stan Math headers below call these without including them.
#include <stan/math/prim/fun/as_value_column_array_or_scalar.hpp>
#include <stan/math/prim/fun/log1m_exp.hpp>
#include <stan/math/prim/fun/prod.hpp>

#include <stan/math/prim/err/check_bounded.hpp>
#include <stan/math/prim/err/check_consistent_sizes.hpp>
#include <stan/math/prim/err/check_nonnegative.hpp>
#include <stan/math/prim/err/check_positive_finite.hpp>
#include <stan/math/prim/fun/beta.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/digamma.hpp>
#include <stan/math/prim/fun/gamma_q.hpp>
#include <stan/math/prim/fun/grad_reg_inc_beta.hpp>
#include <stan/math/prim/fun/inc_beta.hpp>
#include <stan/math/prim/fun/inv.hpp>
#include <stan/math/prim/fun/lgamma.hpp>
#include <stan/math/prim/fun/log.hpp>
#include <stan/math/prim/fun/max_size.hpp>
#include <stan/math/prim/fun/pow.hpp>
#include <stan/math/prim/fun/size_zero.hpp>
#include <stan/math/prim/fun/value_of.hpp>
#include <stan/math/prim/functor/partials_propagator.hpp>
#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/prob/bernoulli_cdf.hpp>
#include <stan/math/prim/prob/bernoulli_lccdf.hpp>
#include <stan/math/prim/prob/bernoulli_lcdf.hpp>
#include <stan/math/prim/prob/beta_binomial_cdf.hpp>
#include <stan/math/prim/prob/beta_binomial_lccdf.hpp>
#include <stan/math/prim/prob/beta_binomial_lcdf.hpp>
#include <stan/math/prim/prob/beta_cdf.hpp>
#include <stan/math/prim/prob/beta_neg_binomial_cdf.hpp>
#include <stan/math/prim/prob/beta_neg_binomial_lccdf.hpp>
#include <stan/math/prim/prob/beta_neg_binomial_lcdf.hpp>
#include <stan/math/prim/prob/beta_proportion_lccdf.hpp>
#include <stan/math/prim/prob/beta_proportion_lcdf.hpp>
#include <stan/math/prim/prob/binomial_cdf.hpp>
#include <stan/math/prim/prob/binomial_lccdf.hpp>
#include <stan/math/prim/prob/binomial_lcdf.hpp>
#include <stan/math/prim/prob/chi_square_cdf.hpp>
#include <stan/math/prim/prob/chi_square_lccdf.hpp>
#include <stan/math/prim/prob/chi_square_lcdf.hpp>
#include <stan/math/prim/prob/gamma_cdf.hpp>
#include <stan/math/prim/prob/gamma_lccdf.hpp>
#include <stan/math/prim/prob/gamma_lcdf.hpp>
#include <stan/math/prim/prob/inv_chi_square_cdf.hpp>
#include <stan/math/prim/prob/inv_chi_square_lccdf.hpp>
#include <stan/math/prim/prob/inv_chi_square_lcdf.hpp>
#include <stan/math/prim/prob/inv_gamma_cdf.hpp>
#include <stan/math/prim/prob/inv_gamma_lccdf.hpp>
#include <stan/math/prim/prob/inv_gamma_lcdf.hpp>
#include <stan/math/prim/prob/neg_binomial_2_cdf.hpp>
#include <stan/math/prim/prob/neg_binomial_cdf.hpp>
#include <stan/math/prim/prob/neg_binomial_lccdf.hpp>
#include <stan/math/prim/prob/neg_binomial_lcdf.hpp>
#include <stan/math/prim/prob/poisson_cdf.hpp>
#include <stan/math/prim/prob/poisson_lccdf.hpp>
#include <stan/math/prim/prob/poisson_lcdf.hpp>
#include <stan/math/prim/prob/scaled_inv_chi_square_cdf.hpp>
#include <stan/math/prim/prob/scaled_inv_chi_square_lccdf.hpp>
#include <stan/math/prim/prob/scaled_inv_chi_square_lcdf.hpp>
#include <stan/math/prim/prob/skew_normal_cdf.hpp>
#include <stan/math/prim/prob/skew_normal_lccdf.hpp>
#include <stan/math/prim/prob/skew_normal_lcdf.hpp>
#include <stan/math/prim/prob/student_t_cdf.hpp>
#include <stan/math/prim/prob/student_t_lccdf.hpp>
#include <stan/math/prim/prob/student_t_lcdf.hpp>
#include <stan/math/prim/prob/yule_simon_cdf.hpp>
#include <stan/math/prim/prob/yule_simon_lccdf.hpp>
#include <stan/math/prim/prob/yule_simon_lcdf.hpp>

#include "inc_beta_grad.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace stanli {
namespace dens {

namespace {

// Stan Math parameter labels per legacy CDF, ordered by (int args..., real
// args...), used only on std::domain_error in mixed scalar/vector calls to
// strip "[1]" when the failing argument was scalar.
std::array<const char*, 4> cdf_arg_labels(Opcode code) {
  switch (code) {
    case OP_BERNOULLI_CDF:
    case OP_BERNOULLI_LCDF:
    case OP_BERNOULLI_LCCDF:
      return {"Random variable", "Probability parameter", nullptr, nullptr};
    case OP_BETA_BINOMIAL_CDF:
    case OP_BETA_BINOMIAL_LCDF:
    case OP_BETA_BINOMIAL_LCCDF:
      return {"Successes variable", "Population size parameter",
              "First prior sample size parameter",
              "Second prior sample size parameter"};
    case OP_BETA_CDF:
    case OP_BETA_LCDF:
    case OP_BETA_LCCDF:
      return {"Random variable", "First shape parameter",
              "Second shape parameter", nullptr};
    case OP_BETA_NEG_BINOMIAL_CDF:
    case OP_BETA_NEG_BINOMIAL_LCDF:
    case OP_BETA_NEG_BINOMIAL_LCCDF:
      return {"Failures variable", "Number of successes parameter",
              "Prior success parameter", "Prior failure parameter"};
    case OP_BETA_PROPORTION_LCDF:
    case OP_BETA_PROPORTION_LCCDF:
      return {"Random variable", "Location parameter", "Precision parameter",
              nullptr};
    case OP_BINOMIAL_CDF:
    case OP_BINOMIAL_LCDF:
    case OP_BINOMIAL_LCCDF:
      return {"Successes variable", "Population size parameter",
              "Probability parameter", nullptr};
    case OP_CHI_SQUARE_CDF:
    case OP_CHI_SQUARE_LCDF:
    case OP_CHI_SQUARE_LCCDF:
    case OP_INV_CHI_SQUARE_CDF:
    case OP_INV_CHI_SQUARE_LCDF:
    case OP_INV_CHI_SQUARE_LCCDF:
      return {"Random variable", "Degrees of freedom parameter", nullptr,
              nullptr};
    case OP_GAMMA_CDF:
    case OP_GAMMA_LCDF:
    case OP_GAMMA_LCCDF:
      return {"Random variable", "Shape parameter", "Inverse scale parameter",
              nullptr};
    case OP_INV_GAMMA_CDF:
    case OP_INV_GAMMA_LCDF:
    case OP_INV_GAMMA_LCCDF:
      return {"Random variable", "Shape parameter", "Scale parameter", nullptr};
    case OP_NEG_BINOMIAL_2_CDF:
      return {"Random variable", "Location parameter", "Precision parameter",
              nullptr};
    case OP_NEG_BINOMIAL_CDF:
    case OP_NEG_BINOMIAL_LCDF:
    case OP_NEG_BINOMIAL_LCCDF:
      return {"Failures variable", "Shape parameter", "Inverse scale parameter",
              nullptr};
    case OP_POISSON_CDF:
    case OP_POISSON_LCDF:
    case OP_POISSON_LCCDF:
      return {"Random variable", "Rate parameter", nullptr, nullptr};
    case OP_SCALED_INV_CHI_SQUARE_CDF:
    case OP_SCALED_INV_CHI_SQUARE_LCDF:
    case OP_SCALED_INV_CHI_SQUARE_LCCDF:
      return {"Random variable", "Degrees of freedom parameter",
              "Scale parameter", nullptr};
    case OP_SKEW_NORMAL_CDF:
    case OP_SKEW_NORMAL_LCDF:
    case OP_SKEW_NORMAL_LCCDF:
      return {"Random variable", "Location parameter", "Scale parameter",
              "Shape parameter"};
    case OP_STUDENT_T_CDF:
    case OP_STUDENT_T_LCDF:
    case OP_STUDENT_T_LCCDF:
      return {"Random variable", "Degrees of freedom parameter",
              "Location parameter", "Scale parameter"};
    case OP_YULE_SIMON_CDF:
    case OP_YULE_SIMON_LCDF:
    case OP_YULE_SIMON_LCCDF:
      return {"Outcome variable", "Shape parameter", nullptr, nullptr};
    default:
      return {nullptr, nullptr, nullptr, nullptr};
  }
}

// True for Stan Math CDFs that check size_zero(...) BEFORE parameter domain
// checks (so an empty vector paired with an invalid scalar returns 0/1 without
// throwing). All other legacy CDFs check scalar domains before size_zero.
constexpr bool cdf_checks_after_empty(Opcode code) {
  switch (code) {
    case OP_BETA_CDF:
    case OP_BETA_LCDF:
    case OP_BETA_LCCDF:
    case OP_BETA_BINOMIAL_CDF:
    case OP_BETA_BINOMIAL_LCDF:
    case OP_BETA_BINOMIAL_LCCDF:
    case OP_BETA_NEG_BINOMIAL_CDF:
    case OP_BETA_NEG_BINOMIAL_LCDF:
    case OP_BETA_NEG_BINOMIAL_LCCDF:
    case OP_BETA_PROPORTION_LCDF:
    case OP_BETA_PROPORTION_LCCDF:
    case OP_YULE_SIMON_CDF:
    case OP_YULE_SIMON_LCDF:
    case OP_YULE_SIMON_LCCDF:
      return true;
    default:
      return false;
  }
}

[[noreturn]] void rewrite_scalar_arg_error(Opcode code,
                                           const std::array<bool, 4>& is_scalar,
                                           const std::domain_error& e) {
  const auto labels = cdf_arg_labels(code);
  std::string msg = e.what();
  for (size_t k = 0; k < 4; ++k) {
    if (!is_scalar[k] || labels[k] == nullptr) continue;
    const size_t label_len = std::strlen(labels[k]);
    std::string needle;
    needle.reserve(label_len + 7);
    needle.append(labels[k], label_len);
    needle.append("[1] is ");
    const size_t pos = msg.find(needle);
    if (pos != std::string::npos) {
      msg.erase(pos + label_len, 3);  // strip "[1]"
      throw std::domain_error(msg);
    }
  }
  throw;
}

struct RealArgBuf {
  const double* in_ptr = nullptr;
  int64_t in_len = 0;
  double* grad_ptr = nullptr;
  bool broadcast = false;

  void prepare(ScratchMark& scratch, const Desc& d, int64_t target_len,
               bool collapse_to_zero) {
    if (collapse_to_zero && d.len == 1) {
      in_ptr = d.data;
      in_len = 0;
      grad_ptr = nullptr;
      broadcast = false;
      return;
    }
    if (d.len == 1 && target_len > 1) {
      broadcast = true;
      in_len = target_len;
      const auto n = static_cast<size_t>(target_len);
      double* in_buf = scratch.alloc<double>(n);
      std::fill_n(in_buf, target_len, d.data[0]);
      in_ptr = in_buf;
      grad_ptr = scratch.alloc_zero<double>(n);
      return;
    }
    in_ptr = d.data;
    in_len = d.len;
    grad_ptr = nullptr;
    broadcast = false;
  }

  Eigen::Map<const Eigen::Matrix<rvar, -1, 1>> view() const {
    return Eigen::Map<const Eigen::Matrix<rvar, -1, 1>>(
        reinterpret_cast<const rvar*>(in_ptr), in_len);
  }
};

struct IntArgBuf {
  const int* ptr = nullptr;
  int64_t len = 0;

  void prepare(ScratchMark& scratch, const int* data, int64_t n,
               bool can_broadcast, int64_t target_len, bool collapse_to_zero) {
    if (collapse_to_zero && can_broadcast && n == 1) {
      ptr = data;
      len = 0;
      return;
    }
    if (can_broadcast && n == 1 && target_len > 1) {
      len = target_len;
      int* buf = scratch.alloc<int>(static_cast<size_t>(target_len));
      std::fill_n(buf, target_len, data[0]);
      ptr = buf;
      return;
    }
    ptr = data;
    len = n;
  }

  Eigen::Map<const Eigen::VectorXi> view() const {
    return Eigen::Map<const Eigen::VectorXi>(ptr,
                                             static_cast<Eigen::Index>(len));
  }
};

struct BroadcastPlan {
  int64_t target_len = 1;
  bool collapse_to_zero = false;
};

template <int NArgs>
bool all_real_scalar(const KernelCtx& ctx) {
  for (int k = 0; k < NArgs; ++k)
    if (ctx.in[k].len != 1) return false;
  return true;
}

template <int NArgs>
BroadcastPlan plan_broadcast(const KernelCtx& ctx, int64_t int_len0 = -1,
                             bool int0_scalar = true, int64_t int_len1 = -1,
                             bool int1_scalar = true) {
  bool has_zero = false;
  bool has_non_scalar_one = false;
  int64_t first_vec_len = -1;
  auto observe = [&](int64_t n, bool scalar_ok) {
    if (n < 0) return;
    if (n == 0)
      has_zero = true;
    else if (n > 1) {
      if (first_vec_len < 0) first_vec_len = n;
    } else if (n == 1 && !scalar_ok)
      has_non_scalar_one = true;
  };
  observe(int_len0, int0_scalar);
  observe(int_len1, int1_scalar);
  for (int k = 0; k < NArgs; ++k) observe(ctx.in[k].len, true);
  // If any arg is empty and no other arg is a non-scalar container, collapse
  // scalar (len-1) args to len-0 so check_consistent_sizes sees matching empty
  // vectors. Otherwise leave lengths intact so check_consistent_sizes throws.
  if (has_zero) return {1, first_vec_len < 0 && !has_non_scalar_one};
  // Broadcast scalar args to the FIRST non-scalar container length so that if
  // two non-scalar containers disagree, Stan Math's check_consistent_sizes
  // still reports the exact second conflicting container and first size.
  return {first_vec_len > 1 ? first_vec_len : 1, false};
}

template <int NArgs, typename F, size_t... Is>
void call_scalar_impl(const KernelCtx& ctx, F&& f, std::index_sequence<Is...>) {
  record_probability_call([&] { return f(rvar(ctx.in[Is].data[0])...); });
}

template <int NArgs, typename F>
void cdf_fwd_scalar(KernelCtx& ctx, F&& f) {
  if (density_mode(ctx).elementwise)
    throw std::runtime_error("cdf: elementwise variant not implemented");
  sink s;
  for (int k = 0; k < NArgs; ++k) {
    s.buf[k] = ctx.scratch + k;
    s.len[k] = 1;
  }
  s.connected = ctx.scratch + NArgs;
  {
    sink_scope active(s);
    call_scalar_impl<NArgs>(ctx, std::forward<F>(f),
                            std::make_index_sequence<NArgs>{});
  }
  ctx.out.data[0] = s.value;
}

// Validate scalar (len == 1) arguments before collapsing them to length 0 on
// empty-vector calls for CDFs whose Stan Math domain checks run before
// size_zero(). Uses safe in-domain placeholder values for empty arguments so
// only actual scalar arguments can fail, throwing exact scalar messages.
// Note: this evaluates the scalar CDF at the placeholder (0.5), so extreme
// valid parameters that fail series convergence at 0.5 could throw on an
// empty call whereas CmdStan returns 0 after its checks pass.
template <int NArgs, typename F, size_t... Is>
void precheck_empty_scalars_impl(const KernelCtx& ctx, F&& f,
                                 std::index_sequence<Is...>) {
  double dummy[NArgs + 1] = {};
  sink s;
  for (int k = 0; k < NArgs; ++k) {
    s.buf[k] = dummy + k;
    s.len[k] = 1;
  }
  s.connected = dummy + NArgs;
  sink_scope active(s);
  record_probability_call([&] {
    return f(rvar(ctx.in[Is].len == 1 ? ctx.in[Is].data[0] : 0.5)...);
  });
}

template <int NArgs, typename F>
void precheck_empty_scalars(const KernelCtx& ctx, F&& f) {
  precheck_empty_scalars_impl<NArgs>(ctx, std::forward<F>(f),
                                     std::make_index_sequence<NArgs>{});
}

template <int NArgs, typename F, size_t... Is>
void call_vec_impl(const std::array<RealArgBuf, NArgs>& bufs, F&& f,
                   std::index_sequence<Is...>) {
  record_probability_call([&] { return f(bufs[Is].view()...); });
}

template <int NArgs, typename F>
void cdf_fwd_vec_planned(Opcode code, KernelCtx& ctx, const BroadcastPlan& plan,
                         const std::array<bool, 4>& is_scalar, F&& f) {
  if (density_mode(ctx).elementwise)
    throw std::runtime_error("cdf: elementwise variant not implemented");

  ScratchMark scratch(ctx_scratch(ctx));
  std::array<RealArgBuf, NArgs> bufs;
  sink s;
  int64_t off = 0;
  for (int k = 0; k < NArgs; ++k) {
    bufs[k].prepare(scratch, ctx.in[k], plan.target_len, plan.collapse_to_zero);
    if (bufs[k].broadcast) {
      s.buf[k] = bufs[k].grad_ptr;
      s.len[k] = bufs[k].in_len;
    } else {
      s.buf[k] = ctx.scratch + off;
      s.len[k] = bufs[k].in_len;
    }
    off += ctx.in[k].len;
  }
  s.connected = ctx.scratch + off;

  try {
    sink_scope active(s);
    call_vec_impl<NArgs>(bufs, std::forward<F>(f),
                         std::make_index_sequence<NArgs>{});
  } catch (const std::domain_error& e) {
    rewrite_scalar_arg_error(code, is_scalar, e);
  }

  off = 0;
  for (int k = 0; k < NArgs; ++k) {
    if (bufs[k].broadcast) {
      ctx.scratch[off] = pairwise_sum(bufs[k].grad_ptr, bufs[k].in_len);
    }
    off += ctx.in[k].len;
  }
  ctx.out.data[0] = s.value;
}

template <int NArgs, typename F>
void cdf_fwd_dispatch(Opcode code, KernelCtx& ctx, F&& f) {
  if (all_real_scalar<NArgs>(ctx)) {
    cdf_fwd_scalar<NArgs>(ctx, std::forward<F>(f));
    return;
  }
  const BroadcastPlan plan = plan_broadcast<NArgs>(ctx);
  if (plan.collapse_to_zero && !cdf_checks_after_empty(code)) {
    bool any_scalar = false;
    for (int k = 0; k < NArgs; ++k)
      if (ctx.in[k].len == 1) any_scalar = true;
    if (any_scalar) precheck_empty_scalars<NArgs>(ctx, f);
  }
  std::array<bool, 4> is_scalar = {false, false, false, false};
  for (int k = 0; k < NArgs; ++k) is_scalar[k] = (ctx.in[k].len == 1);
  cdf_fwd_vec_planned<NArgs>(code, ctx, plan, is_scalar, std::forward<F>(f));
}

void poisson_lcdf_fused_fwd(KernelCtx& ctx) {
  static constexpr const char* fn = "poisson_lcdf";
  const DensityMode mode = density_mode(ctx);
  if (mode.elementwise)
    throw std::runtime_error("cdf: elementwise variant not implemented");
  const int64_t nn = ctx.n_idata, nl = ctx.in[0].len;
  const int* nv = ctx.idata;
  const double* lam = ctx.in[0].data;
  if (nn != 1 && nl != 1 && nn != nl) {
    stan::math::check_consistent_sizes(
        fn, "Random variable", Eigen::Map<const Eigen::VectorXi>(nv, nn),
        "Rate parameter", Eigen::Map<const Eigen::VectorXd>(lam, nl));
  }
  for (int64_t i = 0; i < nl; ++i)
    stan::math::check_nonnegative(fn, "Rate parameter", lam[i]);
  double* dlam = ctx.scratch;
  double* connected = dlam + nl;
  if (nn == 0 || nl == 0) {
    ctx.out.data[0] = 0.0;
    *connected = 0.0;
    return;
  }
  for (int64_t i = 0; i < nn; ++i) {
    if (nv[i] < 0) {
      if (!values_only(ctx) && mode.is_active(0)) std::fill_n(dlam, nl, 0.0);
      ctx.out.data[0] = stan::math::NEGATIVE_INFTY;
      *connected = 1.0;
      return;
    }
  }
  const int64_t N = std::max(nn, nl);
  const bool l_act = !values_only(ctx) && mode.is_active(0);
  const int64_t sn = nn == 1 ? 0 : 1;
  const int64_t sl = nl == 1 ? 0 : 1;
  double P = 0.0;
  double dlam_sum = 0.0;
  for (int64_t i = 0; i < N; ++i) {
    const int n_int = nv[i * sn];
    const double l_val = lam[i * sl];
    double log_p = 0.0;
    double g = 0.0;
    if (!gamma_inc::try_poisson_lcdf_term(n_int, l_val, l_act, log_p, g)) {
      const double n_val = static_cast<double>(n_int);
      log_p = std::log(stan::math::gamma_q(n_val + 1.0, l_val));
      if (l_act) {
        // Match Stan Math's exact formula (using stan::math::lgamma for MinGW
        // parity), preserving bitwise parity with stan::math::poisson_lcdf.
        g = -std::exp(n_val * std::log(l_val) - l_val -
                      stan::math::lgamma(n_val + 1.0) - log_p);
      }
    }
    P += log_p;
    if (l_act) {
      if (nl > 1)
        dlam[i] = g;
      else
        dlam_sum += g;
    }
  }
  if (l_act && nl == 1) dlam[0] = dlam_sum;
  ctx.out.data[0] = P;
  *connected = 1.0;
}

void poisson_lccdf_fused_fwd(KernelCtx& ctx) {
  static constexpr const char* fn = "poisson_lccdf";
  const DensityMode mode = density_mode(ctx);
  if (mode.elementwise)
    throw std::runtime_error("cdf: elementwise variant not implemented");
  const int64_t nn = ctx.n_idata, nl = ctx.in[0].len;
  const int* nv = ctx.idata;
  const double* lam = ctx.in[0].data;
  if (nn != 1 && nl != 1 && nn != nl) {
    stan::math::check_consistent_sizes(
        fn, "Random variable", Eigen::Map<const Eigen::VectorXi>(nv, nn),
        "Rate parameter", Eigen::Map<const Eigen::VectorXd>(lam, nl));
  }
  for (int64_t i = 0; i < nl; ++i)
    stan::math::check_nonnegative(fn, "Rate parameter", lam[i]);
  double* dlam = ctx.scratch;
  double* connected = dlam + nl;
  if (nn == 0 || nl == 0) {
    ctx.out.data[0] = 0.0;
    *connected = 0.0;
    return;
  }
  for (int64_t i = 0; i < nn; ++i) {
    if (nv[i] < 0) {
      if (!values_only(ctx) && mode.is_active(0)) std::fill_n(dlam, nl, 0.0);
      ctx.out.data[0] = 0.0;
      *connected = 1.0;
      return;
    }
  }
  const int64_t N = std::max(nn, nl);
  const bool l_act = !values_only(ctx) && mode.is_active(0);
  const int64_t sn = nn == 1 ? 0 : 1;
  const int64_t sl = nl == 1 ? 0 : 1;
  double P = 0.0;
  double dlam_sum = 0.0;
  for (int64_t i = 0; i < N; ++i) {
    const int n_int = nv[i * sn];
    const double l_val = lam[i * sl];
    double log_p = 0.0;
    double g = 0.0;
    if (!gamma_inc::try_poisson_lccdf_term(n_int, l_val, l_act, log_p, g)) {
      const double n_val = static_cast<double>(n_int);
      log_p = std::log(stan::math::gamma_p(n_val + 1.0, l_val));
      if (l_act) {
        g = std::exp(n_val * std::log(l_val) - l_val -
                     stan::math::lgamma(n_val + 1.0) - log_p);
      }
    }
    P += log_p;
    if (l_act) {
      if (nl > 1)
        dlam[i] = g;
      else
        dlam_sum += g;
    }
  }
  if (l_act && nl == 1) dlam[0] = dlam_sum;
  ctx.out.data[0] = P;
  *connected = 1.0;
}

}  // namespace

// The CDF kernels below call cdf_impl::fn. A function defined here replaces
// Stan Math's of the same name; the others are Stan Math's.
namespace cdf_impl {
using namespace stan::math;  // NOLINT(build/namespaces)

// beta_lcdf and beta_lccdf as in Stan Math (the same checks, messages and
// values), with the partials from log_inc_beta_grad instead of
// grad_reg_inc_beta. Where that returns false (y = 0, y = 1, or no finite
// result), and where the value is -inf (I or 1 - I is 0, as 1 - I is at
// y = 1 - 2^-53, a = 2, b = 3), the partials are Stan Math's, so that a
// non-finite value keeps Stan Math's non-finite partials with it.
template <bool Complement, typename T_y, typename T_alpha, typename T_beta>
stan::return_type_t<T_y, T_alpha, T_beta> beta_log_cdf(
    const char* function, const T_y& y, const T_alpha& alpha,
    const T_beta& beta_param) {
  using T_partials_return = stan::partials_return_t<T_y, T_alpha, T_beta>;
  stan::math::check_consistent_sizes(function, "Random variable", y,
                                     "First shape parameter", alpha,
                                     "Second shape parameter", beta_param);
  if (stan::math::size_zero(y, alpha, beta_param)) return 0;
  const stan::ref_type_t<T_y> y_ref = y;
  const stan::ref_type_t<T_alpha> alpha_ref = alpha;
  const stan::ref_type_t<T_beta> beta_ref = beta_param;
  stan::math::check_positive_finite(function, "First shape parameter",
                                    alpha_ref);
  stan::math::check_positive_finite(function, "Second shape parameter",
                                    beta_ref);
  stan::math::check_bounded(function, "Random variable",
                            stan::math::value_of(y_ref), 0, 1);

  auto ops_partials =
      stan::math::make_partials_propagator(y_ref, alpha_ref, beta_ref);
  const stan::scalar_seq_view<stan::ref_type_t<T_y>> y_vec(y_ref);
  const stan::scalar_seq_view<stan::ref_type_t<T_alpha>> alpha_vec(alpha_ref);
  const stan::scalar_seq_view<stan::ref_type_t<T_beta>> beta_vec(beta_ref);
  const size_t N = stan::math::max_size(y, alpha, beta_param);
  T_partials_return log_p(0.0);
  for (size_t n = 0; n < N; ++n) {
    const T_partials_return y_dbl = y_vec.val(n);
    const T_partials_return alpha_dbl = alpha_vec.val(n);
    const T_partials_return beta_dbl = beta_vec.val(n);
    const T_partials_return I =
        stan::math::inc_beta(alpha_dbl, beta_dbl, y_dbl);
    const T_partials_return P = Complement ? 1.0 - I : I;
    log_p += stan::math::log(P);
    if constexpr (stan::is_any_autodiff_v<T_y, T_alpha, T_beta>) {
      constexpr double sign = Complement ? -1.0 : 1.0;
      // Stan Math's partial in y: the density over P.
      const auto density_over_P = [&] {
        return sign * stan::math::pow(1 - y_dbl, beta_dbl - 1) *
               stan::math::pow(y_dbl, alpha_dbl - 1) * stan::math::inv(P) /
               stan::math::beta(alpha_dbl, beta_dbl);
      };
      T_partials_return d_y = 0, d_alpha = 0, d_beta = 0;
      if (P > 0.0 && log_inc_beta_grad(alpha_dbl, beta_dbl, y_dbl, Complement,
                                       I, d_y, d_alpha, d_beta)) {
        // d_y may overflow where the others are finite (at y = 1e-310,
        // a = b = 1); Stan Math's form gives inf there, or the finite value
        // where only log_inc_beta_grad's form overflows.
        if (!std::isfinite(d_y)) d_y = density_over_P();
      } else {
        // Stan Math's partials.
        const T_partials_return betafunc =
            stan::math::beta(alpha_dbl, beta_dbl);
        const T_partials_return inv_Pn = stan::math::inv(P);
        d_y = density_over_P();
        T_partials_return g1 = 0, g2 = 0;
        if constexpr (stan::is_any_autodiff_v<T_alpha, T_beta>) {
          stan::math::grad_reg_inc_beta(
              g1, g2, alpha_dbl, beta_dbl, y_dbl,
              stan::math::digamma(alpha_dbl), stan::math::digamma(beta_dbl),
              stan::math::digamma(alpha_dbl + beta_dbl), betafunc);
        }
        d_alpha = sign * g1 * inv_Pn;
        d_beta = sign * g2 * inv_Pn;
      }
      if constexpr (stan::is_autodiff_v<T_y>)
        stan::math::partials<0>(ops_partials)[n] += d_y;
      if constexpr (stan::is_autodiff_v<T_alpha>)
        stan::math::partials<1>(ops_partials)[n] += d_alpha;
      if constexpr (stan::is_autodiff_v<T_beta>)
        stan::math::partials<2>(ops_partials)[n] += d_beta;
    }
  }
  return ops_partials.build(log_p);
}

template <typename... T>
auto beta_lcdf(const T&... a) {
  return beta_log_cdf<false>("beta_lcdf", a...);
}

template <typename... T>
auto beta_lccdf(const T&... a) {
  return beta_log_cdf<true>("beta_lccdf", a...);
}

// beta_cdf using dens::log_inc_beta_grad for accurate, fast partials instead
// of Stan Math's inc_beta_dda/ddb series (threshold = 1e-10).
template <typename T_y, typename T_alpha, typename T_beta>
stan::return_type_t<T_y, T_alpha, T_beta> beta_cdf(const T_y& y,
                                                   const T_alpha& alpha,
                                                   const T_beta& beta_param) {
  using T_partials_return = stan::partials_return_t<T_y, T_alpha, T_beta>;
  static constexpr const char* function = "beta_cdf";
  stan::math::check_consistent_sizes(function, "Random variable", y,
                                     "First shape parameter", alpha,
                                     "Second shape parameter", beta_param);
  if (stan::math::size_zero(y, alpha, beta_param)) return 1.0;
  const stan::ref_type_t<T_y> y_ref = y;
  const stan::ref_type_t<T_alpha> alpha_ref = alpha;
  const stan::ref_type_t<T_beta> beta_ref = beta_param;
  stan::math::check_positive_finite(function, "First shape parameter",
                                    alpha_ref);
  stan::math::check_positive_finite(function, "Second shape parameter",
                                    beta_ref);
  stan::math::check_bounded(function, "Random variable",
                            stan::math::value_of(y_ref), 0, 1);

  auto ops_partials =
      stan::math::make_partials_propagator(y_ref, alpha_ref, beta_ref);
  const stan::scalar_seq_view<stan::ref_type_t<T_y>> y_vec(y_ref);
  const stan::scalar_seq_view<stan::ref_type_t<T_alpha>> alpha_vec(alpha_ref);
  const stan::scalar_seq_view<stan::ref_type_t<T_beta>> beta_vec(beta_ref);
  const size_t N = stan::math::max_size(y, alpha, beta_param);
  for (size_t i = 0; i < stan::math::size(y); ++i) {
    if (y_vec.val(i) <= 0.0) return ops_partials.build(0.0);
  }
  T_partials_return P(1.0);
  for (size_t n = 0; n < N; ++n) {
    const T_partials_return y_dbl = y_vec.val(n);
    if (y_dbl >= 1.0) continue;
    const T_partials_return alpha_dbl = alpha_vec.val(n);
    const T_partials_return beta_dbl = beta_vec.val(n);
    const T_partials_return Pn =
        stan::math::inc_beta(alpha_dbl, beta_dbl, y_dbl);
    P *= Pn;
    if constexpr (stan::is_any_autodiff_v<T_y, T_alpha, T_beta>) {
      T_partials_return d_y = 0, d_alpha = 0, d_beta = 0;
      if (Pn > 0.0 && log_inc_beta_grad(alpha_dbl, beta_dbl, y_dbl, false, Pn,
                                        d_y, d_alpha, d_beta)) {
        if (!std::isfinite(d_y)) {
          d_y = stan::math::pow(1 - y_dbl, beta_dbl - 1) *
                stan::math::pow(y_dbl, alpha_dbl - 1) * stan::math::inv(Pn) /
                stan::math::beta(alpha_dbl, beta_dbl);
        }
      } else {
        const T_partials_return betafunc =
            stan::math::beta(alpha_dbl, beta_dbl);
        const T_partials_return inv_Pn = stan::math::inv(Pn);
        d_y = stan::math::pow(1 - y_dbl, beta_dbl - 1) *
              stan::math::pow(y_dbl, alpha_dbl - 1) * inv_Pn / betafunc;
        T_partials_return g1 = 0, g2 = 0;
        if constexpr (stan::is_any_autodiff_v<T_alpha, T_beta>) {
          stan::math::grad_reg_inc_beta(
              g1, g2, alpha_dbl, beta_dbl, y_dbl,
              stan::math::digamma(alpha_dbl), stan::math::digamma(beta_dbl),
              stan::math::digamma(alpha_dbl + beta_dbl), betafunc);
        }
        d_alpha = g1 * inv_Pn;
        d_beta = g2 * inv_Pn;
      }
      if constexpr (stan::is_autodiff_v<T_y>)
        stan::math::partials<0>(ops_partials)[n] += d_y;
      if constexpr (stan::is_autodiff_v<T_alpha>)
        stan::math::partials<1>(ops_partials)[n] += d_alpha;
      if constexpr (stan::is_autodiff_v<T_beta>)
        stan::math::partials<2>(ops_partials)[n] += d_beta;
    }
  }
  if constexpr (stan::is_autodiff_v<T_y>) {
    for (size_t i = 0; i < stan::math::size(y); ++i)
      stan::math::partials<0>(ops_partials)[i] *= P;
  }
  if constexpr (stan::is_autodiff_v<T_alpha>) {
    for (size_t i = 0; i < stan::math::size(alpha); ++i)
      stan::math::partials<1>(ops_partials)[i] *= P;
  }
  if constexpr (stan::is_autodiff_v<T_beta>) {
    for (size_t i = 0; i < stan::math::size(beta_param); ++i)
      stan::math::partials<2>(ops_partials)[i] *= P;
  }
  return ops_partials.build(P);
}

// neg_binomial_{lcdf,lccdf,cdf} using dens::log_inc_beta_grad instead of Stan
// Math's grad_reg_inc_beta / inc_beta_dda.
template <bool Complement, typename T_n, typename T_shape, typename T_inv_scale>
stan::return_type_t<T_shape, T_inv_scale> neg_binomial_log_cdf(
    const char* function, const T_n& n, const T_shape& alpha,
    const T_inv_scale& beta_param) {
  using T_partials_return = stan::partials_return_t<T_n, T_shape, T_inv_scale>;
  stan::math::check_consistent_sizes(function, "Failures variable", n,
                                     "Shape parameter", alpha,
                                     "Inverse scale parameter", beta_param);
  const stan::ref_type_t<T_n> n_ref = n;
  const stan::ref_type_t<T_shape> alpha_ref = alpha;
  const stan::ref_type_t<T_inv_scale> beta_ref = beta_param;
  stan::math::check_positive_finite(function, "Shape parameter", alpha_ref);
  stan::math::check_positive_finite(function, "Inverse scale parameter",
                                    beta_ref);
  if (stan::math::size_zero(n, alpha, beta_param)) return 0;

  auto ops_partials = stan::math::make_partials_propagator(alpha_ref, beta_ref);
  const stan::scalar_seq_view<stan::ref_type_t<T_n>> n_vec(n_ref);
  const stan::scalar_seq_view<stan::ref_type_t<T_shape>> alpha_vec(alpha_ref);
  const stan::scalar_seq_view<stan::ref_type_t<T_inv_scale>> beta_vec(beta_ref);
  const size_t size_n = stan::math::size(n);
  const size_t N = stan::math::max_size(n, alpha, beta_param);
  for (size_t i = 0; i < size_n; ++i) {
    if (n_vec.val(i) < 0)
      return ops_partials.build(Complement ? 0.0
                                           : stan::math::negative_infinity());
  }
  T_partials_return log_p(0.0);
  for (size_t i = 0; i < N; ++i) {
    if (n_vec.val(i) == std::numeric_limits<int>::max()) {
      return ops_partials.build(Complement ? stan::math::negative_infinity()
                                           : 0.0);
    }
    const T_partials_return n_dbl = n_vec.val(i);
    const T_partials_return alpha_dbl = alpha_vec.val(i);
    const T_partials_return beta_dbl = beta_vec.val(i);
    const T_partials_return inv_beta_p1 = stan::math::inv(beta_dbl + 1.0);
    const T_partials_return p_dbl = beta_dbl * inv_beta_p1;
    const T_partials_return d_dbl = stan::math::square(inv_beta_p1);
    const T_partials_return I =
        stan::math::inc_beta(alpha_dbl, n_dbl + 1.0, p_dbl);
    const T_partials_return P = Complement ? 1.0 - I : I;
    log_p += stan::math::log(P);
    if constexpr (stan::is_any_autodiff_v<T_shape, T_inv_scale>) {
      constexpr double sign = Complement ? -1.0 : 1.0;
      T_partials_return d_p = 0, d_a = 0, d_b = 0;
      if (P > 0.0 && log_inc_beta_grad(alpha_dbl, n_dbl + 1.0, p_dbl,
                                       Complement, I, d_p, d_a, d_b)) {
        if (!std::isfinite(d_p)) {
          const T_partials_return beta_func =
              stan::math::beta(n_dbl + 1.0, alpha_dbl);
          d_p = sign * stan::math::pow(1.0 - p_dbl, n_dbl) *
                stan::math::pow(p_dbl, alpha_dbl - 1.0) / (beta_func * P);
        }
      } else {
        const T_partials_return beta_func =
            stan::math::beta(n_dbl + 1.0, alpha_dbl);
        d_p = sign * stan::math::pow(1.0 - p_dbl, n_dbl) *
              stan::math::pow(p_dbl, alpha_dbl - 1.0) / (beta_func * P);
        T_partials_return g1 = 0, g2 = 0;
        if constexpr (stan::is_autodiff_v<T_shape>) {
          stan::math::grad_reg_inc_beta(
              g1, g2, alpha_dbl, n_dbl + 1.0, p_dbl,
              stan::math::digamma(alpha_dbl), stan::math::digamma(n_dbl + 1.0),
              stan::math::digamma(n_dbl + alpha_dbl + 1.0), beta_func);
        }
        d_a = sign * g1 / P;
      }
      if constexpr (stan::is_autodiff_v<T_shape>)
        stan::math::partials<0>(ops_partials)[i] += d_a;
      if constexpr (stan::is_autodiff_v<T_inv_scale>)
        stan::math::partials<1>(ops_partials)[i] += d_dbl * d_p;
    }
  }
  return ops_partials.build(log_p);
}

template <typename... T>
auto neg_binomial_lcdf(const T&... a) {
  return neg_binomial_log_cdf<false>("neg_binomial_lcdf", a...);
}

template <typename... T>
auto neg_binomial_lccdf(const T&... a) {
  return neg_binomial_log_cdf<true>("neg_binomial_lccdf", a...);
}

template <typename T_n, typename T_shape, typename T_inv_scale>
stan::return_type_t<T_shape, T_inv_scale> neg_binomial_cdf(
    const T_n& n, const T_shape& alpha, const T_inv_scale& beta_param) {
  using T_partials_return = stan::partials_return_t<T_n, T_shape, T_inv_scale>;
  static constexpr const char* function = "neg_binomial_cdf";
  stan::math::check_consistent_sizes(function, "Failures variable", n,
                                     "Shape parameter", alpha,
                                     "Inverse scale parameter", beta_param);
  const stan::ref_type_t<T_n> n_ref = n;
  const stan::ref_type_t<T_shape> alpha_ref = alpha;
  const stan::ref_type_t<T_inv_scale> beta_ref = beta_param;
  stan::math::check_positive_finite(function, "Shape parameter", alpha_ref);
  stan::math::check_positive_finite(function, "Inverse scale parameter",
                                    beta_ref);
  if (stan::math::size_zero(n, alpha, beta_param)) return 1.0;

  auto ops_partials = stan::math::make_partials_propagator(alpha_ref, beta_ref);
  const stan::scalar_seq_view<stan::ref_type_t<T_n>> n_vec(n_ref);
  const stan::scalar_seq_view<stan::ref_type_t<T_shape>> alpha_vec(alpha_ref);
  const stan::scalar_seq_view<stan::ref_type_t<T_inv_scale>> beta_vec(beta_ref);
  const size_t N = stan::math::max_size(n, alpha, beta_param);
  for (size_t i = 0; i < stan::math::size(n); ++i) {
    if (n_vec.val(i) < 0) return ops_partials.build(0.0);
  }
  T_partials_return P(1.0);
  for (size_t i = 0; i < N; ++i) {
    if (n_vec.val(i) == std::numeric_limits<int>::max())
      return ops_partials.build(1.0);
    const T_partials_return n_dbl = n_vec.val(i);
    const T_partials_return alpha_dbl = alpha_vec.val(i);
    const T_partials_return beta_dbl = beta_vec.val(i);
    const T_partials_return inv_beta_p1 = stan::math::inv(beta_dbl + 1.0);
    const T_partials_return p_dbl = beta_dbl * inv_beta_p1;
    const T_partials_return d_dbl = stan::math::square(inv_beta_p1);
    const T_partials_return Pi =
        stan::math::inc_beta(alpha_dbl, n_dbl + 1.0, p_dbl);
    P *= Pi;
    if constexpr (stan::is_any_autodiff_v<T_shape, T_inv_scale>) {
      T_partials_return d_p = 0, d_a = 0, d_b = 0;
      if (Pi > 0.0 && log_inc_beta_grad(alpha_dbl, n_dbl + 1.0, p_dbl, false,
                                        Pi, d_p, d_a, d_b)) {
        if (!std::isfinite(d_p)) {
          const T_partials_return beta_func =
              stan::math::beta(n_dbl + 1.0, alpha_dbl);
          d_p = stan::math::pow(1.0 - p_dbl, n_dbl) *
                stan::math::pow(p_dbl, alpha_dbl - 1.0) / (beta_func * Pi);
        }
      } else {
        const T_partials_return beta_func =
            stan::math::beta(n_dbl + 1.0, alpha_dbl);
        d_p = stan::math::pow(1.0 - p_dbl, n_dbl) *
              stan::math::pow(p_dbl, alpha_dbl - 1.0) / (beta_func * Pi);
        T_partials_return g1 = 0, g2 = 0;
        if constexpr (stan::is_autodiff_v<T_shape>) {
          stan::math::grad_reg_inc_beta(
              g1, g2, alpha_dbl, n_dbl + 1.0, p_dbl,
              stan::math::digamma(alpha_dbl), stan::math::digamma(n_dbl + 1.0),
              stan::math::digamma(n_dbl + alpha_dbl + 1.0), beta_func);
        }
        d_a = g1 / Pi;
      }
      if constexpr (stan::is_autodiff_v<T_shape>)
        stan::math::partials<0>(ops_partials)[i] += d_a;
      if constexpr (stan::is_autodiff_v<T_inv_scale>)
        stan::math::partials<1>(ops_partials)[i] += d_dbl * d_p;
    }
  }
  if constexpr (stan::is_autodiff_v<T_shape>) {
    for (size_t i = 0; i < stan::math::size(alpha); ++i)
      stan::math::partials<0>(ops_partials)[i] *= P;
  }
  if constexpr (stan::is_autodiff_v<T_inv_scale>) {
    for (size_t i = 0; i < stan::math::size(beta_param); ++i)
      stan::math::partials<1>(ops_partials)[i] *= P;
  }
  return ops_partials.build(P);
}

// neg_binomial_2_cdf using dens::log_inc_beta_grad instead of Stan Math's
// inc_beta_dda.
template <typename T_n, typename T_location, typename T_precision>
stan::return_type_t<T_location, T_precision> neg_binomial_2_cdf(
    const T_n& n, const T_location& mu, const T_precision& phi) {
  using T_partials_return =
      stan::partials_return_t<T_n, T_location, T_precision>;
  static constexpr const char* function = "neg_binomial_2_cdf";
  stan::math::check_consistent_sizes(function, "Random variable", n,
                                     "Location parameter", mu,
                                     "Precision Parameter", phi);
  const stan::ref_type_t<T_n> n_ref = n;
  const stan::ref_type_t<T_location> mu_ref = mu;
  const stan::ref_type_t<T_precision> phi_ref = phi;
  stan::math::check_positive_finite(function, "Location parameter", mu_ref);
  stan::math::check_positive_finite(function, "Precision parameter", phi_ref);
  stan::math::check_not_nan(function, "Random variable", n_ref);
  if (stan::math::size_zero(n, mu, phi)) return 1.0;

  auto ops_partials = stan::math::make_partials_propagator(mu_ref, phi_ref);
  const stan::scalar_seq_view<stan::ref_type_t<T_n>> n_vec(n_ref);
  const stan::scalar_seq_view<stan::ref_type_t<T_location>> mu_vec(mu_ref);
  const stan::scalar_seq_view<stan::ref_type_t<T_precision>> phi_vec(phi_ref);
  const size_t N = stan::math::max_size(n, mu, phi);
  for (size_t i = 0; i < stan::math::size(n); ++i) {
    if (n_vec.val(i) < 0) return ops_partials.build(0.0);
  }
  T_partials_return P(1.0);
  for (size_t i = 0; i < N; ++i) {
    if (n_vec.val(i) == std::numeric_limits<int>::max())
      return ops_partials.build(1.0);
    const T_partials_return n_dbl_p1 = n_vec.val(i) + 1.0;
    const T_partials_return mu_dbl = mu_vec.val(i);
    const T_partials_return phi_dbl = phi_vec.val(i);
    const T_partials_return inv_mu_plus_phi = stan::math::inv(mu_dbl + phi_dbl);
    const T_partials_return p_dbl = phi_dbl * inv_mu_plus_phi;
    const T_partials_return d_dbl = stan::math::square(inv_mu_plus_phi);
    const T_partials_return P_i =
        stan::math::inc_beta(phi_dbl, n_dbl_p1, p_dbl);
    P *= P_i;
    if constexpr (stan::is_any_autodiff_v<T_location, T_precision>) {
      T_partials_return d_p = 0, d_phi = 0, d_b = 0;
      if (P_i > 0.0 && log_inc_beta_grad(phi_dbl, n_dbl_p1, p_dbl, false, P_i,
                                         d_p, d_phi, d_b)) {
        if (!std::isfinite(d_p)) {
          const T_partials_return beta_func =
              stan::math::beta(phi_dbl, n_dbl_p1);
          d_p = stan::math::pow(1.0 - p_dbl, n_dbl_p1 - 1.0) *
                stan::math::pow(p_dbl, phi_dbl - 1.0) / (beta_func * P_i);
        }
      } else {
        const T_partials_return beta_func = stan::math::beta(phi_dbl, n_dbl_p1);
        d_p = stan::math::pow(1.0 - p_dbl, n_dbl_p1 - 1.0) *
              stan::math::pow(p_dbl, phi_dbl - 1.0) / (beta_func * P_i);
        T_partials_return g1 = 0, g2 = 0;
        if constexpr (stan::is_autodiff_v<T_precision>) {
          stan::math::grad_reg_inc_beta(
              g1, g2, phi_dbl, n_dbl_p1, p_dbl, stan::math::digamma(phi_dbl),
              stan::math::digamma(n_dbl_p1),
              stan::math::digamma(phi_dbl + n_dbl_p1), beta_func);
        }
        d_phi = g1 / P_i;
      }
      const T_partials_return dp_dscale = d_p * d_dbl;
      if constexpr (stan::is_autodiff_v<T_location>)
        stan::math::partials<0>(ops_partials)[i] -= dp_dscale * phi_dbl;
      if constexpr (stan::is_autodiff_v<T_precision>)
        stan::math::partials<1>(ops_partials)[i] += d_phi + dp_dscale * mu_dbl;
    }
  }
  if constexpr (stan::is_autodiff_v<T_location>) {
    for (size_t i = 0; i < stan::math::size(mu); ++i)
      stan::math::partials<0>(ops_partials)[i] *= P;
  }
  if constexpr (stan::is_autodiff_v<T_precision>) {
    for (size_t i = 0; i < stan::math::size(phi); ++i)
      stan::math::partials<1>(ops_partials)[i] *= P;
  }
  return ops_partials.build(P);
}

// Fast pure-double gamma_lcdf sharing prefix, lower series / upper CF, and
// dP/da in a single pass; falls back to Stan Math on extreme/corner inputs.
// Stan Math's grad_reg_lower_inc_gamma(a, z) delegates to -grad_reg_inc_gamma
// for small shape / moderate-to-large z and overflows exp(z) / series sums
// once z exceeds ~708 (yielding NaN when exp(-z) underflows to 0.0).
inline bool shape_grad_needs_stan_fallback(double a, double z) noexcept {
  if (z > 650.0) return true;
  if ((a < 0.8 && z > 15.0) || (a < 12.0 && z > 30.0)) return true;
  const double disc = -756.0 - z * z + 60.0 * z;
  return disc > 0.0 && a < std::sqrt(disc);
}

template <typename T_y, typename T_shape, typename T_inv_scale>
stan::return_type_t<T_y, T_shape, T_inv_scale> gamma_lcdf(
    const T_y& y, const T_shape& alpha, const T_inv_scale& beta) {
  using T_partials_return = stan::partials_return_t<T_y, T_shape, T_inv_scale>;
  using T_y_ref = stan::ref_type_t<T_y>;
  using T_alpha_ref = stan::ref_type_t<T_shape>;
  using T_beta_ref = stan::ref_type_t<T_inv_scale>;
  static constexpr const char* function = "gamma_lcdf";
  stan::math::check_consistent_sizes(function, "Random variable", y,
                                     "Shape parameter", alpha,
                                     "Inverse scale parameter", beta);
  T_y_ref y_ref = y;
  T_alpha_ref alpha_ref = alpha;
  T_beta_ref beta_ref = beta;
  stan::math::check_positive_finite(function, "Shape parameter", alpha_ref);
  stan::math::check_positive_finite(function, "Inverse scale parameter",
                                    beta_ref);
  stan::math::check_nonnegative(function, "Random variable", y_ref);
  if (stan::math::size_zero(y, alpha, beta)) return 0;

  T_partials_return P(0.0);
  auto ops_partials =
      stan::math::make_partials_propagator(y_ref, alpha_ref, beta_ref);
  stan::scalar_seq_view<T_y_ref> y_vec(y_ref);
  stan::scalar_seq_view<T_alpha_ref> alpha_vec(alpha_ref);
  stan::scalar_seq_view<T_beta_ref> beta_vec(beta_ref);
  const size_t N = stan::math::max_size(y, alpha, beta);

  for (size_t i = 0; i < stan::math::size(y); ++i) {
    if (y_vec.val(i) == 0) {
      return ops_partials.build(stan::math::negative_infinity());
    }
  }

  constexpr bool need_a = stan::is_autodiff_v<T_shape>;
  for (size_t n = 0; n < N; ++n) {
    const double y_dbl = y_vec.val(n);
    if (y_dbl == stan::math::INFTY) {
      return ops_partials.build(0.0);
    }
    const double alpha_dbl = alpha_vec.val(n);
    const double beta_dbl = beta_vec.val(n);
    const double beta_y_dbl = beta_dbl * y_dbl;

    double Pn = 0.0;
    double dp_da = 0.0;
    double prefix = 0.0;
    double log_Pn = 0.0;
    if (!(need_a && shape_grad_needs_stan_fallback(alpha_dbl, beta_y_dbl)) &&
        gamma_inc::try_gamma_p_with_grad_a(alpha_dbl, beta_y_dbl, need_a, Pn,
                                           dp_da, prefix, &log_Pn)) {
      P += log_Pn;
      if constexpr (stan::is_any_autodiff_v<T_y, T_inv_scale>) {
        const double inv_pn = 1.0 / Pn;
        const double dy = (prefix / y_dbl) * inv_pn;
        const double db = (prefix / beta_dbl) * inv_pn;
        if (std::isfinite(dy) && std::isfinite(db)) {
          if constexpr (stan::is_autodiff_v<T_y>)
            stan::math::partials<0>(ops_partials)[n] += dy;
          if constexpr (stan::is_autodiff_v<T_inv_scale>)
            stan::math::partials<2>(ops_partials)[n] += db;
        } else {
          const double log_beta_dbl = std::log(beta_dbl);
          const double log_y_dbl = std::log(y_dbl);
          const double d_num =
              (-beta_y_dbl) + (alpha_dbl - 1.0) * (log_beta_dbl + log_y_dbl);
          const double d_den = stan::math::lgamma(alpha_dbl) + log_Pn;
          const double d = std::exp(d_num - d_den);
          if constexpr (stan::is_autodiff_v<T_y>)
            stan::math::partials<0>(ops_partials)[n] += beta_dbl * d;
          if constexpr (stan::is_autodiff_v<T_inv_scale>)
            stan::math::partials<2>(ops_partials)[n] += y_dbl * d;
        }
      }
      if constexpr (need_a) {
        stan::math::partials<1>(ops_partials)[n] += dp_da / Pn;
      }
    } else {
      const double Pn_fb = stan::math::gamma_p(alpha_dbl, beta_y_dbl);
      const double log_Pn = std::log(Pn_fb);
      P += log_Pn;
      if constexpr (stan::is_any_autodiff_v<T_y, T_inv_scale>) {
        const double log_beta_dbl = std::log(beta_dbl);
        const double log_y_dbl = std::log(y_dbl);
        const double d_num =
            (-beta_y_dbl) + (alpha_dbl - 1.0) * (log_beta_dbl + log_y_dbl);
        const double d_den = stan::math::lgamma(alpha_dbl) + log_Pn;
        const double d = std::exp(d_num - d_den);
        if constexpr (stan::is_autodiff_v<T_y>)
          stan::math::partials<0>(ops_partials)[n] += beta_dbl * d;
        if constexpr (stan::is_autodiff_v<T_inv_scale>)
          stan::math::partials<2>(ops_partials)[n] += y_dbl * d;
      }
      if constexpr (need_a) {
        stan::math::partials<1>(ops_partials)[n] +=
            stan::math::grad_reg_lower_inc_gamma(alpha_dbl, beta_y_dbl) / Pn_fb;
      }
    }
  }
  return ops_partials.build(P);
}

// Fast pure-double gamma_lccdf sharing prefix, upper CF / lower series, and
// d/da log(Q) in a single pass; falls back to Stan Math on corner inputs.
template <typename T_y, typename T_shape, typename T_inv_scale>
stan::return_type_t<T_y, T_shape, T_inv_scale> gamma_lccdf(
    const T_y& y, const T_shape& alpha, const T_inv_scale& beta) {
  using T_partials_return = stan::partials_return_t<T_y, T_shape, T_inv_scale>;
  using T_y_ref = stan::ref_type_t<T_y>;
  using T_alpha_ref = stan::ref_type_t<T_shape>;
  using T_beta_ref = stan::ref_type_t<T_inv_scale>;
  static constexpr const char* function = "gamma_lccdf";
  stan::math::check_consistent_sizes(function, "Random variable", y,
                                     "Shape parameter", alpha,
                                     "Inverse scale parameter", beta);
  T_y_ref y_ref = y;
  T_alpha_ref alpha_ref = alpha;
  T_beta_ref beta_ref = beta;
  stan::math::check_positive_finite(function, "Shape parameter", alpha_ref);
  stan::math::check_positive_finite(function, "Inverse scale parameter",
                                    beta_ref);
  stan::math::check_nonnegative(function, "Random variable", y_ref);
  if (stan::math::size_zero(y, alpha, beta)) return 0;

  T_partials_return P(0.0);
  auto ops_partials =
      stan::math::make_partials_propagator(y_ref, alpha_ref, beta_ref);
  stan::scalar_seq_view<T_y_ref> y_vec(y_ref);
  stan::scalar_seq_view<T_alpha_ref> alpha_vec(alpha_ref);
  stan::scalar_seq_view<T_beta_ref> beta_vec(beta_ref);
  const size_t N = stan::math::max_size(y, alpha, beta);

  constexpr bool need_a = stan::is_autodiff_v<T_shape>;
  for (size_t n = 0; n < N; ++n) {
    const double y_val = y_vec.val(n);
    if (y_val == 0.0) continue;
    if (y_val == stan::math::INFTY) {
      return ops_partials.build(stan::math::negative_infinity());
    }
    const double alpha_val = alpha_vec.val(n);
    const double beta_val = beta_vec.val(n);
    const double beta_y = beta_val * y_val;
    if (beta_y == stan::math::INFTY) {
      return ops_partials.build(stan::math::negative_infinity());
    }

    double log_q = 0.0;
    double dlog_q_da = 0.0;
    double q_inv_prefix = 0.0;
    // For active shape in the beta_y > alpha + 1 branch, CmdStan's
    // gamma_lccdf calls grad_reg_inc_gamma(precision=1e-6), which can differ
    // by ~5e-4 from the exact CF derivative; fall back there to keep
    // signature_refs parity with CmdStan.
    const bool use_fast =
        !(need_a && (beta_y > alpha_val + 1.0 ||
                     shape_grad_needs_stan_fallback(alpha_val, beta_y))) &&
        gamma_inc::try_log_gamma_q_with_grad(alpha_val, beta_y, need_a, log_q,
                                             dlog_q_da, q_inv_prefix);
    if (use_fast) {
      P += log_q;
      if constexpr (stan::is_any_autodiff_v<T_y, T_inv_scale>) {
        const double dy = q_inv_prefix / y_val;
        const double db = q_inv_prefix / beta_val;
        if (std::isfinite(dy) && std::isfinite(db)) {
          if constexpr (stan::is_autodiff_v<T_y>)
            stan::math::partials<0>(ops_partials)[n] -= dy;
          if constexpr (stan::is_autodiff_v<T_inv_scale>)
            stan::math::partials<2>(ops_partials)[n] -= db;
        } else {
          const double log_y = std::log(y_val);
          const double log_pdf = alpha_val * std::log(beta_val) -
                                 stan::math::lgamma(alpha_val) +
                                 std::fma(alpha_val, log_y, -log_y) - beta_y;
          const double hazard = std::exp(log_pdf - log_q);
          if constexpr (stan::is_autodiff_v<T_y>)
            stan::math::partials<0>(ops_partials)[n] -= hazard;
          if constexpr (stan::is_autodiff_v<T_inv_scale>)
            stan::math::partials<2>(ops_partials)[n] -=
                (y_val / beta_val) * hazard;
        }
      }
      if constexpr (need_a) {
        stan::math::partials<1>(ops_partials)[n] += dlog_q_da;
      }
    } else {
      constexpr bool partials_fvar = stan::is_fvar_v<T_partials_return>;
      std::optional<std::pair<T_partials_return, T_partials_return>> result;
      if (beta_y > alpha_val + 1.0) {
        result = stan::math::internal::eval_q_cf<false, partials_fvar, T_shape>(
            alpha_val, beta_y);
      } else {
        result = stan::math::internal::eval_q_log1m<partials_fvar, T_shape>(
            alpha_val, beta_y);
        if (!result && beta_y > 0.0) {
          result =
              stan::math::internal::eval_q_cf<false, partials_fvar, T_shape>(
                  alpha_val, beta_y);
        }
      }
      if (!result) {
        return ops_partials.build(stan::math::negative_infinity());
      }
      P += result->first;
      if constexpr (stan::is_any_autodiff_v<T_y, T_inv_scale>) {
        const double log_y = std::log(y_val);
        const double log_pdf = alpha_val * std::log(beta_val) -
                               stan::math::lgamma(alpha_val) +
                               std::fma(alpha_val, log_y, -log_y) - beta_y;
        const double hazard = std::exp(log_pdf - result->first);
        if constexpr (stan::is_autodiff_v<T_y>)
          stan::math::partials<0>(ops_partials)[n] -= hazard;
        if constexpr (stan::is_autodiff_v<T_inv_scale>)
          stan::math::partials<2>(ops_partials)[n] -=
              (y_val / beta_val) * hazard;
      }
      if constexpr (need_a) {
        stan::math::partials<1>(ops_partials)[n] += result->second;
      }
    }
  }
  return ops_partials.build(P);
}

}  // namespace cdf_impl

#define STANLI_DEFINE_CDF_FWD_VEC(code, fn, n)                                \
  void fn##_fwd_gen(KernelCtx& ctx) {                                         \
    cdf_fwd_dispatch<n>(code, ctx,                                            \
                        [](const auto&... a) { return cdf_impl::fn(a...); }); \
  }

STANLI_SCALAR_CDF_LIST_A(STANLI_DEFINE_CDF_FWD_VEC)
STANLI_SCALAR_CDF_LIST_B(STANLI_DEFINE_CDF_FWD_VEC)
#undef STANLI_DEFINE_CDF_FWD_VEC

#define STANLI_DEFINE_INT_CDF_FWD_VEC(code, fn, nreal)                         \
  void fn##_fwd_gen(KernelCtx& ctx) {                                          \
    if constexpr (code == OP_POISSON_LCDF) {                                   \
      poisson_lcdf_fused_fwd(ctx);                                             \
    } else if constexpr (code == OP_POISSON_LCCDF) {                           \
      poisson_lccdf_fused_fwd(ctx);                                            \
    } else {                                                                   \
      if (ctx.n_idata == 1 && all_real_scalar<nreal>(ctx)) {                   \
        const int y_scalar = ctx.idata[0];                                     \
        cdf_fwd_scalar<nreal>(ctx, [&](const auto&... a) {                     \
          return cdf_impl::fn(y_scalar, a...);                                 \
        });                                                                    \
        return;                                                                \
      }                                                                        \
      const BroadcastPlan plan = plan_broadcast<nreal>(ctx, ctx.n_idata);      \
      if (plan.collapse_to_zero && !cdf_checks_after_empty(code)) {            \
        bool any_scalar = (ctx.n_idata == 1);                                  \
        for (int k = 0; k < nreal; ++k)                                        \
          if (ctx.in[k].len == 1) any_scalar = true;                           \
        if (any_scalar) {                                                      \
          const int y_chk = (ctx.n_idata == 1) ? ctx.idata[0] : 0;             \
          precheck_empty_scalars<nreal>(ctx, [&](const auto&... a) {           \
            return stan::math::fn(y_chk, a...);                                \
          });                                                                  \
        }                                                                      \
      }                                                                        \
      ScratchMark scratch(ctx_scratch(ctx));                                   \
      IntArgBuf y_buf;                                                         \
      y_buf.prepare(scratch, ctx.idata, ctx.n_idata, true, plan.target_len,    \
                    plan.collapse_to_zero);                                    \
      const auto y = y_buf.view();                                             \
      std::array<bool, 4> is_scalar = {ctx.n_idata == 1, false, false, false}; \
      for (int k = 0; k < nreal; ++k) is_scalar[k + 1] = (ctx.in[k].len == 1); \
      cdf_fwd_vec_planned<nreal>(                                              \
          code, ctx, plan, is_scalar,                                          \
          [&](const auto&... a) { return cdf_impl::fn(y, a...); });            \
    }                                                                          \
  }

STANLI_INT_CDF_LIST(STANLI_DEFINE_INT_CDF_FWD_VEC)
#undef STANLI_DEFINE_INT_CDF_FWD_VEC

#define STANLI_DEFINE_TWO_INT_CDF_FWD_VEC(code, fn, nreal)                   \
  void fn##_fwd_gen(KernelCtx& ctx) {                                        \
    const IntGroups groups = int_groups(ctx.idata, ctx.n_idata, 2);          \
    if (groups.group[0].scalar && groups.group[1].scalar &&                  \
        all_real_scalar<nreal>(ctx)) {                                       \
      const int n_scalar = groups.group[0].values[0];                        \
      const int N_scalar = groups.group[1].values[0];                        \
      cdf_fwd_scalar<nreal>(ctx, [&](const auto&... a) {                     \
        return stan::math::fn(n_scalar, N_scalar, a...);                     \
      });                                                                    \
      return;                                                                \
    }                                                                        \
    const BroadcastPlan plan = plan_broadcast<nreal>(                        \
        ctx, groups.group[0].count, groups.group[0].scalar,                  \
        groups.group[1].count, groups.group[1].scalar);                      \
    if (plan.collapse_to_zero && !cdf_checks_after_empty(code)) {            \
      bool any_scalar = groups.group[0].scalar || groups.group[1].scalar;    \
      for (int k = 0; k < nreal; ++k)                                        \
        if (ctx.in[k].len == 1) any_scalar = true;                           \
      if (any_scalar) {                                                      \
        const int n_chk =                                                    \
            groups.group[0].scalar ? groups.group[0].values[0] : 0;          \
        const int N_chk =                                                    \
            groups.group[1].scalar ? groups.group[1].values[0] : 1;          \
        precheck_empty_scalars<nreal>(ctx, [&](const auto&... a) {           \
          return stan::math::fn(n_chk, N_chk, a...);                         \
        });                                                                  \
      }                                                                      \
    }                                                                        \
    ScratchMark scratch(ctx_scratch(ctx));                                   \
    IntArgBuf n_buf, N_buf;                                                  \
    n_buf.prepare(scratch, groups.group[0].values, groups.group[0].count,    \
                  groups.group[0].scalar, plan.target_len,                   \
                  plan.collapse_to_zero);                                    \
    N_buf.prepare(scratch, groups.group[1].values, groups.group[1].count,    \
                  groups.group[1].scalar, plan.target_len,                   \
                  plan.collapse_to_zero);                                    \
    const auto n = n_buf.view();                                             \
    const auto N = N_buf.view();                                             \
    std::array<bool, 4> is_scalar = {groups.group[0].scalar,                 \
                                     groups.group[1].scalar, false, false};  \
    for (int k = 0; k < nreal; ++k) is_scalar[k + 2] = (ctx.in[k].len == 1); \
    cdf_fwd_vec_planned<nreal>(                                              \
        code, ctx, plan, is_scalar,                                          \
        [&](const auto&... a) { return stan::math::fn(n, N, a...); });       \
  }

STANLI_TWO_INT_CDF_LIST(STANLI_DEFINE_TWO_INT_CDF_FWD_VEC)
#undef STANLI_DEFINE_TWO_INT_CDF_FWD_VEC

}  // namespace dens
}  // namespace stanli
