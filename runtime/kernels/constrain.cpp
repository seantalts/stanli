// Constraint transform kernels. The lower, upper, lower-upper and
// offset-multiplier arithmetic lives in bound_transform.hpp. The structured
// transforms follow Stan Math's REV overloads: CmdStan's parameters are Eigen
// matrices of vars, and the rev matrix overloads compute their
// transcendentals over strided .val() expressions that Eigen cannot
// packet-vectorize, so the reference arithmetic is scalar libm per element.
// The stored intermediates live in scratch and are reused by backward, as the
// rev overloads reuse their arena copies.
//
// out = constrained values, out2 = summed log-jacobian term.
#include <stanli/bound_transform.hpp>
#include <stanli/optable.hpp>
#include <stanli/packet.hpp>
#include <stanli/pairwise_sum.hpp>
#include <stanli/stanlir_model_runner.hpp>

#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/prim/constraint/corr_constrain.hpp>
#include <stan/math/prim/fun/abs.hpp>
#include <stan/math/prim/fun/atanh.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/dot_product.hpp>
#include <stan/math/prim/fun/exp.hpp>
#include <stan/math/prim/fun/fabs.hpp>
#include <stan/math/prim/fun/log.hpp>
#include <stan/math/prim/fun/log1m.hpp>
#include <stan/math/prim/fun/sqrt.hpp>
#include <stan/math/prim/fun/square.hpp>
#include <stan/math/prim/fun/sum.hpp>
#include <stan/math/prim/fun/tanh.hpp>
#include <stan/math/prim/fun/value_of_rec.hpp>
#include <stan/math/prim/functor/apply_scalar_unary.hpp>
#include <stan/math/rev/core.hpp>
#include <stan/math/rev/fun/abs.hpp>
#include <stan/math/rev/fun/atanh.hpp>
#include <stan/math/rev/fun/dot_product.hpp>
#include <stan/math/rev/fun/exp.hpp>
#include <stan/math/rev/fun/fabs.hpp>
#include <stan/math/rev/fun/log.hpp>
#include <stan/math/rev/fun/log1m.hpp>
#include <stan/math/rev/fun/sqrt.hpp>
#include <stan/math/rev/fun/square.hpp>
#include <stan/math/rev/fun/sum.hpp>
#include <stan/math/rev/fun/tanh.hpp>
#include <stan/math/rev/fun/value_of_rec.hpp>
#include <stan/math/rev/functor/apply_scalar_unary.hpp>
#include <stan/math/rev/meta.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace stanli {
namespace {

int64_t matrix_rows(const KernelCtx& ctx) {
  return ctx.n_idata > 0 ? ctx.idata[0] : 0;
}

// The arithmetic is in bound_transform.hpp, which the register program's
// callable transforms share.
bound::Args bound_args(KernelCtx& ctx) {
  bound::Args c;
  c.n = ctx.in[0].len;
  c.x = ctx.in[0].data;
  c.a = ctx.in[1].data;
  c.a_len = ctx.in[1].len;
  if (ctx.n_in > 2) {
    c.b = ctx.in[2].data;
    c.b_len = ctx.in[2].len;
  }
  c.out = ctx.out.data;
  c.jac = ctx.out2.data;
  c.scratch = ctx.scratch;
  return c;
}
bound::Adjoints bound_adjoints(KernelCtx& ctx) {
  bound::Adjoints d;
  d.dout = ctx.out_adj_vec.data;
  d.jac_adj = ctx.out2_adj;
  d.x = ctx.in_adj[0].data;
  d.a = ctx.in_adj[1].data;
  if (ctx.n_in > 2) d.b = ctx.in_adj[2].data;
  return d;
}

void clower_fwd(KernelCtx& ctx) { bound::lower_forward(bound_args(ctx)); }
void clower_bwd(KernelCtx& ctx) {
  bound::lower_backward(bound_args(ctx), bound_adjoints(ctx));
}
void cupper_fwd(KernelCtx& ctx) { bound::upper_forward(bound_args(ctx)); }
void cupper_bwd(KernelCtx& ctx) {
  bound::upper_backward(bound_args(ctx), bound_adjoints(ctx));
}
// A parameter read whose bounds are constant passes log(ub - lb) as a
// fourth input (constant_lub_log_diff), taken from the module's data. A
// runner that binds other data (InterpRunner::set_data) ignores that input
// and checks the bounds that it reads, as the three-input call does.
bound::Args lu_args(KernelCtx& ctx) {
  bound::Args c = bound_args(ctx);
  const bool rebound =
      ctx.eval_state != nullptr && ctx.eval_state->data_rebound;
  if (ctx.n_in > 3 && !rebound) {
    c.log_diff = ctx.in[3].data;
    c.log_diff_len = ctx.in[3].len;
  }
  return c;
}
void clu_fwd(KernelCtx& ctx) { bound::lower_upper_forward(lu_args(ctx)); }
void clu_bwd(KernelCtx& ctx) {
  bound::lower_upper_backward(lu_args(ctx), bound_adjoints(ctx));
}

int64_t constrain_scratch(const KernelShape& shape) { return shape.in_len[0]; }

// Every transform below has the same execution protocol: prim forward, then
// a nested REV replay seeded by constrained-value and jacobian adjoints,
// except simplex and the two ordered kinds, whose pullbacks are closed form.
// idata starts with the outer batch count and one leaf's raw width; keeping
// both explicit makes an empty outer batch a plain zero-iteration loop. The
// kind is compile-time data, so registration still installs direct function
// pointers and adds no dispatch to the execution path.
template <CallableTransformKind K, bool IsMatrix = false, typename Y,
          typename Lp>
auto apply_structured(const Y& y, Lp& lp, const KernelCtx& ctx) {
  return structured::apply_constrain_leaf<K, IsMatrix>(
      y, lp, ctx.idata[2], ctx.n_idata > 3 ? ctx.idata[3] : 0,
      values_only(ctx) || (ctx.variant & kUnitVectorChecksNorm));
}

template <CallableTransformKind K, bool IsMatrix = false>
int64_t structured_output_width(const KernelCtx& ctx) {
  if constexpr (structured::kMatrixCon<K, IsMatrix>)
    return ctx.idata[2] * ctx.idata[3];
  else
    return ctx.idata[2];
}

// The prim vector overload uses Eigen's packet tanh, whereas Matrix<var>
// calls scalar std::tanh. Follow the pinned cholesky_corr_constrain algorithm
// with scalar transcendentals so the forward values agree with the tape that
// structured_bwd replays. Value-only evaluation retains the prim overload.
Eigen::MatrixXd cholesky_corr_rev_values(
    const Eigen::Map<const Eigen::VectorXd>& y, int K, double& lp,
    double* retained, bool& eligible) {
  stan::math::check_size_match("cholesky_corr_constrain", "y.size()", y.size(),
                               "k_choose_2", (K * (K - 1)) / 2);
  Eigen::VectorXd z(y.size());
  double* prefixes = retained + y.size();
  double* roots = prefixes + y.size();
  double* diagonal = roots + y.size();
  double jacobian = 0.0;
  for (Eigen::Index i = 0; i < y.size(); ++i) {
    z(i) = std::tanh(y(i));
    retained[i] = z(i);
    eligible = eligible && std::isfinite(z(i)) && z(i) * z(i) < 1.0;
    jacobian += stan::math::log1m(stan::math::square(z(i)));
  }
  lp += jacobian;
  Eigen::MatrixXd x = Eigen::MatrixXd::Zero(K, K);
  if (K == 0) return x;
  x(0, 0) = 1.0;
  int k = 0;
  for (int i = 1; i < K; ++i) {
    prefixes[k] = 0.0;
    roots[k] = 1.0;
    x(i, 0) = z(k++);
    double sum_sqs = stan::math::square(x(i, 0));
    for (int j = 1; j < i; ++j) {
      lp += 0.5 * stan::math::log1m(sum_sqs);
      prefixes[k] = sum_sqs;
      roots[k] = std::sqrt(1.0 - sum_sqs);
      eligible = eligible && std::isfinite(roots[k]) && roots[k] > 0.0;
      x(i, j) = z(k) * roots[k];
      ++k;
      sum_sqs += stan::math::square(x(i, j));
    }
    x(i, i) = std::sqrt(1.0 - sum_sqs);
    diagonal[i] = x(i, i);
    eligible = eligible && std::isfinite(diagonal[i]) && diagonal[i] > 0.0;
  }
  return x;
}

// The var overload of multiply_lower_tri_self_transpose forms L * L' with an
// Eigen triangular product, which rounds differently from the prim loop of
// dot products. Use the same product so the forward values agree with the
// tape structured_bwd replays and with CmdStan's log density.
Eigen::MatrixXd cov_matrix_rev_values(
    const Eigen::Map<const Eigen::VectorXd>& y, Eigen::Index K, double& lp) {
  stan::math::check_size_match("cov_matrix_constrain", "x.size()", y.size(),
                               "K + (K choose 2)", (K * (K + 1)) / 2);
  Eigen::MatrixXd L = Eigen::MatrixXd::Zero(K, K);
  int i = 0;
  for (Eigen::Index m = 0; m < K; ++m) {
    L.row(m).head(m) = y.segment(i, m);
    i += m;
    L.coeffRef(m, m) = std::exp(y.coeff(i++));
  }
  lp += K * stan::math::LOG_TWO;
  for (Eigen::Index k = 0; k < K; ++k) lp += (K - k + 1) * std::log(L(k, k));
  if (K == 0) return L;
  return L.triangularView<Eigen::Lower>() * L.transpose();
}

template <CallableTransformKind K, bool IsMatrix = false>
void structured_fwd(KernelCtx& ctx) {
  const int64_t nb = ctx.idata[0], inner_raw = ctx.idata[1];
  const int64_t inner_con = structured_output_width<K, IsMatrix>(ctx);
  double lp = 0.0;
  if constexpr (K == CallableTransformKind::CholeskyFactorCorr)
    ctx.scratch[0] = values_only(ctx) ? 0.0 : 1.0;
  for (int64_t b = 0; b < nb; ++b) {
    if constexpr (structured::kMatrixRaw<K, IsMatrix>) {
      const int64_t raw_rows =
          ctx.idata[2] -
          (K == CallableTransformKind::StochasticColumn || IsMatrix);
      const int64_t raw_cols =
          ctx.idata[3] -
          (K == CallableTransformKind::StochasticRow || IsMatrix);
      const Eigen::Map<const Eigen::MatrixXd> y(ctx.in[0].data + b * inner_raw,
                                                raw_rows, raw_cols);
      const auto x = apply_structured<K, IsMatrix>(y, lp, ctx);
      for (int64_t i = 0; i < inner_con; ++i)
        ctx.out.data[b * inner_con + i] = x.data()[i];
    } else {
      const Eigen::Map<const Eigen::VectorXd> y(ctx.in[0].data + b * inner_raw,
                                                inner_raw);
      if constexpr (K == CallableTransformKind::CholeskyFactorCorr) {
        if (!values_only(ctx)) {
          bool eligible = ctx.scratch[0] != 0.0;
          double* retained =
              ctx.scratch + 1 + b * (3 * inner_raw + ctx.idata[2]);
          const auto x =
              cholesky_corr_rev_values(y, ctx.idata[2], lp, retained, eligible);
          ctx.scratch[0] = eligible ? 1.0 : 0.0;
          std::copy_n(x.data(), inner_con, ctx.out.data + b * inner_con);
          continue;
        }
      }
      if constexpr (K == CallableTransformKind::CovMatrix) {
        if (!values_only(ctx)) {
          const auto x = cov_matrix_rev_values(y, ctx.idata[2], lp);
          std::copy_n(x.data(), inner_con, ctx.out.data + b * inner_con);
          continue;
        }
      }
      const auto x = apply_structured<K>(y, lp, ctx);
      for (int64_t i = 0; i < inner_con; ++i)
        ctx.out.data[b * inner_con + i] = x.data()[i];
      if constexpr (K == CallableTransformKind::Ordered) {
        double* exp_x = ctx.scratch + b * inner_raw;
        for (int64_t n = 1; n < inner_raw; ++n) exp_x[n - 1] = std::exp(y(n));
      } else if constexpr (K == CallableTransformKind::PositiveOrdered) {
        double* exp_x = ctx.scratch + b * inner_raw;
        for (int64_t n = 0; n < inner_raw; ++n) exp_x[n] = std::exp(y(n));
      }
    }
  }
  ctx.out2.data[0] = lp;
}

// rev/constraint/simplex_constrain.hpp: the softmax pullback with the
// Jacobian term, then internal::sum_to_zero_vector_backprop's loop, written
// out so that z_adj needs no vector of its own.
void simplex_bwd_batch(KernelCtx& ctx, int64_t b, int64_t inner_raw,
                       int64_t inner_con) {
  const double* res = ctx.out.data + b * inner_con;
  const double* seed = ctx.out_adj_vec.data + b * inner_con;
  double* y_adj = ctx.in_adj[0].data + b * inner_raw;
  double dot = 0.0;
  for (int64_t i = 0; i < inner_con; ++i) dot += seed[i] * res[i];
  const double c = dot + (double)inner_con * ctx.out2_adj;
  const auto z_adj = [&](int64_t i) {
    return -res[i] * c + (res[i] * seed[i] + ctx.out2_adj);
  };
  double sum_u_adj = 0.0;
  for (int64_t i = 0; i < inner_raw; ++i) {
    const double n = (double)(i + 1);
    sum_u_adj += z_adj(i);
    const double v_adj = -z_adj(i + 1) * n;
    y_adj[i] += (v_adj + sum_u_adj) / std::sqrt(n * (n + 1));
  }
}

template <CallableTransformKind K>
void ordered_bwd_batch(KernelCtx& ctx, int64_t b, int64_t inner_raw,
                       int64_t inner_con) {
  const double* exp_x = ctx.scratch + b * inner_raw;
  const double* seed = ctx.out_adj_vec.data + b * inner_con;
  double* x_adj = ctx.in_adj[0].data + b * inner_raw;
  double rolling = 0.0;
  if constexpr (K == CallableTransformKind::Ordered) {
    for (int64_t n = inner_raw - 1; n > 0; --n) {
      rolling += seed[n];
      if (rolling != 0.0) x_adj[n] += exp_x[n - 1] * rolling;
      x_adj[n] += ctx.out2_adj;
    }
    if (inner_raw > 0) x_adj[0] += rolling + seed[0];
  } else {
    for (int64_t n = inner_raw - 1; n >= 0; --n) {
      rolling += seed[n];
      if (rolling != 0.0) x_adj[n] += exp_x[n] * rolling;
      x_adj[n] += ctx.out2_adj;
    }
  }
}

// Reverse the pinned scalar-var primitive sequence, retaining each prefix
// instead of reconstructing it from rounded output squares. Exceptional
// transform histories use the established tape below.
void cholesky_corr_bwd_batch(KernelCtx& ctx, int64_t b, int64_t raw,
                             int64_t inner_con) {
  const int size = ctx.idata[2];
  const double* z = ctx.scratch + 1 + b * (3 * raw + size);
  const double* prefix = z + raw;
  const double* root = prefix + raw;
  const double* diagonal = root + raw;
  const double* seed = ctx.out_adj_vec.data + b * inner_con;
  const double* y = ctx.in[0].data + b * raw;
  double* adjoint = ctx.in_adj[0].data + b * raw;
  const double lp_adj = 0.0 + ctx.out2_adj;
  const auto scatter = [&](int64_t k, double z_adj) {
    // corr_constrain's log1m(square(z)) contribution runs after the
    // Cholesky arithmetic, followed by scalar tanh's cosh-based derivative.
    const double square_adj = 0.0 + lp_adj / (z[k] * z[k] - 1.0);
    z_adj += square_adj * 2.0 * z[k];
    const double c = std::cosh(y[k]);
    adjoint[k] += 0.0 + z_adj / (c * c);
  };
  int64_t k = raw;
  for (int i = size - 1; i > 0; --i) {
    const double diagonal_adj = 0.0 + seed[i * size + i];
    const double difference_adj = 0.0 + diagonal_adj / (2.0 * diagonal[i]);
    double sum_adj = 0.0 - difference_adj;
    for (int j = i - 1; j > 0; --j) {
      --k;
      const double x = z[k] * root[k];
      // sum_next = sum_previous + square(x): both edges accumulate
      // into fresh zero adjoints before the multiply/sqrt/log1m reverse.
      const double square_adj = 0.0 + sum_adj;
      double previous_adj = 0.0 + sum_adj;
      double x_adj = 0.0 + seed[j * size + i];
      x_adj += square_adj * 2.0 * x;
      const double z_adj = 0.0 + x_adj * root[k];
      const double root_adj = 0.0 + x_adj * z[k];
      const double difference_adj = 0.0 + root_adj / (2.0 * root[k]);
      previous_adj -= difference_adj;
      const double log_adj = 0.0 + lp_adj * 0.5;
      previous_adj += log_adj / (prefix[k] - 1.0);
      sum_adj = previous_adj;
      scatter(k, z_adj);
    }
    --k;
    double z_adj = 0.0 + seed[i];
    z_adj += sum_adj * 2.0 * z[k];
    scatter(k, z_adj);
  }
}

int64_t cholesky_corr_scratch(const KernelShape& shape) {
  return 1 + int64_t(shape.idata[0]) *
                 (3 * int64_t(shape.idata[1]) + shape.idata[2]);
}

bool cov_matrix_bwd_batch(KernelCtx& ctx, int64_t b, int64_t inner_raw,
                          int64_t inner_con) {
  const int64_t K = ctx.idata[2];
  if (K == 0) return true;
  if (!std::isfinite(ctx.out2_adj)) return false;
  const double* y = ctx.in[0].data + b * inner_raw;
  Eigen::MatrixXd L = Eigen::MatrixXd::Zero(K, K);
  int64_t idx = 0;
  for (int64_t m = 0; m < K; ++m) {
    for (int64_t j = 0; j < m; ++j) L(m, j) = y[idx++];
    L(m, m) = std::exp(y[idx++]);
  }
  if (!L.allFinite()) return false;
  const Eigen::Map<const Eigen::MatrixXd> G(
      ctx.out_adj_vec.data + b * inner_con, K, K);
  if (!G.allFinite()) return false;
  const Eigen::MatrixXd dL =
      (G + G.transpose()) * L.triangularView<Eigen::Lower>();
  if (!dL.allFinite()) return false;
  double* y_adj = ctx.in_adj[0].data + b * inner_raw;
  idx = 0;
  for (int64_t m = 0; m < K; ++m) {
    for (int64_t j = 0; j < m; ++j) y_adj[idx++] += dL(m, j);
    y_adj[idx++] += dL(m, m) * L(m, m) + (double)(K - m + 1) * ctx.out2_adj;
  }
  return true;
}

bool cholesky_cov_bwd_batch(KernelCtx& ctx, int64_t b, int64_t inner_raw,
                            int64_t inner_con) {
  const int64_t M = ctx.idata[2], N = ctx.idata[3];
  if (M == 0 || N == 0) return true;
  if (!std::isfinite(ctx.out2_adj)) return false;
  const double* out = ctx.out.data + b * inner_con;
  const double* G = ctx.out_adj_vec.data + b * inner_con;
  // Validate all diagonals before mutating y_adj so a fallback to replay on
  // this batch never double-accumulates earlier rows.
  for (int64_t m = 0; m < N; ++m)
    if (!std::isfinite(out[m * M + m]) || !std::isfinite(G[m * M + m]))
      return false;
  double* y_adj = ctx.in_adj[0].data + b * inner_raw;
  int64_t idx = 0;
  for (int64_t m = 0; m < N; ++m) {
    for (int64_t j = 0; j < m; ++j) y_adj[idx++] += G[j * M + m];
    const double lmm = out[m * M + m];
    const double gmm = G[m * M + m];
    y_adj[idx++] += gmm * lmm + ctx.out2_adj;
  }
  for (int64_t m = N; m < M; ++m)
    for (int64_t j = 0; j < N; ++j) y_adj[idx++] += G[j * M + m];
  return true;
}

template <CallableTransformKind K, bool IsMatrix = false>
void structured_bwd(KernelCtx& ctx) {
  if (ctx.in_adj[0].data == nullptr || ctx.idata[1] == 0) return;
  const int64_t nb = ctx.idata[0], inner_raw = ctx.idata[1];
  const int64_t inner_con = structured_output_width<K, IsMatrix>(ctx);
  if constexpr (K == CallableTransformKind::Simplex) {
    for (int64_t b = 0; b < nb; ++b)
      simplex_bwd_batch(ctx, b, inner_raw, inner_con);
    return;
  }
  if constexpr (K == CallableTransformKind::SumToZero && !IsMatrix) {
    // Volume preserving: the Jacobian term has no adjoint.
    Eigen::VectorXd z_adj(inner_con);
    for (int64_t b = 0; b < nb; ++b) {
      z_adj = Eigen::Map<const Eigen::VectorXd>(
          ctx.out_adj_vec.data + b * inner_con, inner_con);
      Eigen::Map<Eigen::VectorXd> y_adj(ctx.in_adj[0].data + b * inner_raw,
                                        inner_raw);
      stan::math::internal::sum_to_zero_vector_backprop(y_adj, z_adj);
    }
    return;
  }
  if constexpr (K == CallableTransformKind::Ordered ||
                K == CallableTransformKind::PositiveOrdered) {
    for (int64_t b = 0; b < nb; ++b)
      ordered_bwd_batch<K>(ctx, b, inner_raw, inner_con);
    return;
  }
  if constexpr (K == CallableTransformKind::CholeskyFactorCorr) {
    if (ctx.scratch[0] != 0.0) {
      for (int64_t b = 0; b < nb; ++b)
        cholesky_corr_bwd_batch(ctx, b, inner_raw, inner_con);
      return;
    }
  }
  int64_t b_start = 0;
  if constexpr (K == CallableTransformKind::CovMatrix) {
    for (; b_start < nb; ++b_start)
      if (!cov_matrix_bwd_batch(ctx, b_start, inner_raw, inner_con)) break;
    if (b_start == nb) return;
  }
  if constexpr (K == CallableTransformKind::CholeskyFactorCov) {
    for (; b_start < nb; ++b_start)
      if (!cholesky_cov_bwd_batch(ctx, b_start, inner_raw, inner_con)) break;
    if (b_start == nb) return;
  }
  using stan::math::var;
  for (int64_t b = b_start; b < nb; ++b) {
    stan::math::nested_rev_autodiff nested;
    var lp = 0.0;
    const Eigen::Map<const Eigen::VectorXd> seed(
        ctx.out_adj_vec.data + b * inner_con, inner_con);
    if constexpr (structured::kMatrixRaw<K, IsMatrix>) {
      const int64_t raw_rows =
          ctx.idata[2] -
          (K == CallableTransformKind::StochasticColumn || IsMatrix);
      const int64_t raw_cols =
          ctx.idata[3] -
          (K == CallableTransformKind::StochasticRow || IsMatrix);
      Eigen::Matrix<var, -1, -1> y(raw_rows, raw_cols);
      for (int64_t i = 0; i < inner_raw; ++i)
        y.data()[i] = ctx.in[0].data[b * inner_raw + i];
      const auto x = apply_structured<K, IsMatrix>(y, lp, ctx);
      // Eigen storage is column-major here, matching the old explicit
      // j*rows+i flattening and therefore its dot-product construction order.
      Eigen::Matrix<var, -1, 1> flat(inner_con);
      for (int64_t i = 0; i < inner_con; ++i) flat(i) = x.data()[i];
      var objective = stan::math::dot_product(seed, flat);
      if constexpr (!(K == CallableTransformKind::SumToZero && IsMatrix))
        objective += ctx.out2_adj * lp;
      stan::math::grad(objective.vi_);
      for (int64_t i = 0; i < inner_raw; ++i)
        ctx.in_adj[0].data[b * inner_raw + i] += y.data()[i].adj();
    } else {
      Eigen::Matrix<var, -1, 1> y(inner_raw);
      for (int64_t i = 0; i < inner_raw; ++i)
        y(i) = ctx.in[0].data[b * inner_raw + i];
      const auto x = apply_structured<K, IsMatrix>(y, lp, ctx);
      if constexpr (structured::kMatrixCon<K, IsMatrix>) {
        Eigen::Matrix<var, -1, 1> flat(inner_con);
        for (int64_t i = 0; i < inner_con; ++i) flat(i) = x.data()[i];
        var objective = stan::math::dot_product(seed, flat) + ctx.out2_adj * lp;
        stan::math::grad(objective.vi_);
      } else {
        var objective = stan::math::dot_product(seed, x) + ctx.out2_adj * lp;
        stan::math::grad(objective.vi_);
      }
      for (int64_t i = 0; i < inner_raw; ++i)
        ctx.in_adj[0].data[b * inner_raw + i] += y(i).adj();
    }
  }
}

template <CallableTransformKind K, bool IsMatrix = false>
void register_structured(uint16_t opcode) {
  constexpr bool kNeedsScratch = K == CallableTransformKind::Ordered ||
                                 K == CallableTransformKind::PositiveOrdered;
  register_kernel(
      opcode, Kernel{structured_fwd<K, IsMatrix>, structured_bwd<K, IsMatrix>,
                     K == CallableTransformKind::CholeskyFactorCorr
                         ? cholesky_corr_scratch
                     : kNeedsScratch ? constrain_scratch
                                     : nullptr});
}

// offset_multiplier_constrain is written natively rather than replayed
// because this is the modern non-centering idiom
// (`vector<offset=mu, multiplier=tau>[J] theta`), so mu and sigma are
// usually parameters themselves and it sits on the hot path.
void offset_mult_fwd(KernelCtx& ctx) {
  bound::check_offset_multiplier(ctx.in[1].data, ctx.in[1].len, ctx.in[2].data,
                                 ctx.in[2].len, matrix_rows(ctx));
  bound::offset_multiplier_forward(bound_args(ctx));
}
void offset_mult_bwd(KernelCtx& ctx) {
  bound::offset_multiplier_backward(bound_args(ctx), bound_adjoints(ctx));
}

// offset_multiplier_unconstrain is composed from elementwise ops, so its
// argument checks run as their own op on (offset, multiplier).
void check_offset_multiplier_fwd(KernelCtx& ctx) {
  bound::check_offset_multiplier(ctx.in[0].data, ctx.in[0].len, ctx.in[1].data,
                                 ctx.in[1].len, matrix_rows(ctx));
  ctx.out.data[0] = 0.0;
}

// lub_free's check on (y, lb, ub); either bound may be one value.
void check_lub_free_fwd(KernelCtx& ctx) {
  const Desc& y = ctx.in[0];
  const Desc& lb = ctx.in[1];
  const Desc& ub = ctx.in[2];
  for (int64_t i = 0; i < y.len; ++i)
    stan::math::check_bounded("lub_free", "Bounded variable", y.data[i],
                              lb.data[lb.len == 1 ? 0 : i],
                              ub.data[ub.len == 1 ? 0 : i]);
  ctx.out.data[0] = 0.0;
}

// The structured inverse transforms (`simplex_unconstrain`, ...), via the
// shared span-based structured::unconstrain_span helper. in[0] holds the
// constrained leaves in graph order; idata is
// {kind, in_rows, in_cols, batch, out_rows, out_cols, is_matrix}. Stan Math
// has no rev
// overloads for these, so the pullback differentiates the same templated
// arithmetic on a nested tape, as CmdStan's autodiff does.
structured::Shape free_structured_shape(const KernelCtx& ctx,
                                        CallableTransformKind* kind,
                                        int64_t* in_leaf, int64_t* out_leaf) {
  if (ctx.n_idata < 7 || ctx.idata == nullptr)
    throw std::invalid_argument("OP_FREE_STRUCTURED: incomplete idata");
  *kind = static_cast<CallableTransformKind>(ctx.idata[0]);
  structured::Shape s;
  s.in_rows = ctx.idata[1];
  s.in_cols = ctx.idata[2];
  s.batch = ctx.idata[3];
  s.out_rows = ctx.idata[4];
  s.out_cols = ctx.idata[5];
  s.is_matrix = ctx.idata[6] != 0;
  int64_t exp_rows = 0, exp_cols = 0;
  bool exp_mat = false;
  // An empty batch runs nothing, so a leaf size that Stan Math refuses is
  // allowed there (as Stan Math checks no leaf of an empty array), with an
  // empty unconstrained leaf.
  const bool fits = free_leaf_shape(*kind, s.in_rows, s.in_cols, s.is_matrix,
                                    &exp_rows, &exp_cols, &exp_mat) ||
                    (s.batch == 0 && free_leaf_takes(*kind, s.is_matrix) &&
                     s.in_rows >= 0 && s.in_cols >= 0);
  if (s.out_rows < 0 || s.out_cols < 0 || !fits || s.out_rows != exp_rows ||
      s.out_cols != exp_cols) {
    throw std::invalid_argument("OP_FREE_STRUCTURED: invalid shape");
  }
  structured::free_leaf_widths(*kind, s, in_leaf, out_leaf);
  s.inner_in = *in_leaf;
  const int64_t max_i64 = std::numeric_limits<int64_t>::max();
  if (s.batch < 0 || *in_leaf < 0 || *out_leaf < 0)
    throw std::invalid_argument("OP_FREE_STRUCTURED: span length mismatch");
  if ((*in_leaf > 0 && s.batch > max_i64 / *in_leaf) ||
      (*out_leaf > 0 && s.batch > max_i64 / *out_leaf)) {
    throw std::invalid_argument("OP_FREE_STRUCTURED: span overflow");
  }
  if (ctx.in[0].len < s.batch * *in_leaf || ctx.out.len < s.batch * *out_leaf) {
    throw std::invalid_argument("OP_FREE_STRUCTURED: span length mismatch");
  }
  return s;
}
void free_structured_fwd(KernelCtx& ctx) {
  CallableTransformKind kind{};
  int64_t in_leaf = 0, out_leaf = 0;
  const structured::Shape s =
      free_structured_shape(ctx, &kind, &in_leaf, &out_leaf);
  structured::unconstrain_span(kind, s, ctx.in[0].data, ctx.out.data);
}
void free_structured_bwd(KernelCtx& ctx) {
  if (ctx.in_adj[0].data == nullptr) return;
  using stan::math::var;
  CallableTransformKind kind{};
  int64_t in_leaf = 0, out_leaf = 0;
  const structured::Shape s =
      free_structured_shape(ctx, &kind, &in_leaf, &out_leaf);
  if (ctx.in_adj[0].len < s.batch * in_leaf ||
      ctx.out_adj_vec.len < s.batch * out_leaf) {
    throw std::invalid_argument(
        "OP_FREE_STRUCTURED: adjoint span length mismatch");
  }
  if (s.batch == 0 || out_leaf == 0) return;
  structured::Shape leaf = s;
  leaf.batch = 1;
  for (int64_t b = 0; b < s.batch; ++b) {
    stan::math::nested_rev_autodiff nested;
    std::vector<var> in(static_cast<size_t>(in_leaf));
    for (int64_t i = 0; i < in_leaf; ++i)
      in[static_cast<size_t>(i)] = ctx.in[0].data[b * in_leaf + i];
    std::vector<var> out(static_cast<size_t>(out_leaf));
    structured::unconstrain_span(kind, leaf, in.data(), out.data());
    var seeded = 0.0;
    for (int64_t i = 0; i < out_leaf; ++i)
      seeded +=
          ctx.out_adj_vec.data[b * out_leaf + i] * out[static_cast<size_t>(i)];
    stan::math::grad(seeded.vi_);
    for (int64_t i = 0; i < in_leaf; ++i)
      ctx.in_adj[0].data[b * in_leaf + i] += in[static_cast<size_t>(i)].adj();
  }
}

}  // namespace

bool constant_lub_log_diff(const double* lb, int64_t lb_len, const double* ub,
                           int64_t ub_len, int64_t n,
                           std::vector<double>* log_diff) {
  if (n < 1 || (lb_len != 1 && lb_len != n) || (ub_len != 1 && ub_len != n))
    return false;
  const bound::Bound l(lb, lb_len), u(ub, ub_len);
  const bool varies = l.varies() || u.varies();
  log_diff->clear();
  for (int64_t i = 0; i < (varies ? n : 1); ++i) {
    // Exactly the bounds that the kernel checks without an error and takes
    // the finite path for; NaN fails the comparison.
    if (!std::isfinite(l[i]) || !std::isfinite(u[i]) || !(l[i] < u[i]))
      return false;
    log_diff->push_back(bound::lu_log_diff(l[i], u[i]));
  }
  return true;
}

void register_constrain_kernels() {
  register_kernel(OP_FREE_STRUCTURED,
                  Kernel{free_structured_fwd, free_structured_bwd, nullptr});
  register_kernel(OP_CHECK_OFFSET_MULTIPLIER,
                  Kernel{check_offset_multiplier_fwd, nullptr, nullptr});
  register_kernel(OP_CHECK_LUB_FREE,
                  Kernel{check_lub_free_fwd, nullptr, nullptr});
  register_kernel(OP_CONSTRAIN_OFFSET_MULT,
                  Kernel{offset_mult_fwd, offset_mult_bwd, nullptr});
  register_structured<CallableTransformKind::UnitVector>(
      OP_CONSTRAIN_UNIT_VECTOR);
  register_structured<CallableTransformKind::SumToZero>(
      OP_CONSTRAIN_SUM_TO_ZERO);
  register_structured<CallableTransformKind::SumToZero, true>(
      OP_CONSTRAIN_SUM_TO_ZERO_MAT);
  register_structured<CallableTransformKind::CorrMatrix>(
      OP_CONSTRAIN_CORR_MATRIX);
  register_structured<CallableTransformKind::CovMatrix>(
      OP_CONSTRAIN_COV_MATRIX);
  register_structured<CallableTransformKind::CholeskyFactorCov>(
      OP_CONSTRAIN_CHOL_COV);
  register_kernel(OP_CONSTRAIN_LOWER,
                  Kernel{clower_fwd, clower_bwd, constrain_scratch});
  register_kernel(OP_CONSTRAIN_UPPER,
                  Kernel{cupper_fwd, cupper_bwd, constrain_scratch});
  register_kernel(OP_CONSTRAIN_LU, Kernel{clu_fwd, clu_bwd, constrain_scratch});
  register_structured<CallableTransformKind::CholeskyFactorCorr>(
      OP_CONSTRAIN_CHOL_CORR);
  register_structured<CallableTransformKind::Simplex>(OP_CONSTRAIN_SIMPLEX);
  register_structured<CallableTransformKind::Ordered>(OP_CONSTRAIN_ORDERED);
  register_structured<CallableTransformKind::PositiveOrdered>(
      OP_CONSTRAIN_POS_ORDERED);
  register_structured<CallableTransformKind::StochasticColumn>(
      OP_CONSTRAIN_STOCHASTIC_COLUMN);
  register_structured<CallableTransformKind::StochasticRow>(
      OP_CONSTRAIN_STOCHASTIC_ROW);
}

}  // namespace stanli
