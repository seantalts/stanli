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
#include <stanli/stanlir_model_runner.hpp>
#include <stanli/kernel_call.hpp>
#include <stanli/optable.hpp>
#include <stanli/packet.hpp>
#include <stanli/bound_transform.hpp>
#include <stanli/pairwise_sum.hpp>

#include <stan/math.hpp>

namespace stanli {
namespace {

using bound::element_name;

int64_t matrix_rows(const KernelCtx& ctx) {
  return ctx.n_idata > 0 ? ctx.idata[0] : 0;
}

void check_offset_multiplier(const Desc& mu, const Desc& sigma, int64_t rows) {
  static constexpr const char* function = "offset_multiplier_constrain";
  for (int64_t i = 0; i < mu.len; ++i)
    if (!std::isfinite(mu.data[i]))
      stan::math::check_finite(
          function, element_name("offset", mu.len > 1, i, rows).c_str(),
          mu.data[i]);
  for (int64_t i = 0; i < sigma.len; ++i)
    if (!(std::isfinite(sigma.data[i]) && sigma.data[i] > 0.0))
      stan::math::check_positive_finite(
          function, element_name("multiplier", sigma.len > 1, i, rows).c_str(),
          sigma.data[i]);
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
void clu_fwd(KernelCtx& ctx) { bound::lower_upper_forward(bound_args(ctx)); }
void clu_bwd(KernelCtx& ctx) {
  bound::lower_upper_backward(bound_args(ctx), bound_adjoints(ctx));
}

int64_t constrain_scratch(const Op& op, const Slot* slots) {
  return slots[op.in[0]].len;
}

// Every transform below has the same execution protocol: prim forward, then
// a nested REV replay seeded by constrained-value and jacobian adjoints,
// except simplex and the two ordered kinds, whose pullbacks are closed form.
// idata starts with the outer batch count and one leaf's raw width; keeping
// both explicit makes an empty outer batch a plain zero-iteration loop. The
// kind is compile-time data, so registration still installs direct function
// pointers and adds no dispatch to the execution path.
enum class StructuredKind {
  Simplex,
  Ordered,
  PositiveOrdered,
  CholeskyCorr,
  UnitVector,
  SumToZero,
  StochasticColumn,
  StochasticRow,
  CorrMatrix,
  CovMatrix,
  CholeskyCov
};

template <StructuredKind K, typename Y, typename Lp>
auto apply_structured(Y& y, Lp& lp, const KernelCtx& ctx) {
  if constexpr (K == StructuredKind::Simplex)
    return stan::math::simplex_constrain(y, lp);
  else if constexpr (K == StructuredKind::Ordered)
    return stan::math::ordered_constrain(y, lp);
  else if constexpr (K == StructuredKind::PositiveOrdered)
    return stan::math::positive_ordered_constrain(y, lp);
  else if constexpr (K == StructuredKind::CholeskyCorr)
    return stan::math::cholesky_corr_constrain(y, (int)ctx.idata[2], lp);
  else if constexpr (K == StructuredKind::UnitVector) {
    if constexpr (!std::is_same_v<stan::value_type_t<Y>, double>) {
      return stan::math::unit_vector_constrain(y, lp);
    } else {
      if (values_only(ctx) || (ctx.variant & kUnitVectorChecksNorm))
        return stan::math::unit_vector_constrain(y, lp);
      stan::math::check_nonzero_size("unit_vector", "y", y);
      const double SN = stan::math::dot_self(y);
      lp -= 0.5 * SN;
      return Eigen::VectorXd(y.array() / std::sqrt(SN));
    }
  } else if constexpr (K == StructuredKind::SumToZero)
    // Volume preserving: intentionally leave lp untouched.
    return stan::math::sum_to_zero_constrain(y);
  else if constexpr (K == StructuredKind::StochasticColumn)
    return stan::math::stochastic_column_constrain(y, lp);
  else if constexpr (K == StructuredKind::StochasticRow)
    return stan::math::stochastic_row_constrain(y, lp);
  else if constexpr (K == StructuredKind::CorrMatrix)
    return stan::math::corr_matrix_constrain(y, (Eigen::Index)ctx.idata[2], lp);
  else if constexpr (K == StructuredKind::CovMatrix)
    return stan::math::cov_matrix_constrain(y, (Eigen::Index)ctx.idata[2], lp);
  else
    return stan::math::cholesky_factor_constrain(y, (int)ctx.idata[2],
                                                 (int)ctx.idata[3], lp);
}

template <StructuredKind K>
constexpr bool kMatrixStructured =
    K == StructuredKind::CholeskyCorr || K == StructuredKind::CorrMatrix ||
    K == StructuredKind::CovMatrix || K == StructuredKind::CholeskyCov ||
    K == StructuredKind::StochasticColumn || K == StructuredKind::StochasticRow;

template <StructuredKind K>
constexpr bool kMatrixInput =
    K == StructuredKind::StochasticColumn || K == StructuredKind::StochasticRow;

template <StructuredKind K>
int64_t structured_output_width(const KernelCtx& ctx) {
  if constexpr (kMatrixStructured<K>)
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

template <StructuredKind K>
void structured_fwd(KernelCtx& ctx) {
  const int64_t nb = ctx.idata[0], inner_raw = ctx.idata[1];
  const int64_t inner_con = structured_output_width<K>(ctx);
  double lp = 0.0;
  if constexpr (K == StructuredKind::CholeskyCorr)
    ctx.scratch[0] = values_only(ctx) ? 0.0 : 1.0;
  for (int64_t b = 0; b < nb; ++b) {
    if constexpr (kMatrixInput<K>) {
      const int64_t raw_rows =
          ctx.idata[2] - (K == StructuredKind::StochasticColumn ? 1 : 0);
      const int64_t raw_cols =
          ctx.idata[3] - (K == StructuredKind::StochasticRow ? 1 : 0);
      const Eigen::Map<const Eigen::MatrixXd> y(ctx.in[0].data + b * inner_raw,
                                                raw_rows, raw_cols);
      const auto x = apply_structured<K>(y, lp, ctx);
      for (int64_t i = 0; i < inner_con; ++i)
        ctx.out.data[b * inner_con + i] = x.data()[i];
    } else {
      const Eigen::Map<const Eigen::VectorXd> y(ctx.in[0].data + b * inner_raw,
                                                inner_raw);
      if constexpr (K == StructuredKind::CholeskyCorr) {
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
      if constexpr (K == StructuredKind::CovMatrix) {
        if (!values_only(ctx)) {
          const auto x = cov_matrix_rev_values(y, ctx.idata[2], lp);
          std::copy_n(x.data(), inner_con, ctx.out.data + b * inner_con);
          continue;
        }
      }
      const auto x = apply_structured<K>(y, lp, ctx);
      for (int64_t i = 0; i < inner_con; ++i)
        ctx.out.data[b * inner_con + i] = x.data()[i];
      if constexpr (K == StructuredKind::Ordered) {
        double* exp_x = ctx.scratch + b * inner_raw;
        for (int64_t n = 1; n < inner_raw; ++n) exp_x[n - 1] = std::exp(y(n));
      } else if constexpr (K == StructuredKind::PositiveOrdered) {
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

template <StructuredKind K>
void ordered_bwd_batch(KernelCtx& ctx, int64_t b, int64_t inner_raw,
                       int64_t inner_con) {
  const double* exp_x = ctx.scratch + b * inner_raw;
  const double* seed = ctx.out_adj_vec.data + b * inner_con;
  double* x_adj = ctx.in_adj[0].data + b * inner_raw;
  double rolling = 0.0;
  if constexpr (K == StructuredKind::Ordered) {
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

int64_t cholesky_corr_scratch(const Op& op, const Slot*) {
  return 1 + int64_t(op.idata[0]) * (3 * int64_t(op.idata[1]) + op.idata[2]);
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

template <StructuredKind K>
void structured_bwd(KernelCtx& ctx) {
  if (ctx.in_adj[0].data == nullptr) return;
  const int64_t nb = ctx.idata[0], inner_raw = ctx.idata[1];
  const int64_t inner_con = structured_output_width<K>(ctx);
  if constexpr (K == StructuredKind::Simplex) {
    for (int64_t b = 0; b < nb; ++b)
      simplex_bwd_batch(ctx, b, inner_raw, inner_con);
    return;
  }
  if constexpr (K == StructuredKind::SumToZero) {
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
  if constexpr (K == StructuredKind::Ordered ||
                K == StructuredKind::PositiveOrdered) {
    for (int64_t b = 0; b < nb; ++b)
      ordered_bwd_batch<K>(ctx, b, inner_raw, inner_con);
    return;
  }
  if constexpr (K == StructuredKind::CholeskyCorr) {
    if (ctx.scratch[0] != 0.0) {
      for (int64_t b = 0; b < nb; ++b)
        cholesky_corr_bwd_batch(ctx, b, inner_raw, inner_con);
      return;
    }
  }
  int64_t b_start = 0;
  if constexpr (K == StructuredKind::CovMatrix) {
    for (; b_start < nb; ++b_start)
      if (!cov_matrix_bwd_batch(ctx, b_start, inner_raw, inner_con)) break;
    if (b_start == nb) return;
  }
  if constexpr (K == StructuredKind::CholeskyCov) {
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
    if constexpr (kMatrixInput<K>) {
      const int64_t raw_rows =
          ctx.idata[2] - (K == StructuredKind::StochasticColumn ? 1 : 0);
      const int64_t raw_cols =
          ctx.idata[3] - (K == StructuredKind::StochasticRow ? 1 : 0);
      Eigen::Matrix<var, -1, -1> y(raw_rows, raw_cols);
      for (int64_t i = 0; i < inner_raw; ++i)
        y.data()[i] = ctx.in[0].data[b * inner_raw + i];
      const auto x = apply_structured<K>(y, lp, ctx);
      // Eigen storage is column-major here, matching the old explicit
      // j*rows+i flattening and therefore its dot-product construction order.
      Eigen::Matrix<var, -1, 1> flat(inner_con);
      for (int64_t i = 0; i < inner_con; ++i) flat(i) = x.data()[i];
      var objective = stan::math::dot_product(seed, flat) + ctx.out2_adj * lp;
      stan::math::grad(objective.vi_);
      for (int64_t i = 0; i < inner_raw; ++i)
        ctx.in_adj[0].data[b * inner_raw + i] += y.data()[i].adj();
    } else {
      Eigen::Matrix<var, -1, 1> y(inner_raw);
      for (int64_t i = 0; i < inner_raw; ++i)
        y(i) = ctx.in[0].data[b * inner_raw + i];
      const auto x = apply_structured<K>(y, lp, ctx);
      if constexpr (kMatrixStructured<K>) {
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

template <StructuredKind K>
void register_structured(uint16_t opcode) {
  constexpr bool kNeedsScratch =
      K == StructuredKind::Ordered || K == StructuredKind::PositiveOrdered;
  register_kernel(
      opcode, Kernel{structured_fwd<K>, structured_bwd<K>,
                     K == StructuredKind::CholeskyCorr ? cholesky_corr_scratch
                     : kNeedsScratch                   ? constrain_scratch
                                                       : nullptr});
}

// offset_multiplier_constrain is written natively rather than replayed
// because this is the modern non-centering idiom
// (`vector<offset=mu, multiplier=tau>[J] theta`), so mu and sigma are
// usually parameters themselves and it sits on the hot path.
void offset_mult_fwd(KernelCtx& ctx) {
  check_offset_multiplier(ctx.in[1], ctx.in[2], matrix_rows(ctx));
  bound::offset_multiplier_forward(bound_args(ctx));
}
void offset_mult_bwd(KernelCtx& ctx) {
  bound::offset_multiplier_backward(bound_args(ctx), bound_adjoints(ctx));
}

// sum_to_zero_matrix[N, M] is the two-axis form: (N-1)*(M-1) unconstrained
// in, N x M out with every row AND every column summing to zero. Not the
// vector transform applied per row, and not the same free size. Also
// volume-preserving, so out2 stays 0. idata contains batch, raw width, rows,
// and columns; each element is flattened column-major like the other matrix
// transforms.
void sum_to_zero_mat_fwd(KernelCtx& ctx) {
  const int64_t nb = ctx.idata[0], raw = ctx.idata[1];
  const int64_t R = ctx.idata[2], C = ctx.idata[3], con = R * C;
  for (int64_t b = 0; b < nb; ++b) {
    Eigen::MatrixXd y(R - 1, C - 1);
    for (int64_t j = 0; j < C - 1; ++j)
      for (int64_t i = 0; i < R - 1; ++i)
        y(i, j) = ctx.in[0].data[b * raw + j * (R - 1) + i];
    const Eigen::MatrixXd x = stan::math::sum_to_zero_constrain(y);
    for (int64_t j = 0; j < C; ++j)
      for (int64_t i = 0; i < R; ++i)
        ctx.out.data[b * con + j * R + i] = x(i, j);
  }
  ctx.out2.data[0] = 0.0;
}
void sum_to_zero_mat_bwd(KernelCtx& ctx) {
  if (ctx.in_adj[0].data == nullptr || ctx.idata[1] == 0) return;
  const int64_t nb = ctx.idata[0], raw = ctx.idata[1];
  const int64_t R = ctx.idata[2], C = ctx.idata[3], con = R * C;
  using stan::math::var;
  for (int64_t b = 0; b < nb; ++b) {
    stan::math::nested_rev_autodiff nested;
    Eigen::Matrix<var, -1, -1> y(R - 1, C - 1);
    for (int64_t j = 0; j < C - 1; ++j)
      for (int64_t i = 0; i < R - 1; ++i)
        y(i, j) = ctx.in[0].data[b * raw + j * (R - 1) + i];
    auto x = stan::math::sum_to_zero_constrain(y);
    var seeded = 0.0;
    for (int64_t j = 0; j < C; ++j)
      for (int64_t i = 0; i < R; ++i)
        seeded += ctx.out_adj_vec.data[b * con + j * R + i] * x(i, j);
    stan::math::grad(seeded.vi_);
    for (int64_t j = 0; j < C - 1; ++j)
      for (int64_t i = 0; i < R - 1; ++i)
        ctx.in_adj[0].data[b * raw + j * (R - 1) + i] += y(i, j).adj();
  }
}

// offset_multiplier_unconstrain is composed from elementwise ops, so its
// argument checks run as their own op on (offset, multiplier).
void check_offset_multiplier_fwd(KernelCtx& ctx) {
  check_offset_multiplier(ctx.in[0], ctx.in[1], matrix_rows(ctx));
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

// The structured inverse transforms (`simplex_unconstrain`, ...), with Stan
// Math's *_free functions through the same TransformCall the interpreter
// runs. in[0] holds the constrained leaves in graph order; idata is
// {kind, in_rows, in_cols, batch, out_rows, out_cols}. Stan Math has no rev
// overloads for these, so the pullback differentiates the same templated
// arithmetic on a nested tape, as CmdStan's autodiff does.
TransformCall free_structured_call(const KernelCtx& ctx) {
  TransformCall tr;
  tr.kind = static_cast<CallableTransformKind>(ctx.idata[0]);
  tr.direction = TransformDirection::Unconstrain;
  tr.n_in = 1;
  tr.in_rows = ctx.idata[1];
  tr.in_cols = ctx.idata[2];
  tr.batch = ctx.idata[3];
  tr.out_rows = ctx.idata[4];
  tr.out_cols = ctx.idata[5];
  tr.inner_raw = tr.in_cols ? tr.in_rows * tr.in_cols : tr.in_rows;
  tr.in[0] = 0;
  tr.in_len[0] = (int32_t)ctx.in[0].len;
  tr.out = (int32_t)ctx.in[0].len;
  tr.out_len = (int32_t)ctx.out.len;
  tr.jac = tr.out + tr.out_len;
  return tr;
}
void free_structured_fwd(KernelCtx& ctx) {
  const TransformCall tr = free_structured_call(ctx);
  std::vector<double> reg((size_t)tr.jac + 1, 0.0);
  std::copy(ctx.in[0].data, ctx.in[0].data + ctx.in[0].len, reg.begin());
  run_transform_call(tr, reg.data());
  std::copy(reg.begin() + tr.out, reg.begin() + tr.out + tr.out_len,
            ctx.out.data);
}
void free_structured_bwd(KernelCtx& ctx) {
  if (ctx.in_adj[0].data == nullptr || ctx.out.len == 0) return;
  using stan::math::var;
  const TransformCall tr = free_structured_call(ctx);
  stan::math::nested_rev_autodiff nested;
  std::vector<var> reg((size_t)tr.jac + 1, var(0.0));
  for (int64_t i = 0; i < ctx.in[0].len; ++i)
    reg[(size_t)i] = ctx.in[0].data[i];
  run_transform_call(tr, reg.data());
  var seeded = 0.0;
  for (int32_t i = 0; i < tr.out_len; ++i)
    seeded += ctx.out_adj_vec.data[i] * reg[(size_t)(tr.out + i)];
  stan::math::grad(seeded.vi_);
  for (int64_t i = 0; i < ctx.in[0].len; ++i)
    ctx.in_adj[0].data[i] += reg[(size_t)i].adj();
}

}  // namespace

void register_constrain_kernels() {
  register_kernel(OP_FREE_STRUCTURED,
                  Kernel{free_structured_fwd, free_structured_bwd, nullptr});
  register_kernel(OP_CHECK_OFFSET_MULTIPLIER,
                  Kernel{check_offset_multiplier_fwd, nullptr, nullptr});
  register_kernel(OP_CHECK_LUB_FREE,
                  Kernel{check_lub_free_fwd, nullptr, nullptr});
  register_kernel(OP_CONSTRAIN_OFFSET_MULT,
                  Kernel{offset_mult_fwd, offset_mult_bwd, nullptr});
  register_structured<StructuredKind::UnitVector>(OP_CONSTRAIN_UNIT_VECTOR);
  register_structured<StructuredKind::SumToZero>(OP_CONSTRAIN_SUM_TO_ZERO);
  register_kernel(OP_CONSTRAIN_SUM_TO_ZERO_MAT,
                  Kernel{sum_to_zero_mat_fwd, sum_to_zero_mat_bwd, nullptr});
  register_structured<StructuredKind::CorrMatrix>(OP_CONSTRAIN_CORR_MATRIX);
  register_structured<StructuredKind::CovMatrix>(OP_CONSTRAIN_COV_MATRIX);
  register_structured<StructuredKind::CholeskyCov>(OP_CONSTRAIN_CHOL_COV);
  register_kernel(OP_CONSTRAIN_LOWER,
                  Kernel{clower_fwd, clower_bwd, constrain_scratch});
  register_kernel(OP_CONSTRAIN_UPPER,
                  Kernel{cupper_fwd, cupper_bwd, constrain_scratch});
  register_kernel(OP_CONSTRAIN_LU, Kernel{clu_fwd, clu_bwd, constrain_scratch});
  register_structured<StructuredKind::CholeskyCorr>(OP_CONSTRAIN_CHOL_CORR);
  register_structured<StructuredKind::Simplex>(OP_CONSTRAIN_SIMPLEX);
  register_structured<StructuredKind::Ordered>(OP_CONSTRAIN_ORDERED);
  register_structured<StructuredKind::PositiveOrdered>(
      OP_CONSTRAIN_POS_ORDERED);
  register_structured<StructuredKind::StochasticColumn>(
      OP_CONSTRAIN_STOCHASTIC_COLUMN);
  register_structured<StructuredKind::StochasticRow>(
      OP_CONSTRAIN_STOCHASTIC_ROW);
}

}  // namespace stanli
