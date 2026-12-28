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
#include <stanli/eigen_instances.hpp>  // first: see the header

#include <stanli/bound_transform.hpp>
#include <stanli/math_checks.hpp>
#include <stanli/compile.hpp>
#include <stanli/dense_blas.hpp>
#include <stanli/optable.hpp>
#include <stanli/pairwise_sum.hpp>
#include <stanli/stanlir_model_runner.hpp>
#include <stanli/unconstrain.hpp>

#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/prim/fun/abs.hpp>
#include <stan/math/prim/fun/atanh.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/dot_product.hpp>
#include <stan/math/prim/fun/exp.hpp>
#include <stan/math/prim/fun/fabs.hpp>
#include <stan/math/prim/fun/inv_sqrt.hpp>
#include <stan/math/prim/fun/log.hpp>
#include <stan/math/prim/fun/log1m.hpp>
#include <stan/math/prim/fun/sqrt.hpp>
#include <stan/math/prim/fun/square.hpp>
#include <stan/math/prim/fun/sum.hpp>
#include <stan/math/prim/fun/tanh.hpp>
#include <stan/math/prim/fun/value_of_rec.hpp>
#include <stan/math/prim/functor/apply_scalar_unary.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace stanli {
void chol_bwd_lower(const double* L, const double* G, int64_t n,
                    double* dst_adj, ScratchArena* arena);
namespace {

int64_t matrix_rows(const KernelCtx& ctx) {
  return ctx.n_idata > 0 ? ctx.idata[0] : 0;
}

// The arithmetic is in bound_transform.hpp, which unconstrain.cpp shares.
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

// The pinned cholesky_corr_constrain algorithm with scalar tanh, keeping
// each step's values in `retained` for cholesky_corr_bwd_batch. Writes the
// K x K column-major result straight into `out`.
void cholesky_corr_rev_values(const Eigen::Map<const Eigen::VectorXd>& y, int K,
                              double& lp, double* retained, bool& eligible,
                              double* out, ScratchArena* arena) {
  stanli::checks::check_size_match("cholesky_corr_constrain", "y.size()",
                                   y.size(), "k_choose_2", (K * (K - 1)) / 2);
  ScratchMark scratch(arena);
  double* z = scratch.arena()->alloc<double>(static_cast<size_t>(y.size()));
  double* prefixes = retained + y.size();
  double* roots = prefixes + y.size();
  double* diagonal = roots + y.size();
  double jacobian = 0.0;
  for (Eigen::Index i = 0; i < y.size(); ++i) {
    z[i] = std::tanh(y(i));
    retained[i] = z[i];
    eligible = eligible && std::isfinite(z[i]) && z[i] * z[i] < 1.0;
    jacobian += stan::math::log1m(stan::math::square(z[i]));
  }
  lp += jacobian;
  if (K == 0) return;
  Eigen::Map<Eigen::MatrixXd> x(out, K, K);
  x.setZero();
  x(0, 0) = 1.0;
  int k = 0;
  for (int i = 1; i < K; ++i) {
    prefixes[k] = 0.0;
    roots[k] = 1.0;
    x(i, 0) = z[k++];
    double sum_sqs = stan::math::square(x(i, 0));
    for (int j = 1; j < i; ++j) {
      lp += 0.5 * stan::math::log1m(sum_sqs);
      prefixes[k] = sum_sqs;
      roots[k] = std::sqrt(1.0 - sum_sqs);
      eligible = eligible && std::isfinite(roots[k]) && roots[k] > 0.0;
      x(i, j) = z[k] * roots[k];
      ++k;
      sum_sqs += stan::math::square(x(i, j));
    }
    x(i, i) = std::sqrt(1.0 - sum_sqs);
    diagonal[i] = x(i, i);
    eligible = eligible && std::isfinite(diagonal[i]) && diagonal[i] > 0.0;
  }
}

// cov_matrix_constrain: L * L' of the lower triangular L that y fills, with
// an Eigen triangular product. Writes the K x K column-major result into `out`.
void cov_matrix_rev_values(const Eigen::Map<const Eigen::VectorXd>& y,
                           Eigen::Index K, double& lp, double* out,
                           ScratchArena* arena) {
  stanli::checks::check_size_match("cov_matrix_constrain", "x.size()", y.size(),
                                   "K + (K choose 2)", (K * (K + 1)) / 2);
  ScratchMark scratch(arena);
  double* l_buf =
      scratch.arena()->alloc_zero<double>(static_cast<size_t>(K * K));
  Eigen::Map<Eigen::MatrixXd> L(l_buf, K, K);
  int i = 0;
  for (Eigen::Index m = 0; m < K; ++m) {
    L.row(m).head(m) = y.segment(i, m);
    i += m;
    L.coeffRef(m, m) = std::exp(y.coeff(i++));
  }
  lp += K * stan::math::LOG_TWO;
  for (Eigen::Index k = 0; k < K; ++k) lp += (K - k + 1) * std::log(L(k, k));
  if (K == 0) return;
  Eigen::Map<Eigen::MatrixXd>(out, K, K).noalias() =
      L.triangularView<Eigen::Lower>() * L.transpose();
}

template <CallableTransformKind K, bool IsMatrix = false>
void structured_fwd(KernelCtx& ctx) {
  const int64_t nb = ctx.idata[0], inner_raw = ctx.idata[1];
  const int64_t inner_con = structured_output_width<K, IsMatrix>(ctx);
  double lp = 0.0;
  if constexpr (K == CallableTransformKind::CholeskyFactorCorr)
    ctx.scratch[0] = 1.0;
  for (int64_t b = 0; b < nb; ++b) {
    const double* y_ptr = ctx.in[0].data + b * inner_raw;
    double* out_ptr = ctx.out.data + b * inner_con;
    if constexpr (structured::kMatrixRaw<K, IsMatrix>) {
      const int64_t raw_rows =
          ctx.idata[2] -
          (K == CallableTransformKind::StochasticColumn || IsMatrix);
      const int64_t raw_cols =
          ctx.idata[3] -
          (K == CallableTransformKind::StochasticRow || IsMatrix);
      if constexpr (K == CallableTransformKind::StochasticColumn) {
        ScratchMark scratch(ctx_scratch(ctx));
        double* tmp = ((reinterpret_cast<uintptr_t>(out_ptr) & 15u) ||
                       ((raw_rows + 1) & 1))
                          ? scratch.arena()->alloc<double>(
                                static_cast<size_t>(raw_rows + 1))
                          : nullptr;
        for (int64_t c = 0; c < raw_cols; ++c)
          constraint_double::simplex_constrain_strided_into(
              y_ptr + c * raw_rows, 1, raw_rows, lp,
              out_ptr + c * (raw_rows + 1), 1, tmp);
      } else if constexpr (K == CallableTransformKind::StochasticRow) {
        ScratchMark scratch(ctx_scratch(ctx));
        double* tmp =
            scratch.arena()->alloc<double>(static_cast<size_t>(raw_cols + 1));
        for (int64_t r = 0; r < raw_rows; ++r)
          constraint_double::simplex_constrain_strided_into(
              y_ptr + r, raw_rows, raw_cols, lp, out_ptr + r, raw_rows, tmp);
      } else if constexpr (K == CallableTransformKind::SumToZero && IsMatrix) {
        ScratchMark scratch(ctx_scratch(ctx));
        double* beta =
            (raw_rows > 0 && raw_cols > 0)
                ? scratch.arena()->alloc<double>(static_cast<size_t>(raw_rows))
                : nullptr;
        constraint_double::sum_to_zero_mat_constrain_into(
            y_ptr, raw_rows, raw_cols, ctx.idata[2], ctx.idata[3], out_ptr,
            beta);
      } else {
        const Eigen::Map<const Eigen::MatrixXd> y(y_ptr, raw_rows, raw_cols);
        const auto x = apply_structured<K, IsMatrix>(y, lp, ctx);
        for (int64_t i = 0; i < inner_con; ++i) out_ptr[i] = x.data()[i];
      }
    } else {
      if constexpr (K == CallableTransformKind::CholeskyFactorCorr) {
        const Eigen::Map<const Eigen::VectorXd> y(y_ptr, inner_raw);
        bool eligible = ctx.scratch[0] != 0.0;
        double* retained = ctx.scratch + 1 + b * (3 * inner_raw + ctx.idata[2]);
        cholesky_corr_rev_values(y, ctx.idata[2], lp, retained, eligible,
                                 out_ptr, ctx_scratch(ctx));
        ctx.scratch[0] = eligible ? 1.0 : 0.0;
      } else if constexpr (K == CallableTransformKind::CovMatrix) {
        const Eigen::Map<const Eigen::VectorXd> y(y_ptr, inner_raw);
        cov_matrix_rev_values(y, ctx.idata[2], lp, out_ptr, ctx_scratch(ctx));
      } else if constexpr (K == CallableTransformKind::Simplex) {
        ScratchMark scratch(ctx_scratch(ctx));
        double* tmp = (reinterpret_cast<uintptr_t>(out_ptr) & 15u)
                          ? scratch.arena()->alloc<double>(
                                static_cast<size_t>(inner_raw + 1))
                          : nullptr;
        constraint_double::simplex_constrain_strided_into(y_ptr, 1, inner_raw,
                                                          lp, out_ptr, 1, tmp);
      } else if constexpr (K == CallableTransformKind::Ordered) {
        double* exp_x =
            values_only(ctx) ? nullptr : ctx.scratch + b * inner_raw;
        constraint_double::ordered_constrain_into<false>(y_ptr, inner_raw, lp,
                                                         out_ptr, exp_x);
      } else if constexpr (K == CallableTransformKind::PositiveOrdered) {
        double* exp_x =
            values_only(ctx) ? nullptr : ctx.scratch + b * inner_raw;
        constraint_double::ordered_constrain_into<true>(y_ptr, inner_raw, lp,
                                                        out_ptr, exp_x);
      } else if constexpr (K == CallableTransformKind::UnitVector) {
        constraint_double::unit_vector_constrain_into(
            y_ptr, inner_raw, lp, out_ptr,
            values_only(ctx) || (ctx.variant & kUnitVectorChecksNorm));
      } else if constexpr (K == CallableTransformKind::SumToZero) {
        constraint_double::sum_to_zero_vec_constrain_into(y_ptr, inner_raw,
                                                          out_ptr);
      } else if constexpr (K == CallableTransformKind::CorrMatrix) {
        const Eigen::Index k_dim = static_cast<Eigen::Index>(ctx.idata[2]);
        const size_t work_n =
            k_dim >= 2 ? static_cast<size_t>((k_dim * (k_dim - 1)) / 2 +
                                             (k_dim - 1) + k_dim * k_dim)
                       : 0;
        ScratchMark scratch(ctx_scratch(ctx));
        double* work =
            work_n > 0 ? scratch.arena()->alloc<double>(work_n) : nullptr;
        constraint_double::corr_matrix_constrain_into(y_ptr, inner_raw, k_dim,
                                                      &lp, out_ptr, work);
      } else if constexpr (K == CallableTransformKind::CholeskyFactorCov) {
        constraint_double::cholesky_factor_cov_constrain_into(
            y_ptr, inner_raw, ctx.idata[2], ctx.idata[3], lp, out_ptr);
      } else {
        const Eigen::Map<const Eigen::VectorXd> y(y_ptr, inner_raw);
        const auto x = apply_structured<K>(y, lp, ctx);
        for (int64_t i = 0; i < inner_con; ++i) out_ptr[i] = x.data()[i];
      }
    }
  }
  ctx.out2.data[0] = lp;
}

// rev/constraint/sum_to_zero_constrain.hpp's
// internal::sum_to_zero_vector_backprop: y_adj[i * stride] for i < n, from
// the n + 1 adjoints of the constrained vector.
template <typename ZAdj>
void sum_to_zero_vector_backprop(double* y_adj, int64_t stride, int64_t n,
                                 const ZAdj& z_adj) {
  double sum_u_adj = 0.0;
  for (int64_t i = 0; i < n; ++i) {
    const double m = static_cast<double>(i + 1);
    sum_u_adj += z_adj(i);
    const double v_adj = -z_adj(i + 1) * m;
    y_adj[i * stride] += (v_adj + sum_u_adj) / std::sqrt(m * (m + 1));
  }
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
  sum_to_zero_vector_backprop(y_adj, 1, inner_raw, [&](int64_t i) {
    return -res[i] * c + (res[i] * seed[i] + ctx.out2_adj);
  });
}

template <CallableTransformKind K>
void ordered_bwd_batch(KernelCtx& ctx, int64_t b, int64_t inner_raw,
                       int64_t inner_con) {
  const bool is_ordered = K == CallableTransformKind::Ordered;
  const double* exp_x = ctx.scratch + b * inner_raw;
  const double* seed = ctx.out_adj_vec.data + b * inner_con;
  double* x_adj = ctx.in_adj[0].data + b * inner_raw;
  double rolling = 0.0;
  for (int64_t n = inner_raw - 1; n >= (is_ordered ? 1 : 0); --n) {
    rolling += seed[n];
    if (rolling != 0.0) x_adj[n] += exp_x[is_ordered ? n - 1 : n] * rolling;
    x_adj[n] += ctx.out2_adj;
  }
  if constexpr (is_ordered) {
    if (inner_raw > 0) x_adj[0] += rolling + seed[0];
  }
}

// The reverse pass of rev unit_vector_constrain(y, lp), which runs the
// unit_vector callback first and dot_self for the Jacobian after it, so the
// reverse sweep takes dot_self's term first. r is Eigen's norm() of the
// values, as the callback computes it, not the forward's sqrt(dot_self).
void unit_vector_bwd_batch(KernelCtx& ctx, int64_t b, int64_t n) {
  const double* y = ctx.in[0].data + b * n;
  const double* seed = ctx.out_adj_vec.data + b * n;
  double* y_adj = ctx.in_adj[0].data + b * n;
  const double lp_adj = 0.0 + ctx.out2_adj;
  // lp -= 0.5 * dot_self(y)
  const double half_adj = 0.0 - lp_adj;
  const double dot_self_adj = 0.0 + half_adj * 0.5;
  ScratchMark scratch(ctx_scratch(ctx));
  double* adj = scratch.arena()->alloc<double>(static_cast<size_t>(n));
  for (int64_t i = 0; i < n; ++i) adj[i] = 0.0 + 2.0 * dot_self_adj * y[i];
  const double r = Eigen::Map<const Eigen::VectorXd>(y, n).norm();
  // The tape reads res.adj() through a view that Eigen cannot vectorize, so
  // this sum runs in order.
  double dot = y[0] * (0.0 + seed[0]);
  for (int64_t i = 1; i < n; ++i) dot += y[i] * (0.0 + seed[i]);
  const double scale = dot / (r * r * r);
  for (int64_t i = 0; i < n; ++i) {
    adj[i] += (0.0 + seed[i]) / r - y[i] * scale;
    y_adj[i] += adj[i];
  }
}

// rev stochastic_column_constrain(y, lp) and stochastic_row_constrain(y, lp):
// a softmax pullback for each column (row), then the sum_to_zero one. x_adj
// and x_val are read through views, so the dot product runs in order.
template <bool Column>
void stochastic_bwd_batch(KernelCtx& ctx, int64_t b, int64_t inner_raw,
                          int64_t inner_con) {
  const int64_t rows = ctx.idata[2], cols = ctx.idata[3];
  const double* x = ctx.out.data + b * inner_con;
  const double* seed = ctx.out_adj_vec.data + b * inner_con;
  double* y_adj = ctx.in_adj[0].data + b * inner_raw;
  const double lp_adj = 0.0 + ctx.out2_adj;
  const int64_t groups = Column ? cols : rows;
  const int64_t width = Column ? rows : cols;
  // Element k of group g in the constrained and the raw matrix.
  const auto at = [&](int64_t g, int64_t k) {
    return Column ? g * rows + k : k * rows + g;
  };
  const auto raw_at = [&](int64_t g, int64_t k) {
    return Column ? g * (rows - 1) + k : k * rows + g;
  };
  ScratchMark scratch(ctx_scratch(ctx));
  double* pre = scratch.arena()->alloc<double>(static_cast<size_t>(width));
  double* adj = scratch.arena()->alloc<double>(static_cast<size_t>(width - 1));
  for (int64_t g = 0; g < groups; ++g) {
    double dot = (0.0 + seed[at(g, 0)]) * x[at(g, 0)];
    for (int64_t k = 1; k < width; ++k)
      dot += (0.0 + seed[at(g, k)]) * x[at(g, k)];
    const double scale = dot + lp_adj * (double)width;
    for (int64_t k = 0; k < width; ++k)
      pre[k] = -x[at(g, k)] * scale +
               (x[at(g, k)] * (0.0 + seed[at(g, k)]) + lp_adj);
    std::fill_n(adj, width - 1, 0.0);
    sum_to_zero_vector_backprop(adj, 1, width - 1,
                                [&](int64_t i) { return pre[i]; });
    for (int64_t k = 0; k + 1 < width; ++k) y_adj[raw_at(g, k)] += adj[k];
  }
}

// The reverse callback of rev sum_to_zero_constrain(matrix).
void sum_to_zero_matrix_bwd_batch(KernelCtx& ctx, int64_t b, int64_t inner_raw,
                                  int64_t inner_con) {
  const int64_t rows = ctx.idata[2];
  const int64_t nf = rows - 1, mf = ctx.idata[3] - 1;
  const double* seed = ctx.out_adj_vec.data + b * inner_con;
  double* x_adj = ctx.in_adj[0].data + b * inner_raw;
  const auto z_adj = [&](int64_t i, int64_t j) {
    return 0.0 + seed[j * rows + i];
  };
  ScratchMark scratch(ctx_scratch(ctx));
  double* d_beta = scratch.arena()->alloc_zero<double>(static_cast<size_t>(nf));
  for (int64_t j = 0; j < mf; ++j) {
    const double a_j = stan::math::inv_sqrt((j + 1.0) * (j + 2.0));
    const double b_j = (j + 1.0) * a_j;
    double d_ax = 0.0;
    for (int64_t i = 0; i < nf; ++i) {
      const double a_i = stan::math::inv_sqrt((i + 1.0) * (i + 2.0));
      const double b_i = (i + 1.0) * a_i;
      const double dY =
          z_adj(i, j) - z_adj(nf, j) + z_adj(nf, mf) - z_adj(i, mf);
      const double dI_from_beta = a_j * d_beta[i];
      d_beta[i] += -dY;
      const double dI_from_alpha = b_j * dY;
      const double dI = dI_from_alpha + dI_from_beta;
      x_adj[j * nf + i] += 0.0 + (b_i * dI + a_i * d_ax);
      d_ax -= dI;
    }
  }
}

// Reverse callback of rev multiply_lower_tri_self_transpose: (G' + G) * L.
Eigen::Map<Eigen::MatrixXd> lower_tri_self_transpose_bwd(
    ScratchArena* arena, const Eigen::Map<Eigen::MatrixXd>& L,
    const double* seed, int64_t K) {
  const size_t cells = static_cast<size_t>(K * K);
  Eigen::Map<Eigen::MatrixXd> res_adj(arena->alloc<double>(cells), K, K);
  for (size_t i = 0; i < cells; ++i) res_adj.data()[i] = 0.0 + seed[i];
  Eigen::Map<Eigen::MatrixXd> sym(arena->alloc<double>(cells), K, K);
  sym.noalias() = res_adj.transpose() + res_adj;
  Eigen::Map<Eigen::MatrixXd> L_adj(arena->alloc<double>(cells), K, K);
  L_adj.noalias() = sym * L.triangularView<Eigen::Lower>();
  return L_adj;
}

// The reverse pass of prim corr_matrix_constrain(x, K, lp) over scalar
// vars: corr_constrain (tanh, and lp += sum(log1m(square(z)))), then
// read_corr_L's Jacobian term, then read_corr_L itself, then the reverse
// callback of rev multiply_lower_tri_self_transpose. Each step below
// undoes one of those in reverse order, with the arithmetic of the scalar
// var operator that the forward used.
void corr_matrix_bwd_batch(KernelCtx& ctx, int64_t b, int64_t raw,
                           int64_t inner_con) {
  const int64_t K = ctx.idata[2];
  const double* y = ctx.in[0].data + b * raw;
  const double* seed = ctx.out_adj_vec.data + b * inner_con;
  const double lp_adj = 0.0 + ctx.out2_adj;
  ScratchMark scratch(ctx_scratch(ctx));
  ScratchArena* arena = scratch.arena();
  double* z = arena->alloc<double>(static_cast<size_t>(raw));
  double* z_adj = arena->alloc_zero<double>(static_cast<size_t>(raw));
  for (int64_t i = 0; i < raw; ++i) z[i] = std::tanh(y[i]);

  // read_corr_L(CPCs, K) forward, keeping the values that the reverse pass
  // reads. acc has K - 1 entries; iteration i (1 <= i <= K - 2) multiplies
  // entries i..K-2 by 1 - temp^2 after reading their square roots.
  const int64_t cells = K * K;
  Eigen::Map<Eigen::MatrixXd> L(
      arena->alloc_zero<double>(static_cast<size_t>(cells)), K, K);
  L(0, 0) = 1.0;
  double* acc = arena->alloc<double>(static_cast<size_t>(K - 1));
  for (int64_t e = 0; e < K - 1; ++e) {
    L(e + 1, 0) = z[e];
    acc[e] = 1.0 - z[e] * z[e];
  }
  // Per iteration i and tail entry t: acc before the update, sqrt of it and
  // the factor 1 - temp^2.
  double* acc_before = arena->alloc<double>(static_cast<size_t>(cells));
  double* root = arena->alloc<double>(static_cast<size_t>(cells));
  double* factor = arena->alloc<double>(static_cast<size_t>(cells));
  int64_t* first = arena->alloc_zero<int64_t>(static_cast<size_t>(K));
  int64_t position = 0, pull = K - 1;
  for (int64_t i = 1; i < K - 1; ++i) {
    position += pull;
    --pull;
    first[i] = position;
    L(i, i) = std::sqrt(acc[i - 1]);
    for (int64_t t = 0; t < pull; ++t) {
      const int64_t e = i + t, cell = i * K + t;
      const double temp = z[position + t];
      acc_before[cell] = acc[e];
      root[cell] = std::sqrt(acc[e]);
      L(i + 1 + t, i) = temp * root[cell];
    }
    for (int64_t t = 0; t < pull; ++t) {
      const int64_t e = i + t, cell = i * K + t;
      const double temp = z[position + t];
      factor[cell] = 1.0 - temp * temp;
      acc[e] = acc[e] * factor[cell];
    }
  }
  L(K - 1, K - 1) = std::sqrt(acc[K - 2]);

  Eigen::Map<Eigen::MatrixXd> L_adj =
      lower_tri_self_transpose_bwd(arena, L, seed, K);
  for (int64_t e = 0; e < K - 1; ++e) z_adj[e] += L_adj(e + 1, 0);

  // read_corr_L(CPCs, K), reversed. acc_adj holds the adjoint of the latest
  // var of each acc entry.
  double* acc_adj = arena->alloc_zero<double>(static_cast<size_t>(K - 1));
  const auto sqrt_reverse = [](double& target, double value, double adj) {
    if (value != 0.0) target += adj / (2.0 * value);
  };
  sqrt_reverse(acc_adj[K - 2], L(K - 1, K - 1), 0.0 + L_adj(K - 1, K - 1));
  for (int64_t i = K - 2; i >= 1; --i) {
    const int64_t n = K - 1 - i;
    const int64_t pos = first[i];
    // acc.tail(n) *= 1 - temp.square()
    for (int64_t t = n - 1; t >= 0; --t) {
      const int64_t e = i + t, cell = i * K + t;
      const double m_adj = acc_adj[e];
      const double d_adj = 0.0 + acc_before[cell] * m_adj;
      acc_adj[e] = 0.0 + factor[cell] * m_adj;
      const double sq_adj = 0.0 - d_adj;
      const double temp = z[pos + t];
      z_adj[pos + t] += temp * sq_adj;
      z_adj[pos + t] += temp * sq_adj;
    }
    // L.col(i).tail(n) = temp * acc.tail(n).sqrt()
    for (int64_t t = n - 1; t >= 0; --t) {
      const int64_t e = i + t, cell = i * K + t;
      const double l_adj = 0.0 + L_adj(i + 1 + t, i);
      z_adj[pos + t] += root[cell] * l_adj;
      const double root_adj = 0.0 + z[pos + t] * l_adj;
      sqrt_reverse(acc_adj[e], root[cell], root_adj);
    }
    // L(i, i) = sqrt(acc(i - 1))
    sqrt_reverse(acc_adj[i - 1], L(i, i), 0.0 + L_adj(i, i));
  }
  // acc.tail(K - 1) = 1 - temp.square()
  for (int64_t e = K - 2; e >= 0; --e) {
    const double sq_adj = 0.0 - acc_adj[e];
    z_adj[e] += z[e] * sq_adj;
    z_adj[e] += z[e] * sq_adj;
  }

  // read_corr_L's Jacobian: log_prob += 0.5 * sum over all but the last CPC
  // of (K - k - 1) * log1m(square(CPC)).
  const auto add_log1m_sq = [&](int64_t p, double log_adj) {
    const double sq_adj = 0.0 + log_adj / (z[p] * z[p] - 1.0);
    z_adj[p] += sq_adj * 2.0 * z[p];
  };
  if (K > 2) {
    const double acc_lp_adj = 0.0 + (0.0 + lp_adj) * 0.5;
    int64_t pos = raw - 2;
    for (int64_t k = K - 2; k >= 1; --k) {
      for (int64_t i = K; i >= k + 1; --i, --pos) {
        const int64_t f = K - k - 1;
        const double term_adj = 0.0 + acc_lp_adj;
        add_log1m_sq(pos, f == 1 ? term_adj : 0.0 + term_adj * (double)f);
      }
    }
  }

  // corr_constrain: lp += sum(log1m(square(tanh(y)))), then tanh.
  double* y_adj = ctx.in_adj[0].data + b * raw;
  const double log_adj = 0.0 + (0.0 + lp_adj);
  for (int64_t i = raw - 1; i >= 0; --i) add_log1m_sq(i, log_adj);
  for (int64_t i = raw - 1; i >= 0; --i) {
    const double c = std::cosh(y[i]);
    y_adj[i] += 0.0 + z_adj[i] / (c * c);
  }
}

// Reverse the pinned scalar-var primitive sequence, retaining each prefix
// instead of reconstructing it from rounded output squares. A square root
// of zero passes no adjoint back, as rev sqrt skips it.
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
  const auto sqrt_adj = [](double value, double adj) {
    return value != 0.0 ? 0.0 + adj / (2.0 * value) : 0.0;
  };
  int64_t k = raw;
  for (int i = size - 1; i > 0; --i) {
    const double diagonal_adj = 0.0 + seed[i * size + i];
    const double difference_adj = sqrt_adj(diagonal[i], diagonal_adj);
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
      const double difference_adj = sqrt_adj(root[k], root_adj);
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

// The reverse pass of prim cov_matrix_constrain(x, K, lp) over scalar vars:
// the callback of rev multiply_lower_tri_self_transpose, then the Jacobian
// terms (K - k + 1) * log(L(k, k)), then exp of the diagonal.
void cov_matrix_bwd_batch(KernelCtx& ctx, int64_t b, int64_t inner_raw,
                          int64_t inner_con) {
  const int64_t K = ctx.idata[2];
  const int64_t cells = K * K;
  const double* y = ctx.in[0].data + b * inner_raw;
  ScratchMark scratch(ctx_scratch(ctx));
  ScratchArena* arena = scratch.arena();
  Eigen::Map<Eigen::MatrixXd> L(
      arena->alloc_zero<double>(static_cast<size_t>(cells)), K, K);
  int64_t idx = 0;
  for (int64_t m = 0; m < K; ++m) {
    for (int64_t j = 0; j < m; ++j) L(m, j) = y[idx++];
    L(m, m) = std::exp(y[idx++]);
  }
  Eigen::Map<Eigen::MatrixXd> L_adj = lower_tri_self_transpose_bwd(
      arena, L, ctx.out_adj_vec.data + b * inner_con, K);
  const double lp_adj = 0.0 + ctx.out2_adj;
  double* y_adj = ctx.in_adj[0].data + b * inner_raw;
  idx = 0;
  for (int64_t m = 0; m < K; ++m) {
    for (int64_t j = 0; j < m; ++j) y_adj[idx++] += 0.0 + L_adj(m, j);
    const double log_adj = 0.0 + lp_adj * (double)(K - m + 1);
    const double diag_adj = 0.0 + L_adj(m, m) + log_adj / L(m, m);
    y_adj[idx++] += 0.0 + diag_adj * L(m, m);
  }
}

// The reverse pass of prim cholesky_factor_constrain(x, M, N, lp) over
// scalar vars: exp of each diagonal entry, then lp += that raw entry.
void cholesky_cov_bwd_batch(KernelCtx& ctx, int64_t b, int64_t inner_raw,
                            int64_t inner_con) {
  const int64_t M = ctx.idata[2], N = ctx.idata[3];
  const double* out = ctx.out.data + b * inner_con;
  const double* G = ctx.out_adj_vec.data + b * inner_con;
  const double lp_adj = 0.0 + ctx.out2_adj;
  double* y_adj = ctx.in_adj[0].data + b * inner_raw;
  int64_t idx = 0;
  for (int64_t m = 0; m < N; ++m) {
    for (int64_t j = 0; j < m; ++j) y_adj[idx++] += 0.0 + G[j * M + m];
    double x_adj = 0.0 + (0.0 + G[m * M + m]) * out[m * M + m];
    x_adj += lp_adj;
    y_adj[idx++] += x_adj;
  }
  for (int64_t m = N; m < M; ++m)
    for (int64_t j = 0; j < N; ++j) y_adj[idx++] += 0.0 + G[j * M + m];
}

template <CallableTransformKind K, bool IsMatrix = false>
void structured_bwd(KernelCtx& ctx) {
  if (ctx.in_adj[0].data == nullptr || ctx.idata[1] == 0) return;
  const int64_t nb = ctx.idata[0], inner_raw = ctx.idata[1];
  const int64_t inner_con = structured_output_width<K, IsMatrix>(ctx);
  for (int64_t b = 0; b < nb; ++b) {
    if constexpr (K == CallableTransformKind::Simplex) {
      simplex_bwd_batch(ctx, b, inner_raw, inner_con);
    } else if constexpr (K == CallableTransformKind::SumToZero && !IsMatrix) {
      // Volume preserving: the Jacobian term has no adjoint.
      ScratchMark scratch(ctx_scratch(ctx));
      double* z_adj =
          scratch.arena()->alloc<double>(static_cast<size_t>(inner_con));
      for (int64_t i = 0; i < inner_con; ++i)
        z_adj[i] = 0.0 + ctx.out_adj_vec.data[b * inner_con + i];
      sum_to_zero_vector_backprop(ctx.in_adj[0].data + b * inner_raw, 1,
                                  inner_raw,
                                  [&](int64_t i) { return z_adj[i]; });
    } else if constexpr (K == CallableTransformKind::SumToZero) {
      sum_to_zero_matrix_bwd_batch(ctx, b, inner_raw, inner_con);
    } else if constexpr (K == CallableTransformKind::Ordered ||
                         K == CallableTransformKind::PositiveOrdered) {
      ordered_bwd_batch<K>(ctx, b, inner_raw, inner_con);
    } else if constexpr (K == CallableTransformKind::UnitVector) {
      unit_vector_bwd_batch(ctx, b, inner_raw);
    } else if constexpr (K == CallableTransformKind::StochasticColumn ||
                         K == CallableTransformKind::StochasticRow) {
      stochastic_bwd_batch<K == CallableTransformKind::StochasticColumn>(
          ctx, b, inner_raw, inner_con);
    } else if constexpr (K == CallableTransformKind::CorrMatrix) {
      corr_matrix_bwd_batch(ctx, b, inner_raw, inner_con);
    } else if constexpr (K == CallableTransformKind::CovMatrix) {
      cov_matrix_bwd_batch(ctx, b, inner_raw, inner_con);
    } else if constexpr (K == CallableTransformKind::CholeskyFactorCorr) {
      cholesky_corr_bwd_batch(ctx, b, inner_raw, inner_con);
    } else {
      cholesky_cov_bwd_batch(ctx, b, inner_raw, inner_con);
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
    stanli::checks::check_bounded("lub_free", "Bounded variable", y.data[i],
                                  lb.data[lb.len == 1 ? 0 : i],
                                  ub.data[ub.len == 1 ? 0 : i]);
  ctx.out.data[0] = 0.0;
}

// The structured inverse transforms (`simplex_unconstrain`, ...), via the
// shared span-based structured::unconstrain_span helper. in[0] holds the
// constrained leaves in graph order; idata is
// {kind, in_rows, in_cols, batch, out_rows, out_cols, is_matrix}. The pullback
// mirrors Stan Math's prim *_free templates in plain double arithmetic.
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
void simplex_free_bwd_strided(const double* x, int64_t x_stride,
                              const double* seed, int64_t seed_stride,
                              int64_t K, double* x_adj, ScratchArena* arena) {
  const int64_t Km1 = K - 1;
  ScratchMark scratch(arena);
  double* local = scratch.arena()->alloc_zero<double>(static_cast<size_t>(K));
  double cumsum_adj = 0.0;
  for (int64_t i = Km1 - 1; i >= 0; --i) {
    const double n = static_cast<double>(i + 1);
    const double denom = std::sqrt(n * (n + 1.0));
    const double num_adj = (0.0 + seed[i * seed_stride]) / denom;
    cumsum_adj += num_adj;
    const double prod_adj = 0.0 - num_adj;
    const double log_next_adj = 0.0 + prod_adj * n;
    local[i + 1] += log_next_adj / x[(i + 1) * x_stride];
    const double log_i_adj = 0.0 + cumsum_adj;
    local[i] += log_i_adj / x[i * x_stride];
  }
  for (int64_t i = 0; i < K; ++i) x_adj[i * x_stride] += local[i];
}

void sum_to_zero_vec_free_bwd(const double* z, const double* seed, int64_t N,
                              double* z_adj, ScratchArena* arena) {
  if (N <= 0) return;
  ScratchMark scratch(arena);
  double* ya = scratch.arena()->alloc<double>(static_cast<size_t>(N));
  for (int64_t i = 0; i < N; ++i) ya[i] = 0.0 + seed[i];
  double sum_w_adj = 0.0;
  for (int64_t i = 0; i <= N - 2; ++i) {
    const double n = static_cast<double>(i + 1);
    const double a = (0.0 + ya[i]) / n;
    const double diff_adj = 0.0 + a * std::sqrt(n * (n + 1.0));
    sum_w_adj += diff_adj;
    z_adj[i + 1] -= diff_adj;
    const double w_adj = 0.0 + sum_w_adj;
    ya[i + 1] += w_adj / std::sqrt((n + 1.0) * (n + 2.0));
  }
  const double nd = static_cast<double>(N);
  const double a_last = (0.0 + ya[N - 1]) / nd;
  const double num_last = 0.0 + a_last * std::sqrt(nd * (nd + 1.0));
  z_adj[N] -= num_last;
}

void sum_to_zero_mat_free_bwd(const double* seed, int64_t rows, int64_t cols,
                              double* z_adj, ScratchArena* arena) {
  const int64_t N = rows - 1, M = cols - 1;
  if (N <= 0 || M <= 0) return;
  ScratchMark scratch(arena);
  double* beta_adj =
      scratch.arena()->alloc_zero<double>(static_cast<size_t>(N));
  for (int64_t j = 0; j < M; ++j) {
    const double a_j = stan::math::inv_sqrt((j + 1.0) * (j + 2.0));
    const double b_j = (j + 1.0) * a_j;
    double ax_adj = 0.0;
    for (int64_t i = 0; i < N; ++i) {
      const double a_i = stan::math::inv_sqrt((i + 1.0) * (i + 2.0));
      const double b_i = (i + 1.0) * a_i;
      double x_adj = 0.0 + seed[j * N + i];
      x_adj += ax_adj * a_i;
      const double b_term_adj = 0.0 + beta_adj[i] * a_j;
      x_adj += b_term_adj * b_i;
      ax_adj -= b_term_adj;
      const double apb_adj = 0.0 + x_adj / (b_j * b_i);
      ax_adj += apb_adj * b_j;
      beta_adj[i] += apb_adj;
      z_adj[j * rows + i] += apb_adj;
    }
  }
}

void cholesky_corr_free_bwd(const double* x, const double* seed, int64_t K,
                            double* x_adj, ScratchArena* arena) {
  const int64_t raw = K * (K - 1) / 2;
  if (raw == 0) return;
  ScratchMark scratch(arena);
  double* root = scratch.arena()->alloc_zero<double>(static_cast<size_t>(raw));
  double* u = scratch.arena()->alloc_zero<double>(static_cast<size_t>(raw));
  int64_t k = 0;
  for (int64_t i = 1; i < K; ++i) {
    const double x_i0 = x[0 * K + i];
    u[k++] = x_i0;
    double sum_sqs = x_i0 * x_i0;
    for (int64_t j = 1; j < i; ++j) {
      const double r = std::sqrt(1.0 - sum_sqs);
      const double x_ij = x[j * K + i];
      root[k] = r;
      u[k] = x_ij / r;
      ++k;
      sum_sqs += x_ij * x_ij;
    }
  }
  k = raw;
  for (int64_t i = K - 1; i >= 1; --i) {
    double sum_adj = 0.0;
    for (int64_t j = i - 1; j >= 1; --j) {
      --k;
      const double x_ij = x[j * K + i];
      const double r = root[k];
      const double uk = u[k];
      const double sq_adj = 0.0 + sum_adj;
      double prev_sum_adj = 0.0 + sum_adj;
      double x_ij_adj = sq_adj * 2.0 * x_ij;
      const double u_adj = (0.0 + seed[k]) / (1.0 - uk * uk);
      x_ij_adj += u_adj / r;
      const double r_adj = 0.0 - (u_adj * x_ij) / (r * r);
      if (r != 0.0) {
        const double diff_adj = 0.0 + r_adj / (2.0 * r);
        prev_sum_adj -= diff_adj;
      }
      sum_adj = prev_sum_adj;
      x_adj[j * K + i] += x_ij_adj;
    }
    --k;
    const double x_i0 = x[0 * K + i];
    const double sq_adj = 0.0 + sum_adj;
    double x_i0_adj = (0.0 + seed[k]) / (1.0 - x_i0 * x_i0);
    x_i0_adj += sq_adj * 2.0 * x_i0;
    x_adj[0 * K + i] += x_i0_adj;
  }
}

void cov_matrix_free_bwd(const double* y, const double* seed, int64_t K,
                         double* y_adj, ScratchArena* arena) {
  if (K <= 0) return;
  ScratchMark scratch(arena);
  double* L = scratch.arena()->alloc<double>(static_cast<size_t>(K * K));
  bool all_finite = true;
  for (int64_t j = 0; j < K; ++j) {
    for (int64_t i = 0; i < j; ++i) L[i + j * K] = 0.0;
    for (int64_t i = j; i < K; ++i) {
      L[i + j * K] = y[i + j * K];
      all_finite = all_finite && std::isfinite(L[i + j * K]);
    }
  }
  dense_blas::potrf_lower_or_portable(K, L, K);
  double* G = scratch.arena()->alloc_zero<double>(static_cast<size_t>(K * K));
  int64_t pos = 0;
  for (int64_t m = 0; m < K; ++m) {
    for (int64_t j = 0; j < m; ++j) {
      const double g = 0.0 + seed[pos++];
      G[m + j * K] = g;
      all_finite = all_finite && std::isfinite(g);
    }
    const double d = L[m + m * K];
    const double g = (0.0 + seed[pos++]) / d;
    G[m + m * K] = g;
    all_finite = all_finite && std::isfinite(d) && d > 0.0 && std::isfinite(g);
  }
  if (all_finite) {
    chol_bwd_lower(L, G, K, y_adj, scratch.arena());
    return;
  }
  // Preserve exact non-finite / bad-diagonal seed handling without blocked
  // matrix products turning 0 * inf into NaN.
  double* adjY =
      scratch.arena()->alloc_zero<double>(static_cast<size_t>(K * K));
  for (int64_t i = K - 1; i >= 0; --i) {
    for (int64_t j = i; j >= 0; --j) {
      const double g = G[i + j * K];
      if (g == 0.0) continue;
      double a_ij;
      if (i == j) {
        a_ij = 0.5 * g / L[i + j * K];
      } else {
        a_ij = g / L[j + j * K];
        G[j + j * K] -= g * L[i + j * K] / L[j + j * K];
      }
      adjY[i + j * K] = a_ij;
      for (int64_t k = j - 1; k >= 0; --k) {
        G[i + k * K] -= a_ij * L[j + k * K];
        G[j + k * K] -= a_ij * L[i + k * K];
      }
    }
  }
  for (int64_t i = 0; i < K * K; ++i) y_adj[i] += adjY[i];
}

void corr_matrix_free_bwd(const double* y, const double* seed, int64_t K,
                          double* y_adj, ScratchArena* arena) {
  if (K <= 1) return;
  ScratchMark scratch(arena);
  ScratchArena* a = scratch.arena();
  const size_t ksz = static_cast<size_t>(K);
  const size_t k2sz = static_cast<size_t>(K * K);
  Eigen::Map<const Eigen::MatrixXd> Y(y, K, K);
  Eigen::Map<Eigen::VectorXd> sd(a->alloc<double>(ksz), K);
  sd = Y.diagonal().array().sqrt();
  Eigen::Map<Eigen::VectorXd> inv_sd(a->alloc<double>(ksz), K);
  inv_sd = sd.cwiseInverse();
  Eigen::Map<Eigen::MatrixXd> R(a->alloc<double>(k2sz), K, K);
  R.noalias() = inv_sd.asDiagonal() * Y * inv_sd.asDiagonal();
  R.diagonal().setOnes();
  Eigen::LDLT<Eigen::MatrixXd> ldlt = R.ldlt();
  Eigen::Map<Eigen::MatrixXd> L(a->alloc<double>(k2sz), K, K);
  L = ldlt.matrixL();
  Eigen::Map<Eigen::MatrixXd> U(a->alloc<double>(k2sz), K, K);
  U = L.transpose();
  Eigen::Map<Eigen::VectorXd> D(a->alloc<double>(ksz), K);
  D = ldlt.vectorD();

  // Reverse of factor_U(U, CPCs).
  Eigen::Map<Eigen::MatrixXd> U_bar(a->alloc_zero<double>(k2sz), K, K);
  if (K == 2) {
    const double u01 = U(0, 1);
    U_bar(0, 1) = (0.0 + seed[0]) / (1.0 - u01 * u01);
  } else {
    const int64_t raw = K * (K - 1) / 2;
    const size_t rsz = static_cast<size_t>(raw);
    double* c_raw = a->alloc<double>(rsz);
    double* acc_hist = a->alloc<double>(ksz * ksz);
    double* denom_hist = a->alloc<double>(rsz);
    double* temp_hist = a->alloc<double>(rsz);
    int64_t* pos_hist = a->alloc_zero<int64_t>(ksz);
    int64_t* pull_hist = a->alloc_zero<int64_t>(ksz);

    int64_t pull = K - 1;
    int64_t position = 0;
    double* acc = a->alloc<double>(ksz);
    acc[0] = -0.0;
    for (int64_t j = 0; j < pull; ++j) {
      const double t = U(0, 1 + j);
      c_raw[j] = t;
      acc[1 + j] = 1.0 - t * t;
    }
    for (int64_t i = 1; i < K - 1; ++i) {
      position += pull;
      --pull;
      pos_hist[i] = position;
      pull_hist[i] = pull;
      std::copy_n(acc, K, acc_hist + i * K);
      for (int64_t j = 0; j < pull; ++j) {
        const double d = std::sqrt(acc[i + 1 + j] / acc[i]);
        const double t = U(i, i + 1 + j) / d;
        denom_hist[position + j] = d;
        temp_hist[position + j] = t;
        c_raw[position + j] = t;
        acc[i + 1 + j] *= (1.0 - t * t);
      }
    }

    // CPCs = 0.5 * log((1 + c) / (1 - c)) = atanh(c).
    double* c_bar = a->alloc_zero<double>(rsz);
    for (int64_t p = 0; p < raw; ++p) {
      const double c = c_raw[p];
      c_bar[p] = (0.0 + seed[p]) / (1.0 - c * c);
    }

    double* acc_bar = a->alloc_zero<double>(ksz);
    for (int64_t i = K - 2; i >= 1; --i) {
      const int64_t pos_i = pos_hist[i];
      const int64_t pull_i = pull_hist[i];
      const double* acc_b = acc_hist + i * K;
      double acc_i_bar = 0.0;
      for (int64_t j = 0; j < pull_i; ++j) {
        const int64_t col = i + 1 + j;
        const double t = temp_hist[pos_i + j];
        const double d = denom_hist[pos_i + j];
        const double ab_old = acc_b[col];
        const double a_new_bar = acc_bar[col];
        // acc_new(col) = acc_old(col) * (1 - t^2)
        double t_bar = c_bar[pos_i + j];
        if (a_new_bar != 0.0) {
          t_bar += a_new_bar * ab_old * (-2.0 * t);
          acc_bar[col] = a_new_bar * (1.0 - t * t);
        }
        if (t_bar == 0.0) continue;
        // t = U(i, col) / d
        U_bar(i, col) += t_bar / d;
        const double d_bar = -t_bar * U(i, col) / (d * d);
        // d = sqrt(acc_old(col) / acc_old(i))
        if (d != 0.0) {
          const double q_bar = d_bar / (2.0 * d);
          const double ai = acc_b[i];
          acc_bar[col] += q_bar / ai;
          acc_i_bar -= q_bar * ab_old / (ai * ai);
        }
      }
      acc_bar[i] += acc_i_bar;
    }
    for (int64_t j = 0; j < K - 1; ++j) {
      const double t = U(0, 1 + j);
      double t_bar = c_bar[j];
      if (acc_bar[1 + j] != 0.0) t_bar += acc_bar[1 + j] * (-2.0 * t);
      U_bar(0, 1 + j) += t_bar;
    }
  }

  // Exact elementwise reverse of P R P^T = L D L^T (skipping zero adjoints
  // so non-finite seeds do not contaminate unrelated entries).
  Eigen::Map<Eigen::MatrixXd> L_bar(a->alloc<double>(k2sz), K, K);
  L_bar = U_bar.transpose();
  Eigen::Map<Eigen::VectorXd> D_bar(a->alloc_zero<double>(ksz), K);
  Eigen::Map<Eigen::MatrixXd> S_bar(a->alloc_zero<double>(k2sz), K, K);
  for (int64_t k = K - 1; k >= 0; --k) {
    for (int64_t i = K - 1; i > k; --i) {
      const double lk = L_bar(i, k);
      if (lk == 0.0) continue;
      const double g = lk / D(k);
      S_bar(i, k) += g;
      D_bar(k) -= g * L(i, k);
      for (int64_t j = 0; j < k; ++j) {
        L_bar(i, j) -= g * L(k, j) * D(j);
        L_bar(k, j) -= g * L(i, j) * D(j);
        D_bar(j) -= g * L(i, j) * L(k, j);
      }
    }
    const double dk = D_bar(k);
    if (dk == 0.0) continue;
    S_bar(k, k) += dk;
    for (int64_t j = 0; j < k; ++j) {
      L_bar(k, j) -= 2.0 * dk * L(k, j) * D(j);
      D_bar(j) -= dk * L(k, j) * L(k, j);
    }
  }
  // Symmetrize lower triangle of S_bar before permuting back to R_bar.
  for (int64_t j = 0; j < K; ++j)
    for (int64_t i = j + 1; i < K; ++i) S_bar(j, i) = S_bar(i, j) * 0.5;
  for (int64_t j = 0; j < K; ++j)
    for (int64_t i = j + 1; i < K; ++i) S_bar(i, j) = S_bar(j, i);
  Eigen::Map<Eigen::MatrixXd> R_tmp(a->alloc<double>(k2sz), K, K);
  R_tmp.noalias() = ldlt.transpositionsP().transpose() * S_bar;
  Eigen::Map<Eigen::MatrixXd> R_bar(a->alloc<double>(k2sz), K, K);
  R_bar.noalias() = R_tmp * ldlt.transpositionsP();

  // R.diagonal().setOnes() zeroes the diagonal; LDLT reads only Lower(R).
  Eigen::Map<Eigen::VectorXd> inv_sd_bar(a->alloc_zero<double>(ksz), K);
  for (int64_t j = 0; j < K; ++j) {
    for (int64_t i = j + 1; i < K; ++i) {
      const double g = 2.0 * R_bar(i, j);
      if (g == 0.0) continue;
      y_adj[j * K + i] += g * inv_sd(i) * inv_sd(j);
      inv_sd_bar(i) += g * Y(i, j) * inv_sd(j);
      inv_sd_bar(j) += g * Y(i, j) * inv_sd(i);
    }
  }
  for (int64_t i = 0; i < K; ++i) {
    if (inv_sd_bar(i) != 0.0)
      y_adj[i * K + i] += inv_sd_bar(i) * (-0.5 * inv_sd(i) / Y(i, i));
  }
}

void free_structured_bwd(KernelCtx& ctx) {
  if (ctx.in_adj[0].data == nullptr) return;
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
  ScratchArena* arena = ctx_scratch(ctx);
  ScratchMark scratch(arena);
  for (int64_t b = 0; b < s.batch; ++b) {
    const double* in = ctx.in[0].data + b * in_leaf;
    const double* seed = ctx.out_adj_vec.data + b * out_leaf;
    double* in_adj = ctx.in_adj[0].data + b * in_leaf;
    switch (kind) {
      case CallableTransformKind::Ordered:
      case CallableTransformKind::PositiveOrdered: {
        ScratchMark inner(scratch.arena());
        double* local =
            inner.arena()->alloc_zero<double>(static_cast<size_t>(in_leaf));
        for (int64_t i = in_leaf - 1; i >= 1; --i) {
          const double t = (0.0 + seed[i]) / (in[i] - in[i - 1]);
          local[i] += t;
          local[i - 1] -= t;
        }
        local[0] += kind == CallableTransformKind::Ordered
                        ? (0.0 + seed[0])
                        : (0.0 + seed[0]) / in[0];
        for (int64_t i = 0; i < in_leaf; ++i) in_adj[i] += local[i];
        break;
      }
      case CallableTransformKind::Simplex:
        simplex_free_bwd_strided(in, 1, seed, 1, in_leaf, in_adj,
                                 scratch.arena());
        break;
      case CallableTransformKind::UnitVector:
        for (int64_t i = 0; i < in_leaf; ++i) in_adj[i] += 0.0 + seed[i];
        break;
      case CallableTransformKind::SumToZero:
        if (s.is_matrix)
          sum_to_zero_mat_free_bwd(seed, s.in_rows, s.in_cols, in_adj,
                                   scratch.arena());
        else
          sum_to_zero_vec_free_bwd(in, seed, s.in_rows - 1, in_adj,
                                   scratch.arena());
        break;
      case CallableTransformKind::StochasticColumn: {
        const int64_t R = s.in_rows, C = s.in_cols;
        for (int64_t c = 0; c < C; ++c)
          simplex_free_bwd_strided(in + c * R, 1, seed + c * (R - 1), 1, R,
                                   in_adj + c * R, scratch.arena());
        break;
      }
      case CallableTransformKind::StochasticRow: {
        const int64_t R = s.in_rows, C = s.in_cols;
        for (int64_t r = 0; r < R; ++r)
          simplex_free_bwd_strided(in + r, R, seed + r, R, C, in_adj + r,
                                   scratch.arena());
        break;
      }
      case CallableTransformKind::CholeskyFactorCorr:
        cholesky_corr_free_bwd(in, seed, s.in_rows, in_adj, scratch.arena());
        break;
      case CallableTransformKind::CorrMatrix:
        corr_matrix_free_bwd(in, seed, s.in_rows, in_adj, scratch.arena());
        break;
      case CallableTransformKind::CovMatrix:
        cov_matrix_free_bwd(in, seed, s.in_rows, in_adj, scratch.arena());
        break;
      default: {
        // CholeskyFactorCov: M x N lower-trapezoidal factor.
        const int64_t M = s.in_rows, N = s.in_cols;
        int64_t pos = 0;
        for (int64_t m = 0; m < N; ++m) {
          for (int64_t j = 0; j < m; ++j)
            in_adj[j * M + m] += 0.0 + seed[pos++];
          in_adj[m * M + m] += (0.0 + seed[pos++]) / in[m * M + m];
        }
        for (int64_t m = N; m < M; ++m)
          for (int64_t j = 0; j < N; ++j)
            in_adj[j * M + m] += 0.0 + seed[pos++];
        break;
      }
    }
  }
}

// Forward-only transform_inits kernels wrapping unconstrain_leaf /
// constrain_leaf per batch. All inputs (values and bounds) and outputs are in
// StanLIR graph order (outer-major arrays, column-major matrix leaves), which
// matches the arena leaf order.
template <bool Constrain>
void init_transform_fwd(KernelCtx& ctx) {
  const auto* spec = static_cast<const InitTransformSpec*>(ctx.udata);
  if (spec == nullptr)
    throw std::invalid_argument(Constrain
                                    ? "OP_INIT_CONSTRAIN: missing spec"
                                    : "OP_INIT_UNCONSTRAIN: missing spec");
  if (spec->batches == 0 || spec->inner_con == 0) return;
  const int64_t in_w = Constrain ? spec->inner_free : spec->inner_con;
  const int64_t out_w = Constrain ? spec->inner_con : spec->inner_free;
  if (ctx.n_in < 1 || ctx.in[0].len < spec->batches * in_w ||
      ctx.out.len < spec->batches * out_w)
    throw std::invalid_argument(
        Constrain ? "OP_INIT_CONSTRAIN: span length mismatch"
                  : "OP_INIT_UNCONSTRAIN: span length mismatch");
  std::vector<TransformArg> args;
  args.reserve(static_cast<size_t>(ctx.n_in - 1));
  for (int64_t b = 0; b < spec->batches; ++b) {
    args.clear();
    for (int k = 1; k < ctx.n_in; ++k) {
      const Desc& bound = ctx.in[k];
      if (bound.len == 0)
        throw CompileError("a bound of " + spec->name +
                           " evaluated to nothing");
      if (bound.len == 1) {
        args.push_back(TransformArg{bound.data, 1});
      } else {
        if ((b + 1) * spec->inner_con > bound.len)
          throw CompileError("a bound of " + spec->name +
                             " is shorter than the value it bounds");
        args.push_back(
            TransformArg{bound.data + b * spec->inner_con, spec->inner_con});
      }
    }
    try {
      if constexpr (Constrain)
        constrain_leaf(spec->kind, spec->leaf_dims, ctx.in[0].data + b * in_w,
                       args, ctx.out.data + b * out_w);
      else
        unconstrain_leaf(spec->kind, spec->leaf_dims, ctx.in[0].data + b * in_w,
                         args, ctx.out.data + b * out_w);
    } catch (const CompileError&) {
      throw;
    } catch (const std::exception& e) {
      throw CompileError(std::string(e.what()) + " (starting value for " +
                         spec->name + ")");
    }
  }
}

void init_unconstrain_fwd(KernelCtx& ctx) { init_transform_fwd<false>(ctx); }
void init_constrain_fwd(KernelCtx& ctx) { init_transform_fwd<true>(ctx); }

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
  register_kernel(OP_INIT_UNCONSTRAIN,
                  Kernel{init_unconstrain_fwd, nullptr, nullptr});
  register_kernel(OP_INIT_CONSTRAIN,
                  Kernel{init_constrain_fwd, nullptr, nullptr});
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
