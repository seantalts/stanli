#include <stanli/unconstrain.hpp>

#include <stanli/math_checks.hpp>
#include <stanli/bound_transform.hpp>
#include <stanli/compile.hpp>

#include "checked_size.hpp"

// prim only: no direction here needs a derivative.
#include <Eigen/Dense>

#include <Eigen/Dense>

#include <cmath>
#include <limits>
#include <string>

namespace stanli {
namespace {

[[noreturn]] void bad_shape(const std::string& what) {
  throw CompileError(what);
}

int64_t checked_mul_shape(int64_t a, int64_t b) {
  try {
    return checked_size(a, b, "leaf dimension product overflows");
  } catch (const std::invalid_argument& e) {
    bad_shape(e.what());
  }
}

int64_t product(const std::vector<int64_t>& dims) {
  int64_t n = 1;
  for (const int64_t d : dims) {
    if (d < 0) bad_shape("negative leaf dimension");
    n = checked_mul_shape(n, d);
  }
  return n;
}

bool elementwise(mir::Transform::Kind kind) {
  switch (kind) {
    case mir::Transform::Identity:
    case mir::Transform::Lower:
    case mir::Transform::Upper:
    case mir::Transform::LowerUpper:
    case mir::Transform::Offset:
    case mir::Transform::Multiplier:
    case mir::Transform::OffsetMultiplier:
      return true;
    default:
      return false;
  }
}

// One transform argument as a value for element `i` of the leaf. Length 1
// broadcasts, which is how a scalar bound over a container is spelled.
double arg_at(const TransformArg& arg, int64_t i, const char* what) {
  if (arg.len == 1) return arg.data[0];
  if (i >= arg.len)
    bad_shape(std::string(what) + " bound is shorter than the value");
  return arg.data[i];
}

void need_args(const std::vector<TransformArg>& args, size_t n,
               const char* what) {
  if (args.size() != n)
    bad_shape(std::string(what) + " expects " + std::to_string(n) +
              " transform arguments");
}

// The keyword that error messages use for each structured transform.
const char* transform_name(CallableTransformKind kind) {
  switch (kind) {
    case CallableTransformKind::Simplex:
      return "simplex";
    case CallableTransformKind::Ordered:
      return "ordered";
    case CallableTransformKind::PositiveOrdered:
      return "positive_ordered";
    case CallableTransformKind::UnitVector:
      return "unit_vector";
    case CallableTransformKind::SumToZero:
      return "sum_to_zero";
    case CallableTransformKind::CholeskyFactorCorr:
      return "cholesky_factor_corr";
    case CallableTransformKind::CorrMatrix:
      return "corr_matrix";
    case CallableTransformKind::CovMatrix:
      return "cov_matrix";
    case CallableTransformKind::CholeskyFactorCov:
      return "cholesky_factor_cov";
    case CallableTransformKind::StochasticColumn:
      return "column_stochastic_matrix";
    case CallableTransformKind::StochasticRow:
      return "row_stochastic_matrix";
    default:
      return "parameter transform";
  }
}

// The callable kind of a transform that is not elementwise. Unsupported has
// none, and so has no inverse.
CallableTransformKind callable_kind(mir::Transform::Kind kind) {
  CallableTransformKind c{};
  if (!mir::to_callable_transform(kind, &c))
    bad_shape("no inverse for this parameter transform");
  return c;
}

double scalar_lb_free(double y, double lb) {
  if (lb == -std::numeric_limits<double>::infinity()) return y;
  stanli::checks::check_greater_or_equal("lb_free", "Lower bounded variable", y,
                                         lb);
  return std::log(y - lb);
}

double scalar_ub_free(double y, double ub) {
  if (ub == std::numeric_limits<double>::infinity()) return y;
  stanli::checks::check_less_or_equal("ub_free", "Upper bounded variable", y,
                                      ub);
  return std::log(ub - y);
}

double scalar_lub_free(double y, double lb, double ub) {
  const bool is_lb_inf = lb == -std::numeric_limits<double>::infinity();
  const bool is_ub_inf = ub == std::numeric_limits<double>::infinity();
  if (is_lb_inf && is_ub_inf) return y;
  if (is_ub_inf) return scalar_lb_free(y, lb);
  if (is_lb_inf) return scalar_ub_free(y, ub);
  stanli::checks::check_bounded("lub_free", "Bounded variable", y, lb, ub);
  const double p = (y - lb) / (ub - lb);
  return std::log(p / (1.0 - p));
}

double scalar_offset_multiplier_free(double y, double mu, double sigma) {
  stanli::checks::check_finite("offset_multiplier_constrain", "offset", mu);
  stanli::checks::check_positive_finite("offset_multiplier_constrain",
                                        "multiplier", sigma);
  return (y - mu) / sigma;
}

}  // namespace

int transform_leaf_rank(mir::Transform::Kind kind) {
  CallableTransformKind c{};
  // Elementwise transforms take the whole value, and SumToZero's rank
  // follows its declaration rather than its kind.
  if (!mir::to_callable_transform(kind, &c) || !structured_transform(c) ||
      c == CallableTransformKind::SumToZero)
    return 0;
  return constrained_matrix_only(c) ? 2 : 1;
}

int64_t free_leaf_size(mir::Transform::Kind kind,
                       const std::vector<int64_t>& leaf_dims) {
  // The forward lowering sizes its reads with the same formulas
  // (free_leaf_shape); the two disagreeing would put every draw's parameters
  // at the wrong offsets.
  if (elementwise(kind)) return product(leaf_dims);
  const CallableTransformKind c = callable_kind(kind);
  const std::string name = transform_name(c);
  const size_t rank = leaf_dims.size();
  if (c == CallableTransformKind::SumToZero) {
    if (rank != 1 && rank != 2)
      bad_shape("sum_to_zero needs a vector or matrix leaf");
  } else if (constrained_matrix_only(c)) {
    if (rank != 2) bad_shape(name + " needs a matrix leaf");
  } else if (rank != 1) {
    bad_shape(name + " needs a vector leaf");
  }
  const int64_t rows = leaf_dims[0], cols = rank == 2 ? leaf_dims[1] : 0;
  switch (c) {
    case CallableTransformKind::Simplex:
      if (rows < 1) bad_shape("simplex requires positive length");
      break;
    case CallableTransformKind::SumToZero:
      if (rank == 1 && rows < 1)
        bad_shape("sum_to_zero requires positive length");
      if (rank == 2 && (rows < 1 || cols < 1))
        bad_shape("sum_to_zero requires positive matrix dimensions");
      break;
    case CallableTransformKind::StochasticColumn:
      if (rows < 1 || cols < 0) bad_shape(name + " requires positive rows");
      break;
    case CallableTransformKind::StochasticRow:
      if (rows < 0 || cols < 1) bad_shape(name + " requires positive columns");
      break;
    case CallableTransformKind::CholeskyFactorCorr:
    case CallableTransformKind::CorrMatrix:
    case CallableTransformKind::CovMatrix:
      if (rows != cols) bad_shape(name + " needs a square leaf");
      break;
    default:
      break;
  }
  if (rows < 0 || cols < 0) bad_shape("negative leaf dimension");
  if (c == CallableTransformKind::CholeskyFactorCov && rows < cols)
    bad_shape(name + " has fewer rows than columns");
  const bool is_matrix = leaf_dims.size() == 2;
  int64_t free_rows = 0, free_cols = 0;
  bool free_matrix = false;
  if (!free_leaf_shape(c, rows, cols, is_matrix, &free_rows, &free_cols,
                       &free_matrix))
    bad_shape("leaf dimension product overflows");
  return checked_mul_shape(free_rows, free_matrix ? free_cols : 1);
}

void unconstrain_leaf(mir::Transform::Kind kind,
                      const std::vector<int64_t>& leaf_dims,
                      const double* constrained,
                      const std::vector<TransformArg>& args, double* out) {
  const int64_t con_len = product(leaf_dims);
  free_leaf_size(kind, leaf_dims);  // checks the leaf against the transform

  if (elementwise(kind)) {
    // Scalar overloads rather than hand-written inverses, and the same
    // broadcast rule the forward direction uses.
    for (int64_t i = 0; i < con_len; ++i) {
      const double x = constrained[i];
      switch (kind) {
        case mir::Transform::Identity:
          out[i] = x;
          break;
        case mir::Transform::Lower:
          need_args(args, 1, "lower bound");
          out[i] = scalar_lb_free(x, arg_at(args[0], i, "lower"));
          break;
        case mir::Transform::Upper:
          need_args(args, 1, "upper bound");
          out[i] = scalar_ub_free(x, arg_at(args[0], i, "upper"));
          break;
        case mir::Transform::LowerUpper:
          need_args(args, 2, "lower and upper bounds");
          out[i] = scalar_lub_free(x, arg_at(args[0], i, "lower"),
                                   arg_at(args[1], i, "upper"));
          break;
        // stanc3 spells a lone offset or multiplier as the pair with the
        // other side at its identity, so one path serves all three.
        case mir::Transform::Offset:
          need_args(args, 1, "offset");
          out[i] = scalar_offset_multiplier_free(
              x, arg_at(args[0], i, "offset"), 1.0);
          break;
        case mir::Transform::Multiplier:
          need_args(args, 1, "multiplier");
          out[i] = scalar_offset_multiplier_free(
              x, 0.0, arg_at(args[0], i, "multiplier"));
          break;
        default:
          need_args(args, 2, "offset and multiplier");
          out[i] =
              scalar_offset_multiplier_free(x, arg_at(args[0], i, "offset"),
                                            arg_at(args[1], i, "multiplier"));
          break;
      }
    }
    return;
  }

  need_args(args, 0, "a structured transform");
  const CallableTransformKind c = callable_kind(kind);
  structured::Shape s;
  s.in_rows = leaf_dims[0];
  s.in_cols = leaf_dims.size() == 2 ? leaf_dims[1] : 0;
  s.is_matrix = leaf_dims.size() == 2;
  bool free_matrix = false;
  free_leaf_shape(c, s.in_rows, s.in_cols, s.is_matrix, &s.out_rows,
                  &s.out_cols, &free_matrix);
  structured::unconstrain_span(c, s, constrained, out);
}

void constrain_leaf(mir::Transform::Kind kind,
                    const std::vector<int64_t>& leaf_dims, const double* free,
                    const std::vector<TransformArg>& args, double* out) {
  const int64_t con_len = product(leaf_dims);
  const int64_t free_len = free_leaf_size(kind, leaf_dims);

  if (elementwise(kind)) {
    double jac = 0.0;
    const auto check_len = [&](const TransformArg& a, const char* what) {
      if (a.len != 1 && a.len < con_len)
        bad_shape(std::string(what) + " bound is shorter than the value");
    };
    switch (kind) {
      case mir::Transform::Identity:
        for (int64_t i = 0; i < con_len; ++i) out[i] = free[i];
        return;
      case mir::Transform::Lower: {
        need_args(args, 1, "lower bound");
        check_len(args[0], "lower");
        std::vector<double> scratch((size_t)con_len);
        bound::lower_forward({con_len, free, args[0].data, args[0].len, nullptr,
                              0, out, &jac, scratch.data()});
        return;
      }
      case mir::Transform::Upper: {
        need_args(args, 1, "upper bound");
        check_len(args[0], "upper");
        std::vector<double> scratch((size_t)con_len);
        bound::upper_forward({con_len, free, args[0].data, args[0].len, nullptr,
                              0, out, &jac, scratch.data()});
        return;
      }
      case mir::Transform::LowerUpper: {
        need_args(args, 2, "lower and upper bounds");
        check_len(args[0], "lower");
        check_len(args[1], "upper");
        std::vector<double> scratch((size_t)con_len);
        bound::lower_upper_forward({con_len, free, args[0].data, args[0].len,
                                    args[1].data, args[1].len, out, &jac,
                                    scratch.data()});
        return;
      }
      case mir::Transform::Offset:
      case mir::Transform::Multiplier:
      case mir::Transform::OffsetMultiplier: {
        const double zero = 0.0;
        const double one = 1.0;
        TransformArg mu{&zero, 1};
        TransformArg sigma{&one, 1};
        if (kind == mir::Transform::Offset) {
          need_args(args, 1, "offset");
          check_len(args[0], "offset");
          mu = args[0];
        } else if (kind == mir::Transform::Multiplier) {
          need_args(args, 1, "multiplier");
          check_len(args[0], "multiplier");
          sigma = args[0];
        } else {
          need_args(args, 2, "offset and multiplier");
          check_len(args[0], "offset");
          check_len(args[1], "multiplier");
          mu = args[0];
          sigma = args[1];
        }
        bound::check_offset_multiplier(mu.data, mu.len == 1 ? 1 : con_len,
                                       sigma.data, sigma.len == 1 ? 1 : con_len,
                                       0, /*name_elements=*/false);
        bound::offset_multiplier_forward({con_len, free, mu.data, mu.len,
                                          sigma.data, sigma.len, out, &jac,
                                          nullptr});
        return;
      }
      default:
        break;
    }
  }

  need_args(args, 0, "a structured transform");
  // constrain_leaf computes a starting value and does not need the Jacobian,
  // so it calls stan-math's value-only overloads. Some of them return NaN on
  // saturated input, where the Jacobian overloads throw.
  structured::Shape s;
  s.out_rows = leaf_dims[0];
  s.out_cols = leaf_dims.size() == 2 ? leaf_dims[1] : 0;
  s.is_matrix = leaf_dims.size() == 2;
  s.inner_in = free_len;
  structured::constrain_span(callable_kind(kind), s, free, out, nullptr);
}

}  // namespace stanli
