#include <stanli/unconstrain.hpp>

#include <stanli/bound_transform.hpp>
#include <stanli/compile.hpp>

#include "checked_size.hpp"

// prim only: no direction here needs a derivative.
#include <stan/math/prim/fun/Eigen.hpp>
// Some Stan Math headers below call these without including them.
#include <stan/math/prim/fun/eval.hpp>

#include <stan/math/prim/constraint/lb_free.hpp>
#include <stan/math/prim/constraint/lub_free.hpp>
#include <stan/math/prim/constraint/offset_multiplier_free.hpp>
#include <stan/math/prim/constraint/ub_free.hpp>

#include <Eigen/Dense>

#include <string>

namespace stanli {
namespace {

using Vec = Eigen::VectorXd;
using MapVec = Eigen::Map<const Vec>;
using MapMat = Eigen::Map<const Eigen::MatrixXd>;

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

// The declared square side of a matrix leaf, checked square.
int64_t square_side(const std::vector<int64_t>& dims, const char* what) {
  if (dims.size() != 2) bad_shape(std::string(what) + " needs a matrix leaf");
  if (dims[0] != dims[1]) bad_shape(std::string(what) + " needs a square leaf");
  return dims[0];
}

int64_t vector_len(const std::vector<int64_t>& dims, const char* what) {
  if (dims.size() != 1) bad_shape(std::string(what) + " needs a vector leaf");
  return dims[0];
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

}  // namespace

int transform_leaf_rank(mir::Transform::Kind kind) {
  switch (kind) {
    case mir::Transform::Simplex:
    case mir::Transform::Ordered:
    case mir::Transform::PositiveOrdered:
    case mir::Transform::UnitVector:
      return 1;
    case mir::Transform::CholeskyCorr:
    case mir::Transform::Correlation:
    case mir::Transform::Covariance:
    case mir::Transform::CholeskyCov:
    case mir::Transform::StochasticColumn:
    case mir::Transform::StochasticRow:
      return 2;
    default:
      // Elementwise transforms take the whole value, and SumToZero's rank
      // follows its declaration rather than its kind.
      return 0;
  }
}

int64_t free_leaf_size(mir::Transform::Kind kind,
                       const std::vector<int64_t>& leaf_dims) {
  // These match the forward lowering's table in lower.cpp exactly; the two
  // disagreeing would put every draw's parameters at the wrong offsets.
  if (elementwise(kind)) return product(leaf_dims);
  switch (kind) {
    case mir::Transform::Simplex: {
      const int64_t k = vector_len(leaf_dims, "simplex");
      if (k < 1) bad_shape("simplex requires positive length");
      return k - 1;
    }
    case mir::Transform::Ordered: {
      const int64_t k = vector_len(leaf_dims, "ordered");
      if (k < 0) bad_shape("negative leaf dimension");
      return k;
    }
    case mir::Transform::PositiveOrdered: {
      const int64_t k = vector_len(leaf_dims, "positive_ordered");
      if (k < 0) bad_shape("negative leaf dimension");
      return k;
    }
    case mir::Transform::UnitVector: {
      const int64_t k = vector_len(leaf_dims, "unit_vector");
      if (k < 0) bad_shape("negative leaf dimension");
      return k;
    }
    case mir::Transform::SumToZero:
      if (leaf_dims.size() == 1) {
        if (leaf_dims[0] < 1) bad_shape("sum_to_zero requires positive length");
        return leaf_dims[0] - 1;
      }
      if (leaf_dims.size() == 2) {
        if (leaf_dims[0] < 1 || leaf_dims[1] < 1)
          bad_shape("sum_to_zero requires positive matrix dimensions");
        return checked_mul_shape(leaf_dims[0] - 1, leaf_dims[1] - 1);
      }
      bad_shape("sum_to_zero needs a vector or matrix leaf");
    case mir::Transform::CholeskyCorr: {
      const int64_t k = square_side(leaf_dims, "cholesky_factor_corr");
      if (k < 0) bad_shape("negative leaf dimension");
      return k <= 1 ? 0 : checked_mul_shape(k, k - 1) / 2;
    }
    case mir::Transform::Correlation: {
      const int64_t k = square_side(leaf_dims, "corr_matrix");
      if (k < 0) bad_shape("negative leaf dimension");
      return k <= 1 ? 0 : checked_mul_shape(k, k - 1) / 2;
    }
    case mir::Transform::Covariance: {
      const int64_t k = square_side(leaf_dims, "cov_matrix");
      if (k < 0) bad_shape("negative leaf dimension");
      if (k == std::numeric_limits<int64_t>::max())
        bad_shape("leaf dimension product overflows");
      return k == 0 ? 0 : checked_mul_shape(k, k + 1) / 2;
    }
    case mir::Transform::CholeskyCov: {
      if (leaf_dims.size() != 2)
        bad_shape("cholesky_factor_cov needs a matrix leaf");
      const int64_t rows = leaf_dims[0], cols = leaf_dims[1];
      if (rows < 0 || cols < 0) bad_shape("negative leaf dimension");
      if (rows < cols)
        bad_shape("cholesky_factor_cov has fewer rows than columns");
      if (cols == std::numeric_limits<int64_t>::max())
        bad_shape("leaf dimension product overflows");
      const int64_t tri = cols == 0 ? 0 : checked_mul_shape(cols, cols + 1) / 2;
      const int64_t rect = checked_mul_shape(rows - cols, cols);
      if (tri > std::numeric_limits<int64_t>::max() - rect)
        bad_shape("leaf dimension product overflows");
      return tri + rect;
    }
    case mir::Transform::StochasticColumn:
      if (leaf_dims.size() != 2)
        bad_shape("column_stochastic_matrix needs a matrix leaf");
      if (leaf_dims[0] < 1 || leaf_dims[1] < 0)
        bad_shape("column_stochastic_matrix requires positive rows");
      return checked_mul_shape(leaf_dims[0] - 1, leaf_dims[1]);
    case mir::Transform::StochasticRow:
      if (leaf_dims.size() != 2)
        bad_shape("row_stochastic_matrix needs a matrix leaf");
      if (leaf_dims[0] < 0 || leaf_dims[1] < 1)
        bad_shape("row_stochastic_matrix requires positive columns");
      return checked_mul_shape(leaf_dims[0], leaf_dims[1] - 1);
    case mir::Transform::Unsupported:
    default:
      bad_shape("no inverse for this parameter transform");
  }
}

void unconstrain_leaf(mir::Transform::Kind kind,
                      const std::vector<int64_t>& leaf_dims,
                      const double* constrained,
                      const std::vector<TransformArg>& args, double* out) {
  const int64_t con_len = product(leaf_dims);
  const int64_t free_len = free_leaf_size(kind, leaf_dims);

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
          out[i] = stan::math::lb_free(x, arg_at(args[0], i, "lower"));
          break;
        case mir::Transform::Upper:
          need_args(args, 1, "upper bound");
          out[i] = stan::math::ub_free(x, arg_at(args[0], i, "upper"));
          break;
        case mir::Transform::LowerUpper:
          need_args(args, 2, "lower and upper bounds");
          out[i] = stan::math::lub_free(x, arg_at(args[0], i, "lower"),
                                        arg_at(args[1], i, "upper"));
          break;
        // stanc3 spells a lone offset or multiplier as the pair with the
        // other side at its identity, so one path serves all three.
        case mir::Transform::Offset:
          need_args(args, 1, "offset");
          out[i] = stan::math::offset_multiplier_free(
              x, arg_at(args[0], i, "offset"), 1.0);
          break;
        case mir::Transform::Multiplier:
          need_args(args, 1, "multiplier");
          out[i] = stan::math::offset_multiplier_free(
              x, 0.0, arg_at(args[0], i, "multiplier"));
          break;
        default:
          need_args(args, 2, "offset and multiplier");
          out[i] = stan::math::offset_multiplier_free(
              x, arg_at(args[0], i, "offset"),
              arg_at(args[1], i, "multiplier"));
          break;
      }
    }
    return;
  }

  need_args(args, 0, "a structured transform");
  const auto write = [&](const auto& free) {
    for (int64_t i = 0; i < free_len; ++i) out[i] = free.data()[i];
  };

  switch (kind) {
    case mir::Transform::Simplex:
      write(stan::math::simplex_free(MapVec(constrained, con_len)));
      return;
    case mir::Transform::Ordered:
      write(stan::math::ordered_free(MapVec(constrained, con_len)));
      return;
    case mir::Transform::PositiveOrdered:
      write(stan::math::positive_ordered_free(MapVec(constrained, con_len)));
      return;
    case mir::Transform::UnitVector:
      write(stan::math::unit_vector_free(MapVec(constrained, con_len)));
      return;
    case mir::Transform::SumToZero:
      // The vector and matrix forms are different overloads, and the matrix
      // one returns a matrix whose column-major storage is already the free
      // layout the forward kernel reads.
      if (leaf_dims.size() == 1)
        write(stan::math::sum_to_zero_free(MapVec(constrained, con_len)));
      else
        write(stan::math::sum_to_zero_free(
            MapMat(constrained, leaf_dims[0], leaf_dims[1])));
      return;
    case mir::Transform::CholeskyCorr:
      write(stan::math::cholesky_corr_free(
          MapMat(constrained, leaf_dims[0], leaf_dims[1])));
      return;
    case mir::Transform::Correlation:
      write(stan::math::corr_matrix_free(
          MapMat(constrained, leaf_dims[0], leaf_dims[1])));
      return;
    case mir::Transform::Covariance:
      write(stan::math::cov_matrix_free(
          MapMat(constrained, leaf_dims[0], leaf_dims[1])));
      return;
    case mir::Transform::CholeskyCov:
      write(stan::math::cholesky_factor_free(
          MapMat(constrained, leaf_dims[0], leaf_dims[1])));
      return;
    case mir::Transform::StochasticColumn:
      write(stan::math::stochastic_column_free(
          MapMat(constrained, leaf_dims[0], leaf_dims[1])));
      return;
    case mir::Transform::StochasticRow:
      write(stan::math::stochastic_row_free(
          MapMat(constrained, leaf_dims[0], leaf_dims[1])));
      return;
    default:
      bad_shape("no inverse for this parameter transform");
  }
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
        const int64_t mu_n = mu.len == 1 ? 1 : con_len;
        const int64_t sg_n = sigma.len == 1 ? 1 : con_len;
        for (int64_t i = 0; i < mu_n; ++i)
          stan::math::check_finite("offset_multiplier_constrain", "offset",
                                   mu.data[i]);
        for (int64_t i = 0; i < sg_n; ++i)
          stan::math::check_positive_finite("offset_multiplier_constrain",
                                            "multiplier", sigma.data[i]);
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
  const auto write = [&](const auto& constrained) {
    for (int64_t i = 0; i < con_len; ++i) out[i] = constrained.data()[i];
  };

  switch (kind) {
    case mir::Transform::Simplex:
      write(stan::math::simplex_constrain(MapVec(free, free_len)));
      return;
    case mir::Transform::Ordered:
      write(stan::math::ordered_constrain(MapVec(free, free_len)));
      return;
    case mir::Transform::PositiveOrdered:
      write(stan::math::positive_ordered_constrain(MapVec(free, free_len)));
      return;
    case mir::Transform::UnitVector:
      write(stan::math::unit_vector_constrain(MapVec(free, free_len)));
      return;
    case mir::Transform::SumToZero:
      if (leaf_dims.size() == 1)
        write(stan::math::sum_to_zero_constrain(MapVec(free, free_len)));
      else
        write(stan::math::sum_to_zero_constrain(
            MapMat(free, leaf_dims[0] - 1, leaf_dims[1] - 1)));
      return;
    case mir::Transform::CholeskyCorr:
      write(stan::math::cholesky_corr_constrain(MapVec(free, free_len),
                                                leaf_dims[0]));
      return;
    case mir::Transform::Correlation:
      write(stan::math::corr_matrix_constrain(MapVec(free, free_len),
                                              leaf_dims[0]));
      return;
    case mir::Transform::Covariance:
      write(stan::math::cov_matrix_constrain(MapVec(free, free_len),
                                             leaf_dims[0]));
      return;
    case mir::Transform::CholeskyCov:
      write(stan::math::cholesky_factor_constrain(MapVec(free, free_len),
                                                  leaf_dims[0], leaf_dims[1]));
      return;
    case mir::Transform::StochasticColumn:
      write(stan::math::stochastic_column_constrain(
          MapMat(free, leaf_dims[0] - 1, leaf_dims[1])));
      return;
    case mir::Transform::StochasticRow:
      write(stan::math::stochastic_row_constrain(
          MapMat(free, leaf_dims[0], leaf_dims[1] - 1)));
      return;
    default:
      bad_shape("no forward transform for this parameter");
  }
}

}  // namespace stanli
