#ifndef STANLI_CALLABLE_TRANSFORM_HPP
#define STANLI_CALLABLE_TRANSFORM_HPP

#include <stanli/optable.hpp>

#include <cstddef>
#include <cstdint>
#include <string_view>
#include <vector>

namespace stanli {

// The Stan functions which expose parameter transforms as ordinary calls.
// Keep name recognition and graph opcode selection here so graph lowering and
// runtime-control lowering cannot acquire different transform vocabularies.
enum class CallableTransformKind : unsigned char {
  Lower,
  Upper,
  LowerUpper,
  OffsetMultiplier,
  Ordered,
  PositiveOrdered,
  Simplex,
  StochasticColumn,
  StochasticRow,
  SumToZero,
  UnitVector,
  CholeskyFactorCorr,
  CorrMatrix,
  CovMatrix,
  CholeskyFactorCov,
};

enum class TransformDirection : unsigned char {
  Constrain,
  Jacobian,
  Unconstrain,
};

struct CallableTransformSpec {
  CallableTransformKind kind;
  TransformDirection direction;
  uint16_t opcode;
  size_t arity;
  bool structured;
};

inline bool transform_suffix(std::string_view name, std::string_view ending) {
  return name.size() >= ending.size() &&
         name.substr(name.size() - ending.size()) == ending;
}

inline bool callable_transform(std::string_view name,
                               CallableTransformSpec* out) {
  TransformDirection direction;
  std::string_view stem;
  if (transform_suffix(name, "_jacobian")) {
    direction = TransformDirection::Jacobian;
    stem = name.substr(0, name.size() - 9);
  } else if (transform_suffix(name, "_constrain")) {
    direction = TransformDirection::Constrain;
    stem = name.substr(0, name.size() - 10);
  } else if (transform_suffix(name, "_unconstrain")) {
    direction = TransformDirection::Unconstrain;
    stem = name.substr(0, name.size() - 12);
  } else {
    return false;
  }

  CallableTransformSpec s{};
  s.direction = direction;
  s.structured = true;
  if (stem == "lower_bound")
    s = {CallableTransformKind::Lower, direction, OP_CONSTRAIN_LOWER, 2, false};
  else if (stem == "upper_bound")
    s = {CallableTransformKind::Upper, direction, OP_CONSTRAIN_UPPER, 2, false};
  else if (stem == "lower_upper_bound")
    s = {CallableTransformKind::LowerUpper, direction, OP_CONSTRAIN_LU, 3,
         false};
  else if (stem == "offset_multiplier")
    s = {CallableTransformKind::OffsetMultiplier, direction,
         OP_CONSTRAIN_OFFSET_MULT, 3, false};
  else if (stem == "ordered")
    s = {CallableTransformKind::Ordered, direction, OP_CONSTRAIN_ORDERED, 1,
         true};
  else if (stem == "positive_ordered")
    s = {CallableTransformKind::PositiveOrdered, direction,
         OP_CONSTRAIN_POS_ORDERED, 1, true};
  else if (stem == "simplex")
    s = {CallableTransformKind::Simplex, direction, OP_CONSTRAIN_SIMPLEX, 1,
         true};
  else if (stem == "stochastic_column")
    s = {CallableTransformKind::StochasticColumn, direction,
         OP_CONSTRAIN_STOCHASTIC_COLUMN, 1, true};
  else if (stem == "stochastic_row")
    s = {CallableTransformKind::StochasticRow, direction,
         OP_CONSTRAIN_STOCHASTIC_ROW, 1, true};
  else if (stem == "sum_to_zero")
    s = {CallableTransformKind::SumToZero, direction, OP_CONSTRAIN_SUM_TO_ZERO,
         1, true};
  else if (stem == "unit_vector")
    s = {CallableTransformKind::UnitVector, direction, OP_CONSTRAIN_UNIT_VECTOR,
         1, true};
  else if (stem == "cholesky_factor_corr")
    s = {CallableTransformKind::CholeskyFactorCorr, direction,
         OP_CONSTRAIN_CHOL_CORR, 2, true};
  else if (stem == "corr_matrix")
    s = {CallableTransformKind::CorrMatrix, direction, OP_CONSTRAIN_CORR_MATRIX,
         2, true};
  else if (stem == "cov_matrix")
    s = {CallableTransformKind::CovMatrix, direction, OP_CONSTRAIN_COV_MATRIX,
         2, true};
  else if (stem == "cholesky_factor_cov")
    s = {CallableTransformKind::CholeskyFactorCov, direction,
         OP_CONSTRAIN_CHOL_COV, 3, true};
  else
    return false;
  if (s.structured && direction == TransformDirection::Unconstrain) s.arity = 1;
  *out = s;
  return true;
}

// Whether the structured inverse `kind` takes a matrix leaf (is_matrix) or a
// vector leaf. sum_to_zero takes either.
inline bool free_leaf_takes(CallableTransformKind kind, bool is_matrix) {
  switch (kind) {
    case CallableTransformKind::Ordered:
    case CallableTransformKind::PositiveOrdered:
    case CallableTransformKind::UnitVector:
    case CallableTransformKind::Simplex:
      return !is_matrix;
    case CallableTransformKind::SumToZero:
      return true;
    case CallableTransformKind::StochasticColumn:
    case CallableTransformKind::StochasticRow:
    case CallableTransformKind::CholeskyFactorCorr:
    case CallableTransformKind::CorrMatrix:
    case CallableTransformKind::CovMatrix:
    case CallableTransformKind::CholeskyFactorCov:
      return is_matrix;
    default:
      return false;
  }
}

// The unconstrained leaf that a structured inverse produces from one
// constrained leaf of `rows` by `cols`. is_matrix says whether the leaf is a
// matrix; a vector leaf has cols 0. Returns false when the transform does
// not take that kind of leaf (free_leaf_takes) or that size of leaf, and
// then sets *why, when it is not null. The sizes refused are those that
// Stan Math's *_free functions reject with std::invalid_argument (an empty
// simplex or sum_to_zero, a non-square correlation or covariance matrix, a
// Cholesky factor with fewer rows than columns) or would give a negative
// size, as unconstrain.cpp's free_leaf_size does for parameters. A leaf
// that this accepts has an unconstrained leaf of nonnegative size; Stan
// Math still checks its values, and some sizes that it accepts here (an
// empty unit_vector or corr_matrix) when the kernel runs. *out_matrix is
// set whenever the leaf kind is right, so that a caller can still shape an
// empty array of leaves of a refused size: Stan Math checks no leaf there.
inline bool free_leaf_shape(CallableTransformKind kind, int64_t rows,
                            int64_t cols, bool is_matrix, int64_t* out_rows,
                            int64_t* out_cols, bool* out_matrix,
                            const char** why = nullptr) {
  *out_rows = 0;
  *out_cols = 0;
  *out_matrix = is_matrix && (kind == CallableTransformKind::SumToZero ||
                              kind == CallableTransformKind::StochasticColumn ||
                              kind == CallableTransformKind::StochasticRow);
  const auto refuse = [&](const char* reason) {
    if (why) *why = reason;
    return false;
  };
  if (!free_leaf_takes(kind, is_matrix) || (!is_matrix && cols != 0))
    return refuse(is_matrix ? "expected a vector" : "expected a matrix");
  if (rows < 0 || cols < 0) return refuse("negative dimension");
  switch (kind) {
    case CallableTransformKind::Ordered:
    case CallableTransformKind::PositiveOrdered:
    case CallableTransformKind::UnitVector:
      *out_rows = rows;
      return true;
    case CallableTransformKind::Simplex:
      if (rows < 1) return refuse("a simplex must have a non-zero size");
      *out_rows = rows - 1;
      return true;
    case CallableTransformKind::SumToZero:
      if (rows < 1 || (is_matrix && cols < 1))
        return refuse(
            "a sum_to_zero vector or matrix must have a non-zero "
            "size");
      *out_rows = rows - 1;
      if (is_matrix) *out_cols = cols - 1;
      return true;
    case CallableTransformKind::StochasticColumn:
      if (rows < 1) return refuse("a column stochastic matrix must have a row");
      *out_rows = rows - 1;
      *out_cols = cols;
      return true;
    case CallableTransformKind::StochasticRow:
      if (cols < 1) return refuse("a row stochastic matrix must have a column");
      *out_rows = rows;
      *out_cols = cols - 1;
      return true;
    case CallableTransformKind::CholeskyFactorCorr:
    case CallableTransformKind::CorrMatrix:
      if (rows != cols) return refuse("expected a square matrix");
      *out_rows = rows * (rows - 1) / 2;
      return true;
    case CallableTransformKind::CovMatrix:
      if (rows != cols) return refuse("expected a square matrix");
      *out_rows = rows * (rows + 1) / 2;
      return true;
    case CallableTransformKind::CholeskyFactorCov:
      if (rows < cols)
        return refuse(
            "a Cholesky factor must have at least as many rows as "
            "columns");
      *out_rows = cols * (cols + 1) / 2 + (rows - cols) * cols;
      return true;
    default:
      return refuse("not a structured transform");
  }
}

// The constant bounds of a lower-upper parameter read, checked once when the
// model is prepared. When every bound is finite and lb < ub, *log_diff gets
// log(ub - lb) as the transform computes it (once for shared bounds, else
// per element) and the result is true; the read then passes *log_diff to
// OP_CONSTRAIN_LU as a fourth input, and the kernel skips the check and the
// log. Otherwise the result is false and the kernel checks the bounds on
// every call, so invalid data fails with Stan's error at the same point.
// Each bound has one value or n. Defined in runtime/kernels/constrain.cpp.
bool constant_lub_log_diff(const double* lb, int64_t lb_len, const double* ub,
                           int64_t ub_len, int64_t n,
                           std::vector<double>* log_diff);

}  // namespace stanli

#endif
