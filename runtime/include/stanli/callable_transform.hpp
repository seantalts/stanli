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

// The four bound transforms come first; every later kind is structured: it
// applies to a whole vector or matrix leaf rather than to each element.
constexpr bool structured_transform(CallableTransformKind kind) {
  return kind > CallableTransformKind::OffsetMultiplier;
}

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

  struct Entry {
    std::string_view stem;
    CallableTransformKind kind;
    uint16_t opcode;
    size_t arity;
  };
  using K = CallableTransformKind;
  static constexpr Entry kEntries[] = {
      {"lower_bound", K::Lower, OP_CONSTRAIN_LOWER, 2},
      {"upper_bound", K::Upper, OP_CONSTRAIN_UPPER, 2},
      {"lower_upper_bound", K::LowerUpper, OP_CONSTRAIN_LU, 3},
      {"offset_multiplier", K::OffsetMultiplier, OP_CONSTRAIN_OFFSET_MULT, 3},
      {"ordered", K::Ordered, OP_CONSTRAIN_ORDERED, 1},
      {"positive_ordered", K::PositiveOrdered, OP_CONSTRAIN_POS_ORDERED, 1},
      {"simplex", K::Simplex, OP_CONSTRAIN_SIMPLEX, 1},
      {"stochastic_column", K::StochasticColumn, OP_CONSTRAIN_STOCHASTIC_COLUMN,
       1},
      {"stochastic_row", K::StochasticRow, OP_CONSTRAIN_STOCHASTIC_ROW, 1},
      {"sum_to_zero", K::SumToZero, OP_CONSTRAIN_SUM_TO_ZERO, 1},
      {"unit_vector", K::UnitVector, OP_CONSTRAIN_UNIT_VECTOR, 1},
      {"cholesky_factor_corr", K::CholeskyFactorCorr, OP_CONSTRAIN_CHOL_CORR,
       2},
      {"corr_matrix", K::CorrMatrix, OP_CONSTRAIN_CORR_MATRIX, 2},
      {"cov_matrix", K::CovMatrix, OP_CONSTRAIN_COV_MATRIX, 2},
      {"cholesky_factor_cov", K::CholeskyFactorCov, OP_CONSTRAIN_CHOL_COV, 3},
  };
  const Entry* found = nullptr;
  for (const Entry& e : kEntries)
    if (e.stem == stem) found = &e;
  if (found == nullptr) return false;
  CallableTransformSpec s{found->kind, direction, found->opcode, found->arity,
                          structured_transform(found->kind)};
  if (s.structured && direction == TransformDirection::Unconstrain) s.arity = 1;
  *out = s;
  return true;
}

// Whether a structured transform's constrained leaf is always a matrix.
// sum_to_zero takes either a vector or a matrix, so it is not one of these.
constexpr bool constrained_matrix_only(CallableTransformKind kind) {
  return kind == CallableTransformKind::StochasticColumn ||
         kind == CallableTransformKind::StochasticRow ||
         kind == CallableTransformKind::CholeskyFactorCorr ||
         kind == CallableTransformKind::CorrMatrix ||
         kind == CallableTransformKind::CovMatrix ||
         kind == CallableTransformKind::CholeskyFactorCov;
}

// Whether a structured transform's free leaf is a matrix. `matrix_leaf` says
// whether the constrained leaf is one, which matters only for sum_to_zero.
constexpr bool free_leaf_matrix(CallableTransformKind kind, bool matrix_leaf) {
  return kind == CallableTransformKind::StochasticColumn ||
         kind == CallableTransformKind::StochasticRow ||
         (kind == CallableTransformKind::SumToZero && matrix_leaf);
}

// Whether the structured inverse `kind` takes a matrix leaf (is_matrix) or a
// vector leaf. sum_to_zero takes either.
constexpr bool free_leaf_takes(CallableTransformKind kind, bool is_matrix) {
  if (!structured_transform(kind)) return false;
  if (kind == CallableTransformKind::SumToZero) return true;
  return constrained_matrix_only(kind) ? is_matrix : !is_matrix;
}

// a * b for non-negative a and b, or false when it does not fit in int64_t.
inline bool shape_product(int64_t a, int64_t b, int64_t* out) {
  if (a != 0 && b > INT64_MAX / a) return false;
  *out = a * b;
  return true;
}

// The unconstrained leaf that a structured inverse produces from one
// constrained leaf of `rows` by `cols`. is_matrix says whether the leaf is a
// matrix; a vector leaf has cols 0. This is the only copy of the free-size
// formulas. Returns false when the transform does not take that kind of leaf
// (free_leaf_takes), when a dimension is negative or refused by Stan Math's
// *_free functions, or when a size does not fit in int64_t, and then sets *why
// when it is not null. *out_matrix is set whenever the leaf kind is right, so
// that a caller can still shape an empty array of leaves of a refused size:
// Stan Math checks no leaf there.
inline bool free_leaf_shape(CallableTransformKind kind, int64_t rows,
                            int64_t cols, bool is_matrix, int64_t* out_rows,
                            int64_t* out_cols, bool* out_matrix,
                            const char** why = nullptr) {
  *out_rows = 0;
  *out_cols = 0;
  *out_matrix = is_matrix && free_leaf_matrix(kind, is_matrix);
  const auto refuse = [&](const char* reason) {
    if (why) *why = reason;
    return false;
  };
  if (!free_leaf_takes(kind, is_matrix) || (!is_matrix && cols != 0))
    return refuse(is_matrix ? "expected a vector" : "expected a matrix");
  if (rows < 0 || cols < 0) return refuse("negative dimension");
  int64_t tri = 0, rect = 0;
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
      if (rows == 0)
        tri = 0;
      else if (!shape_product(rows, rows - 1, &tri))
        return refuse("leaf dimension product overflows");
      *out_rows = tri / 2;
      return true;
    case CallableTransformKind::CovMatrix:
      if (rows != cols) return refuse("expected a square matrix");
      if (rows == INT64_MAX || !shape_product(rows, rows + 1, &tri))
        return refuse("leaf dimension product overflows");
      *out_rows = tri / 2;
      return true;
    case CallableTransformKind::CholeskyFactorCov:
      if (rows < cols)
        return refuse(
            "a Cholesky factor must have at least as many rows as "
            "columns");
      if (cols == INT64_MAX || !shape_product(cols, cols + 1, &tri) ||
          !shape_product(rows - cols, cols, &rect))
        return refuse("leaf dimension product overflows");
      tri /= 2;
      if (tri > INT64_MAX - rect)
        return refuse("leaf dimension product overflows");
      *out_rows = tri + rect;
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
