#include <stanli/builtin_registry.hpp>
#include <stanli/kernel_types.hpp>
#include <stanli/math_checks.hpp>
#include <stanli/function_registry.hpp>
#include <stanli/int_arith.hpp>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace stanli {
namespace {

bool same_builtin_shape(const BuiltinArgumentShape& a,
                        const BuiltinArgumentShape& b) {
  return a.container == b.container && a.array_leaf == b.array_leaf &&
         a.dimensions == b.dimensions && a.storage_size == b.storage_size;
}

const char* slice_function_name(BuiltinSlice slice) {
  using S = BuiltinSlice;
  static constexpr std::pair<S, const char*> kNames[] = {
      {S::Head, "head"},
      {S::Tail, "tail"},
      {S::Segment, "segment"},
      {S::Col, "col"},
      {S::Row, "row"},
      {S::SubCol, "sub_col"},
      {S::SubRow, "sub_row"},
      {S::Block, "block"},
      {S::Diagonal, "diagonal"},
      {S::Reverse, "reverse"},
      {S::Transpose, "transpose"},
      {S::ToVector, "to_vector"},
      {S::ToRowVector, "to_row_vector"},
      {S::ToMatrix, "to_matrix"},
      {S::ToVectorArray, "to_vector_array"},
      {S::ToRowVectorArray, "to_row_vector_array"},
      {S::ToArray1d, "to_array_1d"},
      {S::ToArray2d, "to_array_2d"},
      {S::RepVector, "rep_vector"},
      {S::RepRowVector, "rep_row_vector"},
      {S::RepMatrix, "rep_matrix"},
      {S::RepArray, "rep_array"},
      {S::AppendRow, "append_row"},
      {S::AppendCol, "append_col"},
      {S::AppendArray, "append_array"},
  };
  for (const auto& [kind, name] : kNames)
    if (kind == slice) return name;
  throw std::logic_error("builtin is not a slice");
}

int64_t checked_slice_product(int64_t lhs, int64_t rhs) {
  if (lhs != 0 && rhs > std::numeric_limits<int64_t>::max() / lhs)
    throw std::invalid_argument("result is too large");
  return lhs * rhs;
}

// The logical matrix extents append_row/append_col reason over: a scalar is
// a one-by-one block, a vector one column, a row vector one row.
struct AppendBlock {
  int64_t rows = 0;
  int64_t columns = 0;
};

AppendBlock append_block(const BuiltinArgumentShape& shape) {
  switch (shape.container) {
    case FunctionContainerKind::Scalar:
      return {1, 1};
    case FunctionContainerKind::Vector:
      return {shape.storage_size, 1};
    case FunctionContainerKind::RowVector:
      return {1, shape.storage_size};
    case FunctionContainerKind::Matrix:
      return {shape.dimensions[0], shape.dimensions[1]};
    case FunctionContainerKind::Array:
      break;
  }
  throw std::invalid_argument("needs a scalar, vector, row vector, or matrix");
}

// The 1-based index checks Stan Math's check_vector_index / check_row_index /
// check_column_index family performs, with the same messages and the same
// std::out_of_range it throws.
void check_slice_index(const char* function, int64_t index, int64_t size,
                       const char* message) {
  if (index >= 1 && index <= size) return;
  stanli::checks::out_of_range(function, static_cast<int>(size),
                               static_cast<int>(index), message);
}

// Stan Math's segment checks: check_greater / check_less_or_equal, throwing
// std::domain_error. The Eigen overload names both checked values "n"; the
// std::vector overload names them "i" and "i+n-1".
void check_segment_bound(const char* name, int64_t value, int64_t size) {
  stanli::checks::check_greater("segment", name, value, 0);
  stanli::checks::check_less_or_equal("segment", name, value, size);
}

int64_t slice_suffix_width(const BuiltinArgumentShape& input) {
  int64_t width = 1;
  for (size_t d = 1; d < input.dimensions.size(); ++d)
    width *= input.dimensions[d];
  return width;
}

// head/tail/segment/reverse act on dimension zero alone. In outer-major
// storage each element along dimension zero is a contiguous `width`-cell chunk.
BuiltinSliceMap slice_along_outer(const BuiltinArgumentShape& input,
                                  int64_t start, int64_t count, bool reversed) {
  const int64_t width = slice_suffix_width(input);
  BuiltinSliceMap map;
  map.count = count * width;
  std::vector<int64_t> dimensions = input.dimensions;
  dimensions.front() = count;
  map.result =
      make_function_shape(input.value, input.container, input.array_leaf,
                          std::move(dimensions), map.count);
  if (!reversed) {
    map.kind = BuiltinSliceMap::Kind::Contiguous;
    map.offset = start * width;
    return map;
  }
  map.kind = BuiltinSliceMap::Kind::Gather;
  map.gather.reserve(static_cast<size_t>(map.count));
  for (int64_t k = 0; k < count; ++k) {
    const int64_t element = start + (count - 1 - k);
    for (int64_t cell = 0; cell < width; ++cell)
      map.gather.push_back(element * width + cell);
  }
  return map;
}

BuiltinArgumentShape slice_vector_shape(FunctionArgumentKind value,
                                        FunctionContainerKind container,
                                        int64_t size) {
  return make_function_shape(value, container, FunctionContainerKind::Scalar,
                             {size}, size);
}

BuiltinArgumentShape slice_matrix_shape(FunctionArgumentKind value,
                                        int64_t rows, int64_t columns,
                                        bool check_overflow = false) {
  const int64_t count =
      check_overflow ? checked_slice_product(rows, columns) : rows * columns;
  return make_function_shape(value, FunctionContainerKind::Matrix,
                             FunctionContainerKind::Scalar, {rows, columns},
                             count);
}

BuiltinArgumentShape real_scalar_shape() {
  return make_function_shape(FunctionArgumentKind::Real,
                             FunctionContainerKind::Scalar,
                             FunctionContainerKind::Scalar, {}, 1);
}

BuiltinSliceMap slice_contig_map(int64_t offset, int64_t count,
                                 BuiltinArgumentShape result) {
  BuiltinSliceMap map;
  map.kind = BuiltinSliceMap::Kind::Contiguous;
  map.offset = offset;
  map.count = count;
  map.result = std::move(result);
  return map;
}

BuiltinSliceMap slice_strided_map(int64_t offset, int64_t stride, int64_t count,
                                  BuiltinArgumentShape result) {
  BuiltinSliceMap map;
  map.kind = BuiltinSliceMap::Kind::Strided;
  map.offset = offset;
  map.stride = stride;
  map.count = count;
  map.result = std::move(result);
  return map;
}

BuiltinSliceMap slice_identity_map(BuiltinArgumentShape result) {
  const int64_t count = result.storage_size;
  return slice_contig_map(0, count, std::move(result));
}

BuiltinSliceMap slice_transpose_map(FunctionArgumentKind value, int64_t rows,
                                    int64_t columns) {
  BuiltinSliceMap map;
  map.kind = BuiltinSliceMap::Kind::Transpose;
  map.count = rows * columns;
  map.result = slice_matrix_shape(value, rows, columns);
  return map;
}

bool slice_flat_source(const BuiltinArgumentShape& input) {
  return input.container == FunctionContainerKind::Vector ||
         input.container == FunctionContainerKind::RowVector ||
         input.container == FunctionContainerKind::Matrix ||
         (input.container == FunctionContainerKind::Array &&
          input.array_leaf == FunctionContainerKind::Scalar &&
          input.dimensions.size() == 1);
}

std::pair<int64_t, int64_t> eigen_extents(const BuiltinArgumentShape& shape) {
  switch (shape.container) {
    case FunctionContainerKind::Vector:
      return {shape.storage_size, 1};
    case FunctionContainerKind::RowVector:
      return {1, shape.storage_size};
    case FunctionContainerKind::Matrix:
      return {shape.dimensions[0], shape.dimensions[1]};
    default:
      return {0, 0};
  }
}

bool is_eigen_shape(const BuiltinArgumentShape& shape) {
  return shape.container == FunctionContainerKind::Vector ||
         shape.container == FunctionContainerKind::RowVector ||
         shape.container == FunctionContainerKind::Matrix;
}

}  // namespace

std::string matrix_dims_mismatch_message(const std::string& function,
                                         const std::string& name1,
                                         const BuiltinArgumentShape& a,
                                         const std::string& name2,
                                         const BuiltinArgumentShape& b) {
  const auto [ra, ca] = eigen_extents(a);
  const auto [rb, cb] = eigen_extents(b);
  return function + ": " + name1 + " (" + std::to_string(ra) + ", " +
         std::to_string(ca) + ") and " + name2 + " (" + std::to_string(rb) +
         ", " + std::to_string(cb) + ") must match in size";
}

namespace {

// Stan Math's wording for two arguments of different size: the matrix
// operators check m1 and m2 by rows and columns, and the vectorized binary
// functions check x and y the same way for two Eigen arguments and by
// outer size for anything else.
[[noreturn]] void throw_size_mismatch(const std::string& function,
                                      bool autodiff,
                                      const BuiltinArgumentShape& a,
                                      const BuiltinArgumentShape& b,
                                      size_t first = 0, size_t second = 1,
                                      const char* family = "Binary function") {
  const char* matrix_operator =
      function == "Plus__" || function == "add"                ? "add"
      : function == "Minus__" || function == "subtract"        ? "subtract"
      : function == "EltTimes__" || function == "elt_multiply" ? "elt_multiply"
      : function == "EltDivide__" || function == "elt_divide"  ? "elt_divide"
                                                               : nullptr;
  if (matrix_operator || (is_eigen_shape(a) && is_eigen_shape(b))) {
    const bool rev_operator =
        autodiff && (function == "Plus__" || function == "add" ||
                     function == "Minus__" || function == "subtract");
    const std::string name1 = rev_operator      ? "a"
                              : matrix_operator ? "m1"
                                                : std::string(1, "xyz"[first]);
    const std::string name2 = rev_operator      ? "b"
                              : matrix_operator ? "m2"
                                                : std::string(1, "xyz"[second]);
    throw StanMathError(matrix_dims_mismatch_message(
        matrix_operator ? matrix_operator : family, name1, a, name2, b));
  }
  const auto outer = [](const BuiltinArgumentShape& shape) {
    return shape.container == FunctionContainerKind::Array ? shape.dimensions[0]
                                                           : shape.storage_size;
  };
  throw StanMathError(std::string(family) + ": size of " + "xyz"[first] + " (" +
                      std::to_string(outer(a)) + ") and size of " +
                      "xyz"[second] + " (" + std::to_string(outer(b)) +
                      ") must match in size");
}

}  // namespace

std::string builtin_error_message(const std::string& function,
                                  const std::exception& error) {
  if (dynamic_cast<const StanMathError*>(&error)) return error.what();
  return function + ": " + error.what();
}

// Separates the function name from the suffix in an index_check_label.
constexpr char kIndexLabelSuffix = '\x1f';

std::string index_check_label(const char* function, const char* suffix) {
  return std::string(function) + kIndexLabelSuffix + suffix;
}

std::string index_out_of_range_message(const char* function, int64_t size,
                                       int64_t index) {
  const std::string label = function;
  const size_t split = label.find(kIndexLabelSuffix);
  const std::string name = label.substr(0, split);
  const std::string suffix =
      split == std::string::npos ? std::string() : label.substr(split + 1);
  try {
    stanli::checks::out_of_range(name.c_str(), static_cast<int>(size),
                                 static_cast<int>(index), suffix.c_str());
  } catch (const std::out_of_range& error) {
    return error.what();
  }
  return {};
}

RangeSelection resolve_range_selector(SelectorSite site, int64_t extent,
                                      int64_t lo, std::optional<int64_t> hi) {
  RangeSelection out;
  out.first = lo;
  const auto reject = [&](int64_t index, bool upper) {
    out.out_of_range = true;
    out.bad_index = index;
    out.bad_upper = upper;
  };
  const bool lo_outside = lo < 1 || lo > extent;
  if (hi) {
    out.count = *hi >= lo ? *hi - lo + 1 : 0;
    if (out.count == 0) return out;
    if (lo_outside)
      reject(lo, false);
    else if (*hi > extent)
      // An array checks its positions in order, so the first one past the
      // end is the one reported.
      reject(site == SelectorSite::Array ? extent + 1 : *hi, true);
    return out;
  }
  out.count = extent - lo + 1;
  if (site != SelectorSite::Array ? lo_outside : out.count > 0 && lo < 1)
    reject(lo, false);
  return out;
}

const char* range_selector_label(SelectorSite site, bool upfrom, bool upper,
                                 bool assign) {
  static constexpr const char* kVector[2][2][2] = {
      {{"vector[min_max] min indexing", "vector[min_max] max indexing"},
       {"vector[min_max] min assign", "vector[min_max] max assign"}},
      {{"vector[min] indexing", "vector[min] indexing"},
       {"vector[min] assign", "vector[min] assign"}},
  };
  static constexpr const char* kMatrixCol[2][2][2] = {
      {{"matrix[..., min_max] min column indexing",
        "matrix[..., min_max] max column indexing"},
       {"matrix[..., min_max] assign min column",
        "matrix[..., min_max] assign max column"}},
      {{"matrix[..., min] column indexing", "matrix[..., min] column indexing"},
       {"matrix[..., min] assign column", "matrix[..., min] assign column"}},
  };
  if (site == SelectorSite::Vector) return kVector[upfrom][assign][upper];
  if (site == SelectorSite::MatrixColumn)
    return kMatrixCol[upfrom][assign][upper];
  if (site == SelectorSite::MatrixRow)
    return upfrom ? (assign ? "matrix[min] assign row"
                            : "matrix[min] row indexing")
                  : (upper ? "matrix[min_max] max row indexing"
                           : "matrix[min_max] min row indexing");
  return assign ? "array[multi, ...] assign" : "array[..., ...] index";
}

RangeSelectorError range_selector_error(const RangeSelection& selection,
                                        SelectorSite site, bool upfrom,
                                        bool assign, int64_t extent) {
  if (!selection.out_of_range)
    return {"array[..., ...] indexing: size is " +
                std::to_string(selection.count) +
                ", but must be greater than or equal to 0.000000",
            false};
  const char* label =
      range_selector_label(site, upfrom, selection.bad_upper, assign);
  return {index_out_of_range_message(label, extent, selection.bad_index), true};
}

BuiltinLayout builtin_layout(const BuiltinSpec& spec,
                             const std::vector<BuiltinArgumentShape>& arguments,
                             const std::string& function, bool autodiff) {
  if (arguments.size() != spec.arity)
    throw std::invalid_argument("wrong number of arguments");
  for (size_t k = 0; k < arguments.size(); ++k) {
    const BuiltinArgumentShape& argument = arguments[k];
    if (argument.storage_size < 0 ||
        (argument.container == BuiltinContainerKind::Scalar &&
         argument.storage_size != 1))
      throw std::invalid_argument("invalid argument shape");
    if (builtin_argument_is_integer(spec, k) &&
        argument.value != BuiltinArgumentKind::Integer)
      throw std::invalid_argument("expected integer argument " +
                                  std::to_string(k + 1));
  }

  BuiltinLayout layout;
  layout.lanes = arguments[0].storage_size;
  if ((spec.opcode == OP_SOFTMAX || spec.opcode == OP_LOG_SOFTMAX) &&
      arguments[0].container == FunctionContainerKind::Array) {
    const auto& a = arguments[0];
    if (a.array_leaf != FunctionContainerKind::Vector &&
        a.array_leaf != FunctionContainerKind::RowVector)
      throw std::invalid_argument("softmax requires vector leaves");
    layout.groups = 1;
    for (size_t k = 0; k + 1 < a.dimensions.size(); ++k)
      layout.groups *= a.dimensions[k];
    layout.group_width = a.dimensions.back();
  }
  if (spec.shape == BuiltinShapePolicy::Reduction) {
    if (spec.arity != 1)
      throw std::invalid_argument("unsupported reduction arity");
    layout.lanes = 1;
    return layout;
  }
  if (spec.shape == BuiltinShapePolicy::PairedReduction) {
    if (spec.arity != 1 && spec.arity != 2)
      throw std::invalid_argument("unsupported paired-reduction arity");
    if (spec.arity == 2 &&
        arguments[0].storage_size != arguments[1].storage_size)
      throw StanMathError(
          function + ": size of v1 (" +
          std::to_string(arguments[0].storage_size) + ") and size of v2 (" +
          std::to_string(arguments[1].storage_size) + ") must match in size");
    layout.lanes = 1;
    return layout;
  }
  if (spec.shape == BuiltinShapePolicy::Constructor)
    throw std::logic_error("constructor builtins have no lane layout");
  if (spec.shape == BuiltinShapePolicy::Product ||
      spec.shape == BuiltinShapePolicy::Solve)
    throw std::logic_error("product and solve builtins have their own maps");
  if (spec.arity > 2 && spec.shape == BuiltinShapePolicy::Elementwise) {
    bool shaped = false;
    for (size_t k = 0; k < arguments.size(); ++k) {
      if (arguments[k].container == BuiltinContainerKind::Scalar) continue;
      if (shaped &&
          (spec.compatibility == BuiltinCompatibilityPolicy::LaneCount
               ? arguments[layout.result_argument].storage_size !=
                     arguments[k].storage_size
               : !same_builtin_shape(arguments[layout.result_argument],
                                     arguments[k]))) {
        if (spec.arity != 3)
          throw std::invalid_argument("incompatible logical views");
        throw_size_mismatch(function, autodiff,
                            arguments[layout.result_argument], arguments[k],
                            layout.result_argument, k, "Ternary function");
      }
      shaped = true;
      layout.result_argument = static_cast<uint8_t>(k);
    }
    layout.lanes = arguments[layout.result_argument].storage_size;
    return layout;
  }
  if (spec.arity == 1) return layout;
  if (spec.arity != 2) throw std::invalid_argument("unsupported builtin arity");

  const bool scalar0 = arguments[0].container == BuiltinContainerKind::Scalar;
  const bool scalar1 = arguments[1].container == BuiltinContainerKind::Scalar;
  if (!scalar0 && !scalar1) {
    const bool compatible =
        spec.compatibility == BuiltinCompatibilityPolicy::LaneCount
            ? arguments[0].storage_size == arguments[1].storage_size
            : same_builtin_shape(arguments[0], arguments[1]);
    if (!compatible)
      throw_size_mismatch(function, autodiff, arguments[0], arguments[1]);
  }

  if (builtin_argument_is_integer(spec, 0) !=
      builtin_argument_is_integer(spec, 1)) {
    const uint8_t real = builtin_argument_is_integer(spec, 0) ? 1 : 0;
    const uint8_t integer = uint8_t{1} - real;
    layout.result_argument =
        arguments[real].container == BuiltinContainerKind::Scalar ? integer
                                                                  : real;
    const BuiltinArgumentShape& real_shape = arguments[real];
    if (arguments[integer].container != BuiltinContainerKind::Scalar) {
      if (real_shape.container == BuiltinContainerKind::Matrix &&
          real_shape.dimensions.size() == 2) {
        layout.integer_matrix_rows = real_shape.dimensions[0];
        layout.integer_matrix_cols = real_shape.dimensions[1];
      } else if (real_shape.container == BuiltinContainerKind::Array &&
                 real_shape.array_leaf == BuiltinContainerKind::Matrix &&
                 real_shape.dimensions.size() >= 2) {
        layout.integer_matrix_rows =
            real_shape.dimensions[real_shape.dimensions.size() - 2];
        layout.integer_matrix_cols = real_shape.dimensions.back();
      }
    }
  } else {
    layout.result_argument = scalar0 && !scalar1 ? 1 : 0;
  }
  layout.lanes = arguments[layout.result_argument].storage_size;
  return layout;
}

const BuiltinSpec* builtin_spec(std::string_view name, size_t arity) {
  const FunctionSpec* candidate =
      function_spec(name, arity, FunctionFamily::Builtin);
  return candidate == nullptr ? nullptr : candidate->builtin();
}

const BuiltinSpec* shaped_builtin_spec(std::string_view name, size_t arity,
                                       BuiltinShapePolicy shape) {
  const BuiltinSpec* candidate = builtin_spec(name, arity);
  return candidate != nullptr && candidate->shape == shape ? candidate
                                                           : nullptr;
}

const BuiltinSpec* reduction_builtin_spec(std::string_view name, size_t arity) {
  return shaped_builtin_spec(name, arity, BuiltinShapePolicy::Reduction);
}

ConstructorValue evaluate_constructor_builtin(
    const BuiltinSpec& spec, const std::vector<double>& arguments) {
  if (spec.shape != BuiltinShapePolicy::Constructor ||
      spec.constructor == BuiltinConstructor::None)
    throw std::logic_error("builtin is not a constructor");
  if (arguments.size() != spec.arity)
    throw std::invalid_argument("wrong number of arguments");
  const auto as_int = [&](size_t index) {
    return static_cast<int>(std::llround(arguments[index]));
  };
  const int n = as_int(0);
  const bool row =
      spec.constructor_container == FunctionContainerKind::RowVector;
  const bool array = spec.constructor_container == FunctionContainerKind::Array;
  const bool integer_result = spec.result == FunctionArgumentKind::Integer;

  const auto fn_name = [&](const char* int_arr, const char* arr,
                           const char* row_vec, const char* vec) {
    return integer_result ? int_arr : array ? arr : row ? row_vec : vec;
  };

  ConstructorValue result;
  const auto fill_unit = [&](size_t sz, int iv, double rv, int one_at) {
    if (integer_result) result.integers.assign(sz, iv);
    result.values.assign(sz, rv);
    if (one_at >= 0) {
      if (integer_result) result.integers[static_cast<size_t>(one_at)] = 1;
      result.values[static_cast<size_t>(one_at)] = 1.0;
    }
    result.dimensions = {n};
    return result;
  };
  using C = BuiltinConstructor;
  switch (spec.constructor) {
    case C::Zeros:
    case C::Ones: {
      const bool ones = spec.constructor == C::Ones;
      const char* fn = ones ? fn_name("ones_int_array", "ones_array",
                                      "ones_row_vector", "ones_vector")
                            : fn_name("zeros_int_array", "zeros_array",
                                      "zeros_row_vector", "zeros_vector");
      stanli::checks::check_nonnegative(fn, "size", n);
      return fill_unit(static_cast<size_t>(n), ones ? 1 : 0, ones ? 1.0 : 0.0,
                       -1);
    }
    case C::LinSpaced: {
      const char* fn = fn_name("linspaced_int_array", "linspaced_array",
                               "linspaced_row_vector", "linspaced_vector");
      stanli::checks::check_nonnegative(fn, "size", n);
      if (integer_result) {
        const int low = as_int(1);
        const int high = as_int(2);
        stanli::checks::check_greater_or_equal(fn, "high", high, low);
        result.dimensions = {n};
        if (n == 0) return result;
        // Exact match with Eigen::VectorXi::LinSpaced(n, low, high).
        const int eff_low = (n == 1) ? high : low;
        const int diff = high - eff_low;
        const int abs_diff = diff < 0 ? -diff : diff;
        const int multiplier = diff / (n <= 1 ? 1 : n - 1);
        const int denom = (abs_diff + 1) == 0 ? 1 : (abs_diff + 1);
        const int divisor = ((high >= eff_low ? n : -n) + diff) / denom;
        const bool use_divisor = n > 1 && (abs_diff + 1) < n;
        result.integers.resize(static_cast<size_t>(n));
        result.values.resize(static_cast<size_t>(n));
        for (int k = 0; k < n; ++k) {
          const int v =
              use_divisor ? eff_low + k / divisor : eff_low + k * multiplier;
          result.integers[static_cast<size_t>(k)] = v;
          result.values[static_cast<size_t>(k)] = static_cast<double>(v);
        }
        return result;
      }
      const double low = arguments[1];
      const double high = arguments[2];
      stanli::checks::check_finite(fn, "low", low);
      stanli::checks::check_finite(fn, "high", high);
      stanli::checks::check_greater_or_equal(fn, "high", high, low);
      result.dimensions = {n};
      if (n == 0) return result;
      // Exact match with Eigen::VectorXd::LinSpaced(n, low, high).
      const double eff_low = (n == 1) ? high : low;
      const int64_t size1 = (n == 1) ? 1 : (n - 1);
      const double step =
          (n == 1) ? 0.0 : (high - eff_low) / static_cast<double>(n - 1);
      const bool flip = std::fabs(high) < std::fabs(eff_low);
      result.values.resize(static_cast<size_t>(n));
      for (int64_t k = 0; k < n; ++k) {
        result.values[static_cast<size_t>(k)] =
            flip
                ? (k == 0 ? eff_low
                          : high - static_cast<double>(size1 - k) * step)
                : (k == size1 ? high : eff_low + static_cast<double>(k) * step);
      }
      return result;
    }
    case C::Identity: {
      stanli::checks::check_nonnegative("identity_matrix", "size", n);
      const int64_t nn = static_cast<int64_t>(n);
      result.values.assign(static_cast<size_t>(nn * nn), 0.0);
      for (int64_t k = 0; k < nn; ++k)
        result.values[static_cast<size_t>(k * nn + k)] = 1.0;
      result.dimensions = {nn, nn};
      return result;
    }
    case C::OneHot: {
      const char* fn = fn_name("one_hot_int_array", "one_hot_array",
                               "one_hot_row_vector", "one_hot_vector");
      const int k = as_int(1);
      stanli::checks::check_positive(fn, "size", n);
      stanli::checks::check_bounded(fn, "k", k, 1, n);
      return fill_unit(static_cast<size_t>(n), 0, 0.0, k - 1);
    }
    case C::UniformSimplex: {
      stanli::checks::check_positive("uniform_simplex", "size", n);
      return fill_unit(static_cast<size_t>(n), 0, 1.0 / static_cast<double>(n),
                       -1);
    }
    case C::None:
      break;
  }
  throw std::logic_error("unknown constructor builtin");
}

BuiltinSliceMap builtin_slice_map(const BuiltinSpec& spec,
                                  const BuiltinArgumentShape& input,
                                  const std::vector<int64_t>& indexes) {
  using K = FunctionContainerKind;
  using A = FunctionArgumentKind;
  using S = BuiltinSlice;
  if (spec.shape != BuiltinShapePolicy::SliceView || spec.slice == S::None)
    throw std::logic_error("builtin is not a slice");
  const char* function = slice_function_name(spec.slice);
  if (indexes.size() + 1 != spec.arity)
    throw std::invalid_argument("wrong number of arguments");
  const auto vec_s = slice_vector_shape;
  const auto mat_s = slice_matrix_shape;
  const S sl = spec.slice;
  if (sl == S::Head || sl == S::Tail || sl == S::Segment || sl == S::Reverse) {
    if (input.container != K::Vector && input.container != K::RowVector &&
        input.container != K::Array)
      throw std::invalid_argument(
          "argument is not a vector, row vector, or array");
    const bool array = input.container == K::Array;
    const int64_t outer = input.dimensions.front();
    if (sl == S::Reverse) return slice_along_outer(input, 0, outer, true);
    if (sl == S::Segment) {
      // The Eigen overload's checks name both bounds "n"; the std::vector
      // overload names them "i" and "i+n-1". Both throw std::domain_error.
      const int64_t from = indexes[0], count = indexes[1];
      check_segment_bound(array ? "i" : "n", from, outer);
      if (count != 0)
        check_segment_bound(array ? "i+n-1" : "n", from + count - 1, outer);
      return slice_along_outer(input, from - 1, count, false);
    }
    const int64_t count = indexes[0];
    if (count != 0)
      check_slice_index(function, count, outer,
                        array ? " for n" : " for size of n");
    return slice_along_outer(input, sl == S::Head ? 0 : outer - count, count,
                             false);
  }
  if (sl == S::Transpose) {
    if (input.container == K::Vector || input.container == K::RowVector)
      return slice_identity_map(vec_s(
          input.value, input.container == K::Vector ? K::RowVector : K::Vector,
          input.storage_size));
    if (input.container != K::Matrix)
      throw std::invalid_argument("needs a vector, row vector, or matrix");
    return slice_transpose_map(input.value, input.dimensions[1],
                               input.dimensions[0]);
  }
  if (sl == S::ToVector || sl == S::ToRowVector) {
    // Column-major flattening is the identity on every backend's storage.
    if (!slice_flat_source(input))
      throw std::invalid_argument(
          "argument is not a vector, row vector, matrix, or "
          "one-dimensional array");
    return slice_identity_map(
        vec_s(A::Real, sl == S::ToVector ? K::Vector : K::RowVector,
              input.storage_size));
  }
  if (sl == S::ToVectorArray || sl == S::ToRowVectorArray ||
      sl == S::ToArray2d) {
    if (input.container != K::Matrix)
      throw std::invalid_argument("expected a matrix");
    const bool columns = sl == S::ToVectorArray;
    const int64_t rows = input.dimensions[0], cols = input.dimensions[1];
    const K leaf = sl == S::ToArray2d ? K::Scalar
                   : columns          ? K::Vector
                                      : K::RowVector;
    auto map = slice_identity_map(make_function_shape(
        A::Real, K::Array, leaf, {columns ? cols : rows, columns ? rows : cols},
        input.storage_size));
    // Matrix inputs are column-major; outer-major column arrays share that
    // order while row arrays transpose.
    if (!columns) {
      map.kind = BuiltinSliceMap::Kind::Gather;
      for (int64_t i = 0; i < rows; ++i)
        for (int64_t j = 0; j < cols; ++j) map.gather.push_back(j * rows + i);
    }
    return map;
  }
  if (sl == S::ToMatrix) {
    if (spec.arity == 1) {
      if (input.container == K::Matrix) return slice_identity_map(input);
      if (input.container == K::Vector)
        return slice_identity_map(mat_s(A::Real, input.storage_size, 1, false));
      if (input.container == K::RowVector)
        return slice_identity_map(mat_s(A::Real, 1, input.storage_size, false));
      if (input.container != K::Array || input.dimensions.size() != 2 ||
          input.array_leaf == K::Matrix)
        throw std::invalid_argument("cannot convert this shape to a matrix");
      const bool vectors = input.array_leaf == K::Vector;
      const int64_t outer = input.dimensions[0];
      const int64_t width = outer == 0 ? 0 : input.dimensions[1];
      const int64_t rows = vectors ? width : outer;
      const int64_t cols = vectors ? outer : width;
      // Column vectors become columns; row vectors and scalar arrays become
      // rows. An empty outer array loses its suffix extent in Stan Math.
      return vectors ? slice_identity_map(mat_s(A::Real, rows, cols, false))
                     : slice_transpose_map(A::Real, rows, cols);
    }
    if (!slice_flat_source(input))
      throw std::invalid_argument(
          "argument is not a vector, row vector, matrix, or "
          "one-dimensional array");
    const bool array = input.container == K::Array;
    const int64_t rows = indexes[0], columns = indexes[1];
    const bool column_major = spec.arity == 3 || indexes[2] != 0;
    // Stan Math leaves negative extents whose product still matches to
    // Eigen's undefined behavior; reject them as a size domain error.
    stanli::checks::check_nonnegative(function, "rows", rows);
    stanli::checks::check_nonnegative(function, "columns", columns);
    const bool mat_sz = !column_major && array;
    stanli::checks::check_size_match(
        mat_sz ? "to_matrix"
               : (array ? "to_matrix(array)" : "to_matrix(matrix)"),
        "rows * columns", rows * columns,
        mat_sz ? "matrix size" : "vector size", input.storage_size);
    return column_major
               ? slice_identity_map(mat_s(A::Real, rows, columns, false))
               : slice_transpose_map(A::Real, rows, columns);
  }
  if (sl == S::ToArray1d) {
    const auto res = [&](A value) {
      return slice_identity_map(make_function_shape(value, K::Array, K::Scalar,
                                                    {input.storage_size},
                                                    input.storage_size));
    };
    if (is_eigen_shape(input)) return res(A::Real);
    if (input.container != K::Array || input.array_leaf != K::Scalar)
      throw std::invalid_argument(
          "argument is not a vector, row vector, matrix, or scalar array");
    // Stan flattens arrays row-major (leftmost index slowest), matching
    // outer-major storage directly.
    return res(input.value);
  }
  if (sl == S::RepVector || sl == S::RepRowVector) {
    if (input.container != K::Scalar)
      throw std::invalid_argument("needs a scalar fill value");
    const int64_t count = indexes[0];
    // Stan Math's rep_row_vector reuses rep_vector's own check name.
    stanli::checks::check_nonnegative("rep_vector", "n", count);
    return slice_strided_map(
        0, 0, count,
        vec_s(A::Real, sl == S::RepVector ? K::Vector : K::RowVector, count));
  }
  if (sl == S::RepMatrix) {
    if (spec.arity == 3) {
      if (input.container != K::Scalar)
        throw std::invalid_argument("needs a scalar fill value");
      const int64_t rows = indexes[0], columns = indexes[1];
      stanli::checks::check_nonnegative(function, "rows", rows);
      stanli::checks::check_nonnegative(function, "cols", columns);
      auto res = mat_s(A::Real, rows, columns, true);
      const int64_t cnt = res.storage_size;
      return slice_strided_map(0, 0, cnt, std::move(res));
    }
    const int64_t count = indexes[0];
    const bool by_rows = input.container == K::RowVector;
    if (!by_rows && input.container != K::Vector)
      throw std::invalid_argument("needs a vector or row vector");
    stanli::checks::check_nonnegative(function, by_rows ? "rows" : "cols",
                                      count);
    const int64_t rows = by_rows ? count : input.storage_size;
    const int64_t columns = by_rows ? input.storage_size : count;
    BuiltinSliceMap map;
    map.kind = BuiltinSliceMap::Kind::Gather;
    map.result = mat_s(A::Real, rows, columns, true);
    map.count = map.result.storage_size;
    map.gather.reserve(static_cast<size_t>(map.count));
    // Column-major result: a column vector repeats across columns (source
    // cell k % rows), a row vector repeats down each column (cell k / rows).
    for (int64_t cell = 0; cell < map.count; ++cell)
      map.gather.push_back(by_rows ? cell / rows : cell % rows);
    return map;
  }
  if (sl == S::RepArray) {
    static constexpr const char* kExtentNames[3][3] = {
        {"n", nullptr, nullptr},
        {"rows", "cols", nullptr},
        {"shelves", "rows", "cols"}};
    const size_t extents = indexes.size();
    if (extents < 1 || extents > 3)
      throw std::invalid_argument("unsupported rep_array arity");
    int64_t copies = 1;
    std::vector<int64_t> dimensions;
    dimensions.reserve(extents + input.dimensions.size());
    for (size_t k = 0; k < extents; ++k) {
      stanli::checks::check_nonnegative(function, kExtentNames[extents - 1][k],
                                        indexes[k]);
      copies = checked_slice_product(copies, indexes[k]);
      dimensions.push_back(indexes[k]);
    }
    if (input.container != K::Scalar)
      dimensions.insert(dimensions.end(), input.dimensions.begin(),
                        input.dimensions.end());
    const K leaf =
        input.container == K::Array ? input.array_leaf : input.container;
    const int64_t width = input.storage_size;
    BuiltinSliceMap map;
    map.count = checked_slice_product(copies, width);
    map.result = make_function_shape(input.value, K::Array, leaf,
                                     std::move(dimensions), map.count);
    map.kind = BuiltinSliceMap::Kind::Gather;
    map.gather.reserve(static_cast<size_t>(map.count));
    // In outer-major storage the element tiles as whole chunks.
    for (int64_t cell = 0; cell < map.count; ++cell)
      map.gather.push_back(cell % width);
    return map;
  }

  if (input.container != K::Matrix)
    throw std::invalid_argument("needs a matrix");
  const int64_t rows = input.dimensions[0], cols = input.dimensions[1];
  switch (sl) {
    case S::Col: {
      const int64_t j = indexes[0];
      check_slice_index(function, j, cols, " for columns of j");
      return slice_contig_map((j - 1) * rows, rows,
                              vec_s(input.value, K::Vector, rows));
    }
    case S::Row: {
      const int64_t i = indexes[0];
      check_slice_index(function, i, rows, " for rows of i");
      return slice_strided_map(i - 1, rows, cols,
                               vec_s(input.value, K::RowVector, cols));
    }
    case S::SubCol: {
      const int64_t i = indexes[0], j = indexes[1], count = indexes[2];
      check_slice_index(function, i, rows, " for rows of i");
      // Stan Math leaves a negative count to Eigen's undefined behavior;
      // reject it through the same domain_error a size check raises.
      stanli::checks::check_nonnegative(function, "nrows", count);
      if (count > 0)
        check_slice_index(function, i + count - 1, rows,
                          " for rows of i+nrows-1");
      check_slice_index(function, j, cols, " for columns of j");
      return slice_contig_map((j - 1) * rows + i - 1, count,
                              vec_s(input.value, K::Vector, count));
    }
    case S::SubRow: {
      const int64_t i = indexes[0], j = indexes[1], count = indexes[2];
      check_slice_index(function, i, rows, " for rows of i");
      check_slice_index(function, j, cols, " for columns of j");
      stanli::checks::check_nonnegative(function, "ncols", count);
      if (count > 0)
        check_slice_index(function, j + count - 1, cols,
                          " for columns of j+ncols-1");
      return slice_strided_map((j - 1) * rows + i - 1, rows, count,
                               vec_s(input.value, K::RowVector, count));
    }
    case S::Block: {
      const int64_t i = indexes[0], j = indexes[1];
      const int64_t height = indexes[2], columns = indexes[3];
      stanli::checks::check_nonnegative(function, "nrows", height);
      stanli::checks::check_nonnegative(function, "ncols", columns);
      check_slice_index(function, i, rows, " for rows of i");
      check_slice_index(function, i + height - 1, rows,
                        " for rows of i+nrows-1");
      check_slice_index(function, j, cols, " for columns of j");
      check_slice_index(function, j + columns - 1, cols,
                        " for columns of j+ncols-1");
      BuiltinSliceMap map;
      map.kind = BuiltinSliceMap::Kind::Gather;
      map.count = height * columns;
      map.gather.reserve(static_cast<size_t>(map.count));
      for (int64_t c = 0; c < columns; ++c)
        for (int64_t k = 0; k < height; ++k)
          map.gather.push_back((j - 1 + c) * rows + i - 1 + k);
      map.result = mat_s(input.value, height, columns, false);
      return map;
    }
    case S::Diagonal: {
      const int64_t count = std::min(rows, cols);
      return slice_strided_map(0, rows + 1, count,
                               vec_s(input.value, K::Vector, count));
    }
    default:
      break;
  }
  throw std::logic_error("unknown slice builtin");
}

BuiltinSliceMap builtin_append_map(const BuiltinSpec& spec,
                                   const BuiltinArgumentShape& lhs,
                                   const BuiltinArgumentShape& rhs) {
  if (spec.shape != BuiltinShapePolicy::SliceView ||
      !builtin_slice_is_append(spec.slice))
    throw std::logic_error("builtin is not an append");
  const char* function = slice_function_name(spec.slice);
  const int64_t left = lhs.storage_size;
  const int64_t total = left + rhs.storage_size;

  if (spec.slice == BuiltinSlice::AppendArray) {
    if (lhs.container != FunctionContainerKind::Array ||
        rhs.container != FunctionContainerKind::Array ||
        lhs.dimensions.size() != rhs.dimensions.size() ||
        lhs.array_leaf != rhs.array_leaf)
      throw std::invalid_argument("arguments must be arrays of the same rank");
    const int64_t left_outer = lhs.dimensions[0];
    const int64_t right_outer = rhs.dimensions[0];
    // Stan Math compares element geometry only when both sides contain an
    // element; an empty side contributes no value whose shape could
    // disagree, and the nonempty side supplies the result's suffix.
    if (left_outer != 0 && right_outer != 0)
      for (size_t d = 1; d < lhs.dimensions.size(); ++d)
        stanli::checks::check_size_match(function, "shape of x",
                                         lhs.dimensions[d], "shape of y",
                                         rhs.dimensions[d]);
    std::vector<int64_t> dimensions =
        left_outer == 0 && right_outer != 0 ? rhs.dimensions : lhs.dimensions;
    dimensions[0] = left_outer + right_outer;
    const FunctionArgumentKind value =
        lhs.value == FunctionArgumentKind::Integer &&
                rhs.value == FunctionArgumentKind::Integer
            ? FunctionArgumentKind::Integer
            : FunctionArgumentKind::Real;
    return slice_contig_map(
        0, total,
        make_function_shape(value, FunctionContainerKind::Array, lhs.array_leaf,
                            std::move(dimensions), total));
  }

  if (lhs.container == FunctionContainerKind::Scalar &&
      rhs.container == FunctionContainerKind::Scalar)
    throw std::invalid_argument(
        "needs a vector, row vector, or matrix argument");
  const AppendBlock a = append_block(lhs);
  const AppendBlock b = append_block(rhs);
  const auto is_s_or = [&](const BuiltinArgumentShape& s,
                           FunctionContainerKind k) {
    return s.container == FunctionContainerKind::Scalar || s.container == k;
  };
  if (spec.slice == BuiltinSlice::AppendCol) {
    stanli::checks::check_size_match(function, "rows of A", a.rows, "rows of B",
                                     b.rows);
    // Column-major storage makes adding columns a plain concatenation.
    const bool row_result = is_s_or(lhs, FunctionContainerKind::RowVector) &&
                            is_s_or(rhs, FunctionContainerKind::RowVector);
    return slice_contig_map(
        0, total,
        row_result ? slice_vector_shape(FunctionArgumentKind::Real,
                                        FunctionContainerKind::RowVector, total)
                   : slice_matrix_shape(FunctionArgumentKind::Real, a.rows,
                                        a.columns + b.columns));
  }
  stanli::checks::check_size_match(function, "columns of A", a.columns,
                                   "columns of B", b.columns);
  const bool vector_result = is_s_or(lhs, FunctionContainerKind::Vector) &&
                             is_s_or(rhs, FunctionContainerKind::Vector);
  BuiltinArgumentShape result =
      vector_result ? slice_vector_shape(FunctionArgumentKind::Real,
                                         FunctionContainerKind::Vector, total)
                    : slice_matrix_shape(FunctionArgumentKind::Real,
                                         a.rows + b.rows, a.columns);
  if (a.columns <= 1) {
    // One column: stacking rows is itself a plain concatenation.
    return slice_contig_map(0, total, std::move(result));
  }
  // Column-major operands interleave one column at a time.
  BuiltinSliceMap map;
  map.count = total;
  map.result = std::move(result);
  map.kind = BuiltinSliceMap::Kind::Gather;
  map.gather.reserve(static_cast<size_t>(total));
  for (int64_t column = 0; column < a.columns; ++column) {
    for (int64_t k = 0; k < a.rows; ++k)
      map.gather.push_back(column * a.rows + k);
    for (int64_t k = 0; k < b.rows; ++k)
      map.gather.push_back(left + column * b.rows + k);
  }
  return map;
}

BuiltinGroupedDotMap builtin_grouped_dot_map(const BuiltinSpec& spec,
                                             const BuiltinArgumentShape& lhs,
                                             const BuiltinArgumentShape& rhs) {
  if (spec.shape != BuiltinShapePolicy::GroupedReduction ||
      (spec.slice != BuiltinSlice::ColumnsDot &&
       spec.slice != BuiltinSlice::RowsDot))
    throw std::invalid_argument("descriptor is not a grouped reduction");
  const auto eigen_block = [](const BuiltinArgumentShape& shape) {
    if (shape.container == FunctionContainerKind::Scalar ||
        shape.container == FunctionContainerKind::Array)
      throw std::invalid_argument(
          "argument must be a matrix, vector, or row vector");
    return append_block(shape);
  };
  const AppendBlock a = eigen_block(lhs);
  const AppendBlock b = eigen_block(rhs);
  const bool cols = spec.slice == BuiltinSlice::ColumnsDot;
  if (spec.arity == 2 && (a.rows != b.rows || a.columns != b.columns)) {
    // Stan Math's own size validation. The AoS reverse-mode overload the
    // model block instantiates passes "check_matching_dims" itself as
    // columns_dot_product's function name; rows_dot_product uses its own.
    throw std::invalid_argument(matrix_dims_mismatch_message(
        cols ? "check_matching_dims" : "rows_dot_product", "v1", lhs, "v2",
        rhs));
  }
  const int64_t groups = cols ? a.columns : a.rows;
  return {groups, cols ? a.rows : a.columns, cols ? a.rows : 1,
          cols ? 1 : a.rows,
          slice_vector_shape(FunctionArgumentKind::Real,
                             cols ? FunctionContainerKind::RowVector
                                  : FunctionContainerKind::Vector,
                             groups)};
}

BuiltinMatrixMap builtin_matrix_map(
    const BuiltinSpec& spec, const std::vector<BuiltinArgumentShape>& shapes) {
  using M = BuiltinMatrixOp;
  using K = FunctionContainerKind;
  using A = FunctionArgumentKind;
  if (spec.shape != BuiltinShapePolicy::MatrixOp || spec.matrix_op == M::None ||
      shapes.size() != spec.arity)
    throw std::invalid_argument("descriptor is not a matrix operation");
  const BuiltinArgumentShape& a = shapes[0];
  const auto mat_s = [](int64_t rows, int64_t cols) {
    return slice_matrix_shape(A::Real, rows, cols, true);
  };
  const auto vec_s = [](int64_t size) {
    return slice_vector_shape(A::Real, K::Vector, size);
  };
  const auto req_mat = [&](const BuiltinArgumentShape& shape) {
    if (shape.container != K::Matrix)
      throw std::invalid_argument("needs a matrix");
    return AppendBlock{shape.dimensions[0], shape.dimensions[1]};
  };
  const auto req_sq = [&](const BuiltinArgumentShape& shape) {
    const AppendBlock block = req_mat(shape);
    if (block.rows != block.columns)
      throw std::invalid_argument("needs a square matrix");
    return block.rows;
  };
  BuiltinMatrixMap map;
  const M op = spec.matrix_op;
  switch (op) {
    case M::CholeskyDecompose:
    case M::MatrixExp:
    case M::Inverse:
    case M::InverseSpd:
    case M::EigenvectorsSym: {
      const int64_t n = req_sq(a);
      map.idata = {n};
      map.result = mat_s(n, n);
      if (op == M::InverseSpd) map.active_variant = 1;
      return map;
    }
    case M::LogDeterminant:
    case M::Determinant:
    case M::LogDeterminantSpd:
      map.idata = {req_sq(a)};
      if (op != M::LogDeterminant) map.active_variant = kMatrixActiveForward;
      map.result = real_scalar_shape();
      return map;
    case M::EigenvaluesSym: {
      const int64_t n = req_sq(a);
      map.idata = {n};
      map.result = vec_s(n);
      return map;
    }
    case M::Crossprod:
    case M::MultiplyLowerTriSelfTranspose: {
      const AppendBlock block = req_mat(a);
      const int64_t n = op == M::Crossprod ? block.columns : block.rows;
      map.idata = {block.rows, block.columns};
      map.result = mat_s(n, n);
      map.active_variant = 1;
      return map;
    }
    case M::DiagMatrix:
      if (a.container != K::Vector && a.container != K::RowVector)
        throw std::invalid_argument("needs a vector");
      map.result = mat_s(a.storage_size, a.storage_size);
      return map;
    case M::AddDiag: {
      const AppendBlock block = req_mat(a);
      const BuiltinArgumentShape& d = shapes[1];
      const bool scalar = d.container == K::Scalar;
      if (!scalar && d.container != K::Vector && d.container != K::RowVector)
        throw std::invalid_argument("diagonal must be a scalar or vector");
      if (!scalar && d.storage_size != std::min(block.rows, block.columns))
        throw std::invalid_argument("diagonal length mismatch");
      map.idata = {block.rows, block.columns};
      map.variant = scalar ? 1 : 0;
      map.result = mat_s(block.rows, block.columns);
      return map;
    }
    case M::QuadForm:
    case M::QuadFormSym: {
      const int64_t n = req_sq(a);
      const BuiltinArgumentShape& b = shapes[1];
      const bool b_matrix = b.container == K::Matrix;
      if (!b_matrix && b.container != K::Vector)
        throw std::invalid_argument(
            "second argument is not a matrix or vector");
      const int64_t rb = b_matrix ? b.dimensions[0] : b.storage_size;
      const int64_t m = b_matrix ? b.dimensions[1] : 1;
      if (rb != n)
        throw std::invalid_argument("Columns of A (" + std::to_string(n) +
                                    ") and Rows of B (" + std::to_string(rb) +
                                    ") must match in size");
      map.idata = {n, m};
      // Bit 0 is the operand shape; the backend's active bit picks
      // stan-math's other association of the same vector product.
      map.variant = b_matrix ? 0 : 1;
      map.active_variant = 2;
      map.result = b_matrix ? mat_s(m, m) : real_scalar_shape();
      return map;
    }
    case M::Chol2inv:
    case M::MatrixPower: {
      const int64_t n = req_sq(a);
      map.idata = {n};
      map.active_variant = kMatrixActiveForward;
      map.result = mat_s(n, n);
      return map;
    }
    case M::GeneralizedInverse:
    case M::QrQ:
    case M::QrR:
    case M::QrThinQ:
    case M::QrThinR: {
      const auto [m, n] = req_mat(a);
      const int64_t k = std::min(m, n);
      map.idata = {m, n};
      map.active_variant = kMatrixActiveForward;
      const int64_t rr = op == M::GeneralizedInverse ? n
                         : op == M::QrThinR          ? k
                                                     : m;
      const int64_t rc = op == M::GeneralizedInverse || op == M::QrQ ? m
                         : op == M::QrThinQ                          ? k
                                                                     : n;
      map.result = mat_s(rr, rc);
      return map;
    }
    case M::Qr:
    case M::QrThin:
    case M::EigendecomposeSym:
    case M::Svd:
    case M::SingularValues:
    case M::SvdU:
    case M::SvdV: {
      const AppendBlock block = op == M::EigendecomposeSym
                                    ? AppendBlock{req_sq(a), req_sq(a)}
                                    : req_mat(a);
      const int64_t m = block.rows, n = block.columns, k = std::min(m, n);
      map.idata = {m, n};
      map.active_variant = kMatrixActiveForward;
      // Stan Math returns every result empty for an empty argument.
      const bool empty = m == 0 || n == 0;
      const auto mat = [&](int64_t r, int64_t c) {
        return empty ? mat_s(0, 0) : mat_s(r, c);
      };
      const auto vec = [&](int64_t sz) { return vec_s(empty ? 0 : sz); };
      if (op == M::Qr) {
        map.parts = {mat(m, m), mat(m, n)};
      } else if (op == M::QrThin) {
        map.parts = {mat(m, k), mat(k, n)};
      } else if (op == M::EigendecomposeSym) {
        map.parts = {mat(n, n), vec(n)};
      } else {
        map.parts = {mat(m, k), vec(k), mat(n, k)};
        if (op == M::SingularValues) {
          map.variant = kSvdModeValues;
          map.select_part = 1;
        } else if (op == M::SvdU) {
          map.variant = kSvdModeU;
          map.select_part = 0;
        } else if (op == M::SvdV) {
          map.variant = kSvdModeV;
          map.select_part = 2;
        }
      }
      int64_t total = 0;
      for (const BuiltinArgumentShape& part : map.parts)
        total += part.storage_size;
      map.result = vec_s(total);
      return map;
    }
    case M::MatrixExpMultiply:
    case M::ScaleMatrixExpMultiply: {
      const bool scaled = op == M::ScaleMatrixExpMultiply;
      const auto [ar, ac] = req_mat(shapes[scaled ? 1 : 0]);
      const auto [br, bc] = req_mat(shapes[scaled ? 2 : 1]);
      map.idata = {ar, ac, br, bc};
      map.active_variant = kMatrixActiveForward;
      map.result = mat_s(ar, bc);
      return map;
    }
    case M::TraceDot:
    case M::Trace:
    case M::Norm1:
    case M::Norm2:
    case M::Distance:
    case M::IncBeta:
    case M::InvIncBeta:
    case M::Hypergeometric2F1:
    case M::Hypergeometric3F2:
    case M::HypergeometricPFq: {
      if (op == M::TraceDot) {
        const auto [lr, lc] = req_mat(a);
        const auto [rr, rc] = req_mat(shapes[1]);
        map.idata = {lr, lc, rr, rc};
      } else if (op == M::Trace) {
        const auto [mr, mc] = req_mat(a);
        map.idata = {mr, mc};
      }
      map.active_variant = kMatrixActiveForward;
      map.result = real_scalar_shape();
      return map;
    }
    case M::LogMix: {
      const BuiltinArgumentShape& lam = shapes[1];
      const bool vec_arr =
          lam.container == K::Array && lam.array_depth == 1 &&
          (lam.array_leaf == K::Vector || lam.array_leaf == K::RowVector);
      if (!vec_arr && lam.container != K::Vector &&
          lam.container != K::RowVector &&
          !(lam.container == K::Array && lam.array_depth == 1 &&
            lam.array_leaf == K::Scalar))
        throw std::invalid_argument("second argument is not a vector");
      map.idata =
          vec_arr ? std::vector<int64_t>{lam.dimensions[0], lam.dimensions[1]}
                  : std::vector<int64_t>{-1, lam.storage_size};
      map.active_variant = kMatrixActiveForward;
      map.result = real_scalar_shape();
      return map;
    }
    case M::HmmMarginal:
    case M::HmmHiddenStateProb: {
      const auto [wr, wc] = req_mat(a);
      map.idata = {wr, wc};
      map.active_variant = kMatrixActiveForward;
      map.result = op == M::HmmMarginal ? real_scalar_shape() : mat_s(wr, wc);
      return map;
    }
    case M::Quantile: {
      const BuiltinArgumentShape& probs = shapes[1];
      const bool many = probs.container == K::Array;
      map.idata = {many ? 1 : 0};
      map.result =
          many ? make_function_shape(A::Real, K::Array, K::Scalar,
                                     {probs.storage_size}, probs.storage_size)
               : real_scalar_shape();
      return map;
    }
    case M::None:
      break;
  }
  throw std::invalid_argument("descriptor is not a matrix operation");
}

BuiltinProductMap builtin_product_map(const BuiltinArgumentShape& a,
                                      const BuiltinArgumentShape& b) {
  using Kind = FunctionContainerKind;
  const auto shaped = [](FunctionContainerKind container,
                         std::vector<int64_t> dimensions, int64_t size) {
    return make_function_shape(FunctionArgumentKind::Real, container,
                               FunctionContainerKind::Scalar,
                               std::move(dimensions), size);
  };
  const auto mismatch = [](const char* name1, int64_t columns,
                           const char* name2, int64_t rows) {
    throw StanMathError("multiply: Columns of " + std::string(name1) + " (" +
                        std::to_string(columns) + ") and Rows of " + name2 +
                        " (" + std::to_string(rows) + ") must match in size");
  };
  const auto finish = [](BuiltinProductMap::Kind kind, int64_t m, int64_t k,
                         int64_t n, BuiltinArgumentShape result) {
    return BuiltinProductMap{kind, m, k, n, std::move(result)};
  };
  if (a.container == Kind::Scalar || b.container == Kind::Scalar)
    return finish(BuiltinProductMap::Kind::ScalarScale, 0, 0, 0,
                  a.container == Kind::Scalar ? b : a);
  if (a.container == Kind::Matrix && b.container == Kind::Vector) {
    if (a.dimensions[1] != b.storage_size)
      mismatch("m1", a.dimensions[1], "m2", b.storage_size);
    return finish(BuiltinProductMap::Kind::MatVec, a.dimensions[0],
                  a.dimensions[1], 1,
                  shaped(Kind::Vector, {a.dimensions[0]}, a.dimensions[0]));
  }
  if (a.container == Kind::Matrix && b.container == Kind::Matrix) {
    if (a.dimensions[1] != b.dimensions[0])
      mismatch("m1", a.dimensions[1], "m2", b.dimensions[0]);
    const int64_t m = a.dimensions[0], n = b.dimensions[1];
    return finish(BuiltinProductMap::Kind::Gemm, m, a.dimensions[1], n,
                  shaped(Kind::Matrix, {m, n}, checked_slice_product(m, n)));
  }
  if (a.container == Kind::RowVector && b.container == Kind::Matrix) {
    if (a.storage_size != b.dimensions[0])
      mismatch("m1", a.storage_size, "m2", b.dimensions[0]);
    return finish(BuiltinProductMap::Kind::Gemm, 1, a.storage_size,
                  b.dimensions[1],
                  shaped(Kind::RowVector, {b.dimensions[1]}, b.dimensions[1]));
  }
  if (a.container == Kind::Vector && b.container == Kind::RowVector) {
    const int64_t m = a.storage_size, n = b.storage_size;
    return finish(BuiltinProductMap::Kind::Outer, m, 1, n,
                  shaped(Kind::Matrix, {m, n}, checked_slice_product(m, n)));
  }
  if (a.container == Kind::RowVector && b.container == Kind::Vector) {
    if (a.storage_size != b.storage_size)
      mismatch("rv", a.storage_size, "v", b.storage_size);
    return finish(BuiltinProductMap::Kind::Inner, 1, a.storage_size, 1,
                  real_scalar_shape());
  }
  throw std::invalid_argument(
      "needs scalar, vector, row_vector, or matrix operands");
}

BuiltinSolveMap builtin_solve_map(const BuiltinSpec& spec,
                                  const BuiltinArgumentShape& a,
                                  const BuiltinArgumentShape& b) {
  using Kind = FunctionContainerKind;
  if (spec.shape != BuiltinShapePolicy::Solve ||
      spec.solve == BuiltinSolveKind::None)
    throw std::invalid_argument("descriptor is not a solve");
  const BuiltinArgumentShape& divisor = spec.solve_left ? a : b;
  const BuiltinArgumentShape& dividend = spec.solve_left ? b : a;
  if (divisor.container != Kind::Matrix ||
      divisor.dimensions[0] != divisor.dimensions[1])
    throw std::invalid_argument("requires a square matrix divisor");
  const bool left = spec.solve_left;
  const int64_t order = divisor.dimensions[0];
  int64_t columns = 1;
  // left: divisor \ dividend (vector or matrix, order rows).
  // right: dividend / divisor (row_vector or matrix, order columns).
  if (dividend.container == (left ? Kind::Vector : Kind::RowVector)) {
    if (dividend.storage_size != order)
      throw std::invalid_argument(left ? "right-hand side size mismatch"
                                       : "left-hand side size mismatch");
  } else if (dividend.container == Kind::Matrix) {
    if (dividend.dimensions[left ? 0 : 1] != order)
      throw std::invalid_argument(left ? "right-hand side size mismatch"
                                       : "left-hand side size mismatch");
    columns = dividend.dimensions[left ? 1 : 0];
  } else {
    throw std::invalid_argument(left ? "needs a vector or matrix dividend"
                                     : "needs a row_vector or matrix dividend");
  }
  return BuiltinSolveMap{order, columns, dividend};
}

std::vector<int64_t> builtin_shape_query(const BuiltinSpec& spec,
                                         const BuiltinArgumentShape& shape) {
  if (spec.shape != BuiltinShapePolicy::ShapeQuery ||
      spec.shape_query == BuiltinShapeQueryKind::None)
    throw std::invalid_argument("descriptor is not a shape query");
  switch (spec.shape_query) {
    case BuiltinShapeQueryKind::Dims: {
      // Stan Math's dims() pushes rows and columns for any Eigen value, so
      // a vector leaf contributes {n, 1} and a row vector {1, n} -- two
      // entries, not the one its storage rank suggests (CmdStan prints
      // dims(vector[5]) as [5,1]).
      const FunctionContainerKind leaf =
          shape.container == FunctionContainerKind::Array ? shape.array_leaf
                                                          : shape.container;
      const size_t leaf_rank = function_leaf_rank(leaf);
      std::vector<int64_t> extents(
          shape.dimensions.begin(),
          shape.dimensions.end() - (std::ptrdiff_t)leaf_rank);
      const auto* leaf_extents =
          shape.dimensions.data() + (shape.dimensions.size() - leaf_rank);
      // Stan Math recurses into x[0], so an empty array ends the list.
      for (size_t d = 0; d < extents.size(); ++d)
        if (extents[d] == 0) {
          extents.resize(d + 1);
          return extents;
        }
      switch (leaf) {
        case FunctionContainerKind::Vector:
          extents.push_back(leaf_extents[0]);
          extents.push_back(1);
          break;
        case FunctionContainerKind::RowVector:
          extents.push_back(1);
          extents.push_back(leaf_extents[0]);
          break;
        case FunctionContainerKind::Matrix:
          extents.push_back(leaf_extents[0]);
          extents.push_back(leaf_extents[1]);
          break;
        default:
          break;
      }
      return extents;
    }
    case BuiltinShapeQueryKind::NumElements:
      return {shape.storage_size};
    case BuiltinShapeQueryKind::Size:
      return {shape.container == FunctionContainerKind::Array
                  ? shape.dimensions.front()
                  : shape.storage_size};
    case BuiltinShapeQueryKind::Rows:
    case BuiltinShapeQueryKind::Cols: {
      const bool rows = spec.shape_query == BuiltinShapeQueryKind::Rows;
      switch (shape.container) {
        case FunctionContainerKind::Matrix:
          return {shape.dimensions[rows ? 0 : 1]};
        case FunctionContainerKind::Vector:
          return {rows ? shape.storage_size : 1};
        case FunctionContainerKind::RowVector:
          return {rows ? 1 : shape.storage_size};
        case FunctionContainerKind::Array:
          throw std::invalid_argument("is undefined for an array value");
        case FunctionContainerKind::Scalar:
          break;
      }
      throw std::invalid_argument("needs a matrix or vector");
    }
    case BuiltinShapeQueryKind::None:
      break;
  }
  throw std::invalid_argument("descriptor is not a shape query");
}

int evaluate_predicate_builtin(const BuiltinSpec& spec, double lhs,
                               double rhs) {
  if (spec.shape != BuiltinShapePolicy::Predicate ||
      spec.predicate == BuiltinPredicate::None)
    throw std::invalid_argument("descriptor is not a predicate");
  switch (spec.predicate) {
    case BuiltinPredicate::Eq:
      return lhs == rhs;
    case BuiltinPredicate::Neq:
      return lhs != rhs;
    case BuiltinPredicate::Lt:
      return lhs < rhs;
    case BuiltinPredicate::Lte:
      return lhs <= rhs;
    case BuiltinPredicate::Gt:
      return lhs > rhs;
    case BuiltinPredicate::Gte:
      return lhs >= rhs;
    case BuiltinPredicate::And:
      return lhs != 0.0 && rhs != 0.0;
    case BuiltinPredicate::Or:
      return lhs != 0.0 || rhs != 0.0;
    case BuiltinPredicate::Negation:
      return lhs == 0.0;
    case BuiltinPredicate::IsNan:
      return std::isnan(lhs);
    case BuiltinPredicate::IsInf:
      return std::isinf(lhs);
    case BuiltinPredicate::IntStep:
      return lhs > 0.0;
    case BuiltinPredicate::None:
      break;
  }
  throw std::invalid_argument("descriptor is not a predicate");
}

int evaluate_integer_binary_builtin(const BuiltinSpec& spec, int lhs, int rhs) {
  if (spec.arity != 2 || spec.result != FunctionArgumentKind::Integer ||
      !builtin_argument_is_integer(spec, 0) ||
      !builtin_argument_is_integer(spec, 1))
    throw std::logic_error("builtin is not an integer binary function");
  return evaluate_integer_binary_builtin(spec.opcode, lhs, rhs);
}

int evaluate_integer_binary_builtin(uint16_t opcode, int lhs, int rhs) {
  switch (opcode) {
    case OP_ADD:
      return int_arith(IntOp::Add, lhs, rhs);
    case OP_SUB:
      return int_arith(IntOp::Sub, lhs, rhs);
    case OP_MUL:
      return int_arith(IntOp::Mul, lhs, rhs);
    case OP_DIV:
      return int_arith(IntOp::Div, lhs, rhs);
    case OP_CHOOSE:
      return stanli::cold_choose(lhs, rhs);
    default:
      throw std::logic_error("integer binary builtin has no evaluator");
  }
}

int evaluate_integer_unary_builtin(const BuiltinSpec& spec, int value) {
  if (spec.arity != 1 || spec.result != FunctionArgumentKind::Integer ||
      !builtin_argument_is_integer(spec, 0))
    throw std::logic_error("builtin is not an integer unary function");
  switch (spec.opcode) {
    case OP_NEG:
      return int_negate(value);
    case OP_ABS:
      return int_abs(value);
    case OP_TO_INT:
      return value;
    default:
      throw std::logic_error("integer unary builtin has no evaluator");
  }
}

int evaluate_real_to_integer_builtin(const BuiltinSpec& spec, double value) {
  if (spec.opcode != OP_TO_INT || builtin_argument_is_integer(spec, 0))
    throw std::logic_error("builtin is not a real-to-integer function");
  stanli::checks::check_bounded("to_int", "x", value,
                                std::numeric_limits<int>::min(),
                                std::numeric_limits<int>::max());
  return static_cast<int>(value);
}

}  // namespace stanli
