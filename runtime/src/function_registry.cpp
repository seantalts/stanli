#include <stanli/function_registry.hpp>
#include <stanli/mir.hpp>

#include <iterator>
#include <stdexcept>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace stanli {
namespace {

using Overloads = std::vector<const FunctionSpec*>;

struct FunctionRegistryIndex {
  std::unordered_map<std::string_view, Overloads> by_name;
  std::array<std::vector<const FunctionSpec*>, 2> by_family;

  FunctionRegistryIndex() {
    by_name.reserve(function_specs().size());
    for (const FunctionSpec& spec : function_specs()) {
      by_name[spec.name].push_back(&spec);
      by_family[spec.family() == FunctionFamily::Builtin ? 0 : 1].push_back(
          &spec);
    }
  }
};

const FunctionRegistryIndex& function_registry_index() {
  static const FunctionRegistryIndex index;
  return index;
}

const Overloads& overloads(std::string_view name) {
  static const Overloads none;
  const auto& by_name = function_registry_index().by_name;
  const auto found = by_name.find(name);
  return found == by_name.end() ? none : found->second;
}

size_t family_index(FunctionFamily family) {
  return family == FunctionFamily::Builtin ? 0 : 1;
}

constexpr BuiltinSpec real_binary_builtin(uint16_t opcode) {
  return {opcode,
          2,
          {BuiltinArgumentKind::Real, BuiltinArgumentKind::Real},
          FunctionArgumentKind::Real,
          BuiltinShapePolicy::Elementwise,
          BuiltinCompatibilityPolicy::LogicalShape,
          0x3};
}

constexpr BuiltinSpec mixed_binary_builtin(uint16_t opcode, bool int_first) {
  return {
      opcode,
      2,
      {int_first ? BuiltinArgumentKind::Integer : BuiltinArgumentKind::Real,
       int_first ? BuiltinArgumentKind::Real : BuiltinArgumentKind::Integer},
      FunctionArgumentKind::Real,
      BuiltinShapePolicy::Elementwise,
      BuiltinCompatibilityPolicy::LaneCount,
      static_cast<uint8_t>(int_first ? 0x2 : 0x1)};
}

constexpr BuiltinSpec integer_binary_builtin(uint16_t opcode) {
  return {opcode,
          2,
          {BuiltinArgumentKind::Integer, BuiltinArgumentKind::Integer},
          FunctionArgumentKind::Integer,
          BuiltinShapePolicy::Elementwise,
          BuiltinCompatibilityPolicy::LogicalShape,
          0};
}

constexpr BuiltinSpec integer_unary_builtin(uint16_t opcode) {
  return {opcode,
          1,
          {BuiltinArgumentKind::Integer, BuiltinArgumentKind::Integer},
          FunctionArgumentKind::Integer,
          BuiltinShapePolicy::Elementwise,
          BuiltinCompatibilityPolicy::LogicalShape,
          0};
}

constexpr BuiltinSpec paired_reduction_builtin(uint8_t arity,
                                               bool difference = false) {
  BuiltinSpec spec{OP_DOT,
                   arity,
                   {BuiltinArgumentKind::Real, BuiltinArgumentKind::Real},
                   FunctionArgumentKind::Real,
                   BuiltinShapePolicy::PairedReduction,
                   BuiltinCompatibilityPolicy::LaneCount,
                   static_cast<uint8_t>(arity == 1 ? 0x1 : 0x3)};
  spec.difference = difference;
  return spec;
}

constexpr BuiltinSpec grouped_dot_builtin(BuiltinSlice axis, uint8_t arity) {
  BuiltinSpec spec{OP_GROUP_DOT,
                   arity,
                   {BuiltinArgumentKind::Real, BuiltinArgumentKind::Real},
                   FunctionArgumentKind::Real,
                   BuiltinShapePolicy::GroupedReduction,
                   BuiltinCompatibilityPolicy::LogicalShape,
                   static_cast<uint8_t>(arity == 1 ? 0x1 : 0x3)};
  spec.slice = axis;
  return spec;
}

constexpr BuiltinSpec product_builtin() {
  return BuiltinSpec{OP_NONE_,
                     2,
                     {BuiltinArgumentKind::Real, BuiltinArgumentKind::Real},
                     FunctionArgumentKind::Real,
                     BuiltinShapePolicy::Product,
                     BuiltinCompatibilityPolicy::LogicalShape,
                     0x3};
}

constexpr BuiltinSpec solve_builtin(uint16_t opcode, bool left,
                                    BuiltinSolveKind kind) {
  BuiltinSpec spec{opcode,
                   2,
                   {BuiltinArgumentKind::Real, BuiltinArgumentKind::Real},
                   FunctionArgumentKind::Real,
                   BuiltinShapePolicy::Solve,
                   BuiltinCompatibilityPolicy::LogicalShape,
                   0x3};
  spec.solve_left = left;
  spec.solve = kind;
  return spec;
}

constexpr BuiltinSpec matrix_builtin(BuiltinMatrixOp op, uint16_t opcode,
                                     uint8_t arity) {
  BuiltinSpec spec{opcode,
                   arity,
                   {BuiltinArgumentKind::Real, BuiltinArgumentKind::Real},
                   FunctionArgumentKind::Real,
                   BuiltinShapePolicy::MatrixOp,
                   BuiltinCompatibilityPolicy::LogicalShape,
                   static_cast<uint8_t>((1u << arity) - 1)};
  spec.matrix_op = op;
  return spec;
}

constexpr BuiltinSpec matrix_power_builtin() {
  BuiltinSpec spec =
      matrix_builtin(BuiltinMatrixOp::MatrixPower, OP_MATRIX_POWER, 2);
  spec.arguments[1] = BuiltinArgumentKind::Integer;
  spec.activity_mask = 0x1;
  return spec;
}

constexpr BuiltinSpec quantile_builtin() {
  BuiltinSpec spec = matrix_builtin(BuiltinMatrixOp::Quantile, OP_QUANTILE, 2);
  spec.activity_mask = 0;
  return spec;
}

// Names taking any numeric input register a Real and an Integer variant so
// signature-driven tooling matches both; every lookup dispatches identically.
constexpr BuiltinSpec shape_query_builtin(
    BuiltinShapeQueryKind kind,
    FunctionArgumentKind element = FunctionArgumentKind::Real) {
  BuiltinSpec spec{OP_NONE_,
                   1,
                   {element},
                   FunctionArgumentKind::Integer,
                   BuiltinShapePolicy::ShapeQuery,
                   BuiltinCompatibilityPolicy::LogicalShape,
                   0};
  spec.shape_query = kind;
  return spec;
}

constexpr BuiltinSpec predicate_builtin(BuiltinPredicate kind, uint8_t arity) {
  BuiltinSpec spec{OP_NONE_,
                   arity,
                   {BuiltinArgumentKind::Real, BuiltinArgumentKind::Real},
                   FunctionArgumentKind::Integer,
                   BuiltinShapePolicy::Predicate,
                   BuiltinCompatibilityPolicy::LogicalShape,
                   0};
  spec.predicate = kind;
  return spec;
}

// Not constexpr: arity and result kind come from the enum-keyed helpers the
// OP_RNG kernel and the draw functions already use, so the family's
// properties are stated exactly once.
inline BuiltinSpec rng_builtin(ScalarRng family) {
  BuiltinSpec spec{OP_RNG,
                   static_cast<uint8_t>(scalar_rng_arity(family)),
                   {BuiltinArgumentKind::Real, BuiltinArgumentKind::Real,
                    BuiltinArgumentKind::Real},
                   scalar_rng_is_int(family) ? FunctionArgumentKind::Integer
                                             : FunctionArgumentKind::Real,
                   BuiltinShapePolicy::Rng,
                   BuiltinCompatibilityPolicy::LogicalShape,
                   0};
  spec.rng = family;
  return spec;
}

constexpr BuiltinSpec constructor_builtin(
    BuiltinConstructor kind, uint8_t arity,
    std::array<BuiltinArgumentKind, 5> arguments,
    FunctionContainerKind container,
    FunctionArgumentKind result = FunctionArgumentKind::Real) {
  BuiltinSpec spec{OP_NONE_,
                   arity,
                   arguments,
                   result,
                   BuiltinShapePolicy::Constructor,
                   BuiltinCompatibilityPolicy::LogicalShape,
                   0};
  spec.constructor = kind;
  spec.constructor_container = container;
  return spec;
}

// One container argument (whose element kind is the result kind) followed by
// integer indexes. Names whose result preserves an integer input register a
// Real and an Integer variant; the two share every policy field, so any
// name-and-arity lookup dispatches identically.
constexpr BuiltinSpec slice_builtin(
    BuiltinSlice kind, uint8_t arity,
    FunctionArgumentKind element = FunctionArgumentKind::Real) {
  BuiltinSpec spec{
      OP_NONE_,
      arity,
      {element, BuiltinArgumentKind::Integer, BuiltinArgumentKind::Integer,
       BuiltinArgumentKind::Integer, BuiltinArgumentKind::Integer},
      element,
      BuiltinShapePolicy::SliceView,
      BuiltinCompatibilityPolicy::LogicalShape,
      0x1};
  spec.slice = kind;
  return spec;
}

// Two containers of one element kind, mapped over their concatenated cells.
constexpr BuiltinSpec append_builtin(
    BuiltinSlice kind,
    FunctionArgumentKind element = FunctionArgumentKind::Real) {
  BuiltinSpec spec{OP_NONE_,
                   2,
                   {element, element},
                   element,
                   BuiltinShapePolicy::SliceView,
                   BuiltinCompatibilityPolicy::LogicalShape,
                   0x3};
  spec.slice = kind;
  return spec;
}

constexpr BuiltinSpec reduction_builtin(uint16_t opcode) {
  return {opcode,
          1,
          {BuiltinArgumentKind::Real, BuiltinArgumentKind::Real},
          FunctionArgumentKind::Real,
          BuiltinShapePolicy::Reduction,
          BuiltinCompatibilityPolicy::LogicalShape,
          0x1};
}

constexpr BuiltinSpec unary_builtin(uint16_t opcode) {
  const bool whole_value =
      opcode == OP_SOFTMAX || opcode == OP_LOG_SOFTMAX || opcode == OP_CUMSUM;
  return {opcode,
          1,
          {BuiltinArgumentKind::Real, BuiltinArgumentKind::Real},
          FunctionArgumentKind::Real,
          whole_value ? BuiltinShapePolicy::WholeValue
                      : BuiltinShapePolicy::Elementwise,
          BuiltinCompatibilityPolicy::LogicalShape,
          0x1};
}

constexpr BuiltinSpec sort_builtin(
    uint16_t opcode, BuiltinOrdering kind,
    FunctionArgumentKind element = FunctionArgumentKind::Real) {
  BuiltinSpec spec{
      static_cast<uint16_t>(
          element == FunctionArgumentKind::Real ? opcode : OP_ORDERING),
      1,
      {element},
      element,
      BuiltinShapePolicy::WholeValue,
      BuiltinCompatibilityPolicy::LogicalShape,
      static_cast<uint8_t>(element == FunctionArgumentKind::Real ? 0x1 : 0)};
  spec.ordering = kind;
  return spec;
}

constexpr BuiltinSpec ordering_builtin(
    BuiltinOrdering kind, uint8_t arity,
    FunctionArgumentKind element = FunctionArgumentKind::Real) {
  BuiltinSpec spec{OP_ORDERING,
                   arity,
                   {element, BuiltinArgumentKind::Integer},
                   FunctionArgumentKind::Integer,
                   BuiltinShapePolicy::Ordering,
                   BuiltinCompatibilityPolicy::LogicalShape,
                   0};
  spec.ordering = kind;
  return spec;
}

constexpr DensitySpec all_integer_spec(int arity, AllIntegerDensity density) {
  DensitySpec spec{OP_ALL_INTEGER_DENSITY, arity, arity};
  spec.evaluation = DensityEvaluationPolicy::AllInteger;
  spec.all_integer = density;
  return spec;
}

constexpr DensitySpec vectorized_mvt_spec(uint16_t opcode, int arity,
                                          uint8_t vector_args,
                                          int activity_mask = -1) {
  DensitySpec spec{opcode, arity, 0, false,
                   DensityShape::LastMatrixRowsAndRepetitions};
  spec.activity_mask = activity_mask;
  spec.vectorized_vector_args = vector_args;
  return spec;
}

constexpr DensitySpec categorical_logit_spec() {
  DensitySpec spec{OP_CATEGORICAL, 2, 0, false, DensityShape::Categorical};
  spec.categorical_logit = true;
  return spec;
}

struct BuiltinRow {
  std::string_view name;
  BuiltinSpec spec;
};

struct RngRow {
  std::string_view name;
  ScalarRng family;
};

struct DensityRow {
  std::string_view name;
  DensitySpec spec;
};

constexpr BuiltinArgumentKind kInt = BuiltinArgumentKind::Integer;
constexpr BuiltinArgumentKind kReal = BuiltinArgumentKind::Real;
constexpr FunctionContainerKind kVec = FunctionContainerKind::Vector;
constexpr FunctionContainerKind kRow = FunctionContainerKind::RowVector;
constexpr FunctionContainerKind kArr = FunctionContainerKind::Array;

constexpr BuiltinRow kBuiltinRowsBeforeRng[] = {
    {"log_sum_exp", real_binary_builtin(OP_LSE2)},
    {"log_diff_exp", real_binary_builtin(OP_LOG_DIFF_EXP)},
    {"Plus__", real_binary_builtin(OP_ADD)},
    {"Minus__", real_binary_builtin(OP_SUB)},
    {"Divide__", real_binary_builtin(OP_DIV)},
    {"EltTimes__", real_binary_builtin(OP_MUL)},
    {"EltDivide__", real_binary_builtin(OP_DIV)},
    {"Pow__", real_binary_builtin(OP_POW)},
    {"EltPow__", real_binary_builtin(OP_POW)},
    {"pow", real_binary_builtin(OP_POW)},
    {"add", real_binary_builtin(OP_ADD)},
    {"subtract", real_binary_builtin(OP_SUB)},
    {"divide", real_binary_builtin(OP_DIV)},
    {"elt_multiply", real_binary_builtin(OP_MUL)},
    {"elt_divide", real_binary_builtin(OP_DIV)},
    {"Plus__", integer_binary_builtin(OP_ADD)},
    {"Minus__", integer_binary_builtin(OP_SUB)},
    {"Times__", integer_binary_builtin(OP_MUL)},
    {"Divide__", integer_binary_builtin(OP_DIV)},
    {"IntDivide__", integer_binary_builtin(OP_DIV)},
    {"EltTimes__", integer_binary_builtin(OP_MUL)},
    {"EltDivide__", integer_binary_builtin(OP_DIV)},
    {"add", integer_binary_builtin(OP_ADD)},
    {"subtract", integer_binary_builtin(OP_SUB)},
    {"divide", integer_binary_builtin(OP_DIV)},
    {"multiply", integer_binary_builtin(OP_MUL)},
    {"elt_multiply", integer_binary_builtin(OP_MUL)},
    {"elt_divide", integer_binary_builtin(OP_DIV)},
#define STANLI_BUILTIN_REAL_BINARY(code, fn_name, fn) \
  {#fn_name, real_binary_builtin(code)},
    STANLI_SCALAR_BINARY_LIST(STANLI_BUILTIN_REAL_BINARY)
#undef STANLI_BUILTIN_REAL_BINARY
        {"multiply_log", real_binary_builtin(OP_LMULTIPLY)},
    // Stan Math spellings of names the scalar lists hold as lchoose and abs.
    {"binomial_coefficient_log", real_binary_builtin(OP_LCHOOSE)},
#define STANLI_BUILTIN_INT_FIRST(code, fn_name, fn) \
  {#fn_name, mixed_binary_builtin(code, true)},
    STANLI_SCALAR_BINARY_INT_FIRST_LIST(STANLI_BUILTIN_INT_FIRST)
#undef STANLI_BUILTIN_INT_FIRST
#define STANLI_BUILTIN_INT_SECOND(code, fn_name, fn) \
  {#fn_name, mixed_binary_builtin(code, false)},
        STANLI_SCALAR_BINARY_INT_SECOND_LIST(STANLI_BUILTIN_INT_SECOND)
#undef STANLI_BUILTIN_INT_SECOND
#define STANLI_BUILTIN_INTEGER_BINARY(code, fn_name, fn) \
  {#fn_name, integer_binary_builtin(code)},
            STANLI_SCALAR_BINARY_INTEGER_LIST(STANLI_BUILTIN_INTEGER_BINARY)
#undef STANLI_BUILTIN_INTEGER_BINARY
#define STANLI_BUILTIN_UNARY(code, fn_name, value, delta, topology) \
  {#fn_name, unary_builtin(code)},
                STANLI_SCALAR_UNARY_LIST(STANLI_BUILTIN_UNARY)
#undef STANLI_BUILTIN_UNARY
                    {"PMinus__", unary_builtin(OP_NEG)},
    {"minus", unary_builtin(OP_NEG)},
    {"PMinus__", integer_unary_builtin(OP_NEG)},
    {"minus", integer_unary_builtin(OP_NEG)},
    {"abs", integer_unary_builtin(OP_ABS)},
    {"to_int", integer_unary_builtin(OP_TO_INT)},
    {"to_int",
     {OP_TO_INT,
      1,
      {BuiltinArgumentKind::Real},
      FunctionArgumentKind::Integer,
      BuiltinShapePolicy::Elementwise,
      BuiltinCompatibilityPolicy::LogicalShape,
      0}},
    {"fabs", unary_builtin(OP_ABS)},
    {"std_normal_qf", unary_builtin(OP_INV_PHI)},
    {"trigamma", unary_builtin(OP_TRIGAMMA)},
    {"exp", unary_builtin(OP_EXPV)},
    {"log", unary_builtin(OP_LOGV)},
    {"inv_logit", unary_builtin(OP_INV_LOGIT)},
    {"logit", unary_builtin(OP_LOGIT)},
    {"sqrt", unary_builtin(OP_SQRT)},
    {"square", unary_builtin(OP_SQUARE)},
    {"log1m", unary_builtin(OP_LOG1M)},
    {"student_t_qf",
     {OP_STUDENT_T_QF,
      4,
      {BuiltinArgumentKind::Real, BuiltinArgumentKind::Real,
       BuiltinArgumentKind::Real, BuiltinArgumentKind::Real},
      FunctionArgumentKind::Real,
      BuiltinShapePolicy::Elementwise,
      BuiltinCompatibilityPolicy::LaneCount,
      0xf}},
    {"softmax", unary_builtin(OP_SOFTMAX)},
    {"tanh", unary_builtin(OP_TANHV)},
    {"cumulative_sum", unary_builtin(OP_CUMSUM)},
    {"log_softmax", unary_builtin(OP_LOG_SOFTMAX)},
    {"sort_asc", sort_builtin(OP_SORT_ASC, BuiltinOrdering::SortAsc)},
    {"sort_asc", sort_builtin(OP_SORT_ASC, BuiltinOrdering::SortAsc,
                              BuiltinArgumentKind::Integer)},
    {"sort_desc", sort_builtin(OP_SORT_DESC, BuiltinOrdering::SortDesc)},
    {"sort_desc", sort_builtin(OP_SORT_DESC, BuiltinOrdering::SortDesc,
                               BuiltinArgumentKind::Integer)},
    {"sort_indices_asc", ordering_builtin(BuiltinOrdering::IndicesAsc, 1)},
    {"sort_indices_asc", ordering_builtin(BuiltinOrdering::IndicesAsc, 1,
                                          BuiltinArgumentKind::Integer)},
    {"sort_indices_desc", ordering_builtin(BuiltinOrdering::IndicesDesc, 1)},
    {"sort_indices_desc", ordering_builtin(BuiltinOrdering::IndicesDesc, 1,
                                           BuiltinArgumentKind::Integer)},
    {"rank", ordering_builtin(BuiltinOrdering::Rank, 2)},
    {"rank",
     ordering_builtin(BuiltinOrdering::Rank, 2, BuiltinArgumentKind::Integer)},
    // Whole-container-to-scalar reductions. sum's integer-container overload
    // and prod/min/max's provenance-aware phased lowerings stay outside the
    // registry deliberately.
    {"sum", reduction_builtin(OP_SUM_VEC)},
    {"mean", reduction_builtin(OP_MEAN)},
    {"sd", reduction_builtin(OP_SD)},
    {"variance", reduction_builtin(OP_VARIANCE)},
    {"log_sum_exp", reduction_builtin(OP_LOG_SUM_EXP)},
    {"dot_product", paired_reduction_builtin(2)},
    {"dot_self", paired_reduction_builtin(1)},
    {"squared_distance", paired_reduction_builtin(2, true)},
    // Grouped dots: one dot per column or row through the shared grouped
    // kernel, whose in-order accumulation matches the AoS reverse-mode
    // overloads CmdStan's model block instantiates.
    {"columns_dot_product", grouped_dot_builtin(BuiltinSlice::ColumnsDot, 2)},
    {"rows_dot_product", grouped_dot_builtin(BuiltinSlice::RowsDot, 2)},
    {"columns_dot_self", grouped_dot_builtin(BuiltinSlice::ColumnsDot, 1)},
    {"rows_dot_self", grouped_dot_builtin(BuiltinSlice::RowsDot, 1)},
    // Dense linear algebra with a dedicated kernel per name. The composite
    // lowerings (tcrossprod, diag_pre/post_multiply, quad_form_diag), the
    // solves the division operators share, and gp_exp_quad_cov's
    // array-argument inference stay on their specialized paths.
    // Shaped multiplication and the linear solves. Times__ also carries the
    // integer scalar overload registered above; the operator spellings and
    // the library names share one descriptor each, like the predicates.
    {"Times__", product_builtin()},
    {"multiply", product_builtin()},
    {"mdivide_left",
     solve_builtin(OP_MDIVIDE_LEFT, true, BuiltinSolveKind::Plain)},
    {"mdivide_right",
     solve_builtin(OP_MDIVIDE_RIGHT, false, BuiltinSolveKind::Plain)},
    {"mdivide_left_spd",
     solve_builtin(OP_MDIVIDE_LEFT_SPD, true, BuiltinSolveKind::Spd)},
    {"mdivide_right_spd",
     solve_builtin(OP_MDIVIDE_RIGHT_SPD, false, BuiltinSolveKind::Spd)},
    {"mdivide_left_tri_low",
     solve_builtin(OP_MDIVIDE_LEFT_TRI_LOW, true, BuiltinSolveKind::TriLow)},
    {"mdivide_right_tri_low",
     solve_builtin(OP_MDIVIDE_RIGHT_TRI_LOW, false, BuiltinSolveKind::TriLow)},
    {"LDivide__",
     solve_builtin(OP_MDIVIDE_LEFT, true, BuiltinSolveKind::Plain)},
    {"cholesky_decompose",
     matrix_builtin(BuiltinMatrixOp::CholeskyDecompose, OP_CHOLESKY, 1)},
    {"matrix_exp",
     matrix_builtin(BuiltinMatrixOp::MatrixExp, OP_MATRIX_EXP, 1)},
    {"inverse", matrix_builtin(BuiltinMatrixOp::Inverse, OP_INVERSE, 1)},
    {"inverse_spd",
     matrix_builtin(BuiltinMatrixOp::InverseSpd, OP_INVERSE_SPD, 1)},
    {"log_determinant",
     matrix_builtin(BuiltinMatrixOp::LogDeterminant, OP_LOG_DETERMINANT, 1)},
    {"eigenvalues_sym",
     matrix_builtin(BuiltinMatrixOp::EigenvaluesSym, OP_EIGENVALUES_SYM, 1)},
    {"eigenvectors_sym",
     matrix_builtin(BuiltinMatrixOp::EigenvectorsSym, OP_EIGENVECTORS_SYM, 1)},
    {"crossprod", matrix_builtin(BuiltinMatrixOp::Crossprod, OP_CROSSPROD, 1)},
    {"multiply_lower_tri_self_transpose",
     matrix_builtin(BuiltinMatrixOp::MultiplyLowerTriSelfTranspose,
                    OP_MULT_LOWER_TRI_SELF_TRANSPOSE, 1)},
    {"diag_matrix",
     matrix_builtin(BuiltinMatrixOp::DiagMatrix, OP_DIAG_MATRIX, 1)},
    {"add_diag", matrix_builtin(BuiltinMatrixOp::AddDiag, OP_ADD_DIAG, 2)},
    {"quad_form", matrix_builtin(BuiltinMatrixOp::QuadForm, OP_QUAD_FORM, 2)},
    {"quad_form_sym",
     matrix_builtin(BuiltinMatrixOp::QuadFormSym, OP_QUAD_FORM_SYM, 2)},
    {"determinant",
     matrix_builtin(BuiltinMatrixOp::Determinant, OP_DETERMINANT, 1)},
    {"log_determinant_spd", matrix_builtin(BuiltinMatrixOp::LogDeterminantSpd,
                                           OP_LOG_DETERMINANT_SPD, 1)},
    {"chol2inv", matrix_builtin(BuiltinMatrixOp::Chol2inv, OP_CHOL2INV, 1)},
    {"generalized_inverse", matrix_builtin(BuiltinMatrixOp::GeneralizedInverse,
                                           OP_GENERALIZED_INVERSE, 1)},
    {"qr_Q", matrix_builtin(BuiltinMatrixOp::QrQ, OP_QR_Q, 1)},
    // Tuple results, packed one after another; only a MultiAssign calls them.
    {"qr", matrix_builtin(BuiltinMatrixOp::Qr, OP_QR, 1)},
    {"qr_thin", matrix_builtin(BuiltinMatrixOp::QrThin, OP_QR_THIN, 1)},
    {"eigendecompose_sym", matrix_builtin(BuiltinMatrixOp::EigendecomposeSym,
                                          OP_EIGENDECOMPOSE_SYM, 1)},
    {"svd", matrix_builtin(BuiltinMatrixOp::Svd, OP_SVD, 1)},
    {"singular_values",
     matrix_builtin(BuiltinMatrixOp::SingularValues, OP_SVD, 1)},
    {"svd_U", matrix_builtin(BuiltinMatrixOp::SvdU, OP_SVD, 1)},
    {"svd_V", matrix_builtin(BuiltinMatrixOp::SvdV, OP_SVD, 1)},
    {"qr_R", matrix_builtin(BuiltinMatrixOp::QrR, OP_QR_R, 1)},
    {"qr_thin_Q", matrix_builtin(BuiltinMatrixOp::QrThinQ, OP_QR_THIN_Q, 1)},
    {"qr_thin_R", matrix_builtin(BuiltinMatrixOp::QrThinR, OP_QR_THIN_R, 1)},
    {"matrix_power", matrix_power_builtin()},
    {"quantile", quantile_builtin()},
    // Stdlib-migrated matrix functions (no C++ kernel opcode; retained here for
    // mir_reader arity validation and dump_function_specs signature coverage).
    {"trace_quad_form", matrix_builtin(BuiltinMatrixOp::None, OP_COUNT_, 2)},
    {"trace_gen_quad_form",
     matrix_builtin(BuiltinMatrixOp::None, OP_COUNT_, 3)},
    {"matrix_exp_multiply", matrix_builtin(BuiltinMatrixOp::MatrixExpMultiply,
                                           OP_MATRIX_EXP_MULTIPLY, 2)},
    {"scale_matrix_exp_multiply",
     matrix_builtin(BuiltinMatrixOp::ScaleMatrixExpMultiply,
                    OP_SCALE_MATRIX_EXP_MULTIPLY, 3)},
    {"trace_dot", matrix_builtin(BuiltinMatrixOp::TraceDot, OP_TRACE_DOT, 2)},
    {"trace", matrix_builtin(BuiltinMatrixOp::Trace, OP_TRACE, 1)},
    {"norm1", matrix_builtin(BuiltinMatrixOp::Norm1, OP_NORM1, 1)},
    {"norm2", matrix_builtin(BuiltinMatrixOp::Norm2, OP_NORM2, 1)},
    {"distance", matrix_builtin(BuiltinMatrixOp::Distance, OP_DISTANCE, 2)},
    {"inc_beta", matrix_builtin(BuiltinMatrixOp::IncBeta, OP_INC_BETA, 3)},
    {"inv_inc_beta",
     matrix_builtin(BuiltinMatrixOp::InvIncBeta, OP_INV_INC_BETA, 3)},
    {"hypergeometric_2F1", matrix_builtin(BuiltinMatrixOp::Hypergeometric2F1,
                                          OP_HYPERGEOMETRIC_2F1, 4)},
    {"hypergeometric_3F2", matrix_builtin(BuiltinMatrixOp::Hypergeometric3F2,
                                          OP_HYPERGEOMETRIC_3F2, 3)},
    {"log_mix", matrix_builtin(BuiltinMatrixOp::LogMix, OP_LOG_MIX_VEC, 2)},
    {"hmm_marginal",
     matrix_builtin(BuiltinMatrixOp::HmmMarginal, OP_HMM_MARGINAL, 3)},
    {"hmm_hidden_state_prob",
     matrix_builtin(BuiltinMatrixOp::HmmHiddenStateProb,
                    OP_HMM_HIDDEN_STATE_PROB, 3)},
    {"hypergeometric_pFq", matrix_builtin(BuiltinMatrixOp::HypergeometricPFq,
                                          OP_HYPERGEOMETRIC_PFQ, 3)},
    // Shape queries: integer answers read from logical geometry alone.
    {"rows", shape_query_builtin(BuiltinShapeQueryKind::Rows)},
    {"cols", shape_query_builtin(BuiltinShapeQueryKind::Cols)},
    {"size", shape_query_builtin(BuiltinShapeQueryKind::Size)},
    {"size", shape_query_builtin(BuiltinShapeQueryKind::Size,
                                 BuiltinArgumentKind::Integer)},
    {"num_elements", shape_query_builtin(BuiltinShapeQueryKind::NumElements)},
    {"num_elements", shape_query_builtin(BuiltinShapeQueryKind::NumElements,
                                         BuiltinArgumentKind::Integer)},
    {"dims", shape_query_builtin(BuiltinShapeQueryKind::Dims)},
    {"dims", shape_query_builtin(BuiltinShapeQueryKind::Dims,
                                 BuiltinArgumentKind::Integer)},
    // Predicates: the operator spellings and their logical_* library names
    // share one descriptor each, so both dispatch identically everywhere.
    {"Equals__", predicate_builtin(BuiltinPredicate::Eq, 2)},
    {"logical_eq", predicate_builtin(BuiltinPredicate::Eq, 2)},
    {"NEquals__", predicate_builtin(BuiltinPredicate::Neq, 2)},
    {"logical_neq", predicate_builtin(BuiltinPredicate::Neq, 2)},
    {"Less__", predicate_builtin(BuiltinPredicate::Lt, 2)},
    {"logical_lt", predicate_builtin(BuiltinPredicate::Lt, 2)},
    {"Leq__", predicate_builtin(BuiltinPredicate::Lte, 2)},
    {"logical_lte", predicate_builtin(BuiltinPredicate::Lte, 2)},
    {"Greater__", predicate_builtin(BuiltinPredicate::Gt, 2)},
    {"logical_gt", predicate_builtin(BuiltinPredicate::Gt, 2)},
    {"Geq__", predicate_builtin(BuiltinPredicate::Gte, 2)},
    {"logical_gte", predicate_builtin(BuiltinPredicate::Gte, 2)},
    {"logical_and", predicate_builtin(BuiltinPredicate::And, 2)},
    {"logical_or", predicate_builtin(BuiltinPredicate::Or, 2)},
    {"PNot__", predicate_builtin(BuiltinPredicate::Negation, 1)},
    {"logical_negation", predicate_builtin(BuiltinPredicate::Negation, 1)},
    {"is_nan", predicate_builtin(BuiltinPredicate::IsNan, 1)},
    {"is_inf", predicate_builtin(BuiltinPredicate::IsInf, 1)},
    {"int_step", predicate_builtin(BuiltinPredicate::IntStep, 1)},
};

// The scalar RNG families. The container draws (multi_normal_rng,
// dirichlet_rng, categorical_rng and the LibraryRng table in rng_draw.cpp)
// stay on their own paths.
constexpr RngRow kRngRows[] = {
    {"poisson_log_rng", ScalarRng::PoissonLog},
    {"uniform_rng", ScalarRng::Uniform},
    {"bernoulli_rng", ScalarRng::Bernoulli},
    {"normal_rng", ScalarRng::Normal},
    {"lognormal_rng", ScalarRng::Lognormal},
    {"binomial_rng", ScalarRng::Binomial},
    {"gumbel_rng", ScalarRng::Gumbel},
    {"beta_binomial_rng", ScalarRng::BetaBinomial},
    {"exponential_rng", ScalarRng::Exponential},
    {"poisson_rng", ScalarRng::Poisson},
    {"student_t_rng", ScalarRng::StudentT},
    {"bernoulli_logit_rng", ScalarRng::BernoulliLogit},
    {"std_normal_rng", ScalarRng::StdNormal},
    {"gamma_rng", ScalarRng::Gamma},
    {"inv_gamma_rng", ScalarRng::InvGamma},
    {"beta_rng", ScalarRng::Beta},
    {"chi_square_rng", ScalarRng::ChiSquare},
    {"cauchy_rng", ScalarRng::Cauchy},
    {"double_exponential_rng", ScalarRng::DoubleExponential},
    {"logistic_rng", ScalarRng::Logistic},
    {"weibull_rng", ScalarRng::Weibull},
    {"neg_binomial_2_rng", ScalarRng::NegBinomial2},
    {"neg_binomial_2_log_rng", ScalarRng::NegBinomial2Log},
    {"yule_simon_rng", ScalarRng::YuleSimon},
    {"beta_neg_binomial_rng", ScalarRng::BetaNegBinomial},
    {"beta_proportion_rng", ScalarRng::BetaProportion},
    {"discrete_range_rng", ScalarRng::DiscreteRange},
    {"exp_mod_normal_rng", ScalarRng::ExpModNormal},
    {"frechet_rng", ScalarRng::Frechet},
    {"inv_chi_square_rng", ScalarRng::InvChiSquare},
    {"loglogistic_rng", ScalarRng::Loglogistic},
    {"neg_binomial_rng", ScalarRng::NegBinomial},
    {"pareto_rng", ScalarRng::Pareto},
    {"pareto_type_2_rng", ScalarRng::ParetoType2},
    {"rayleigh_rng", ScalarRng::Rayleigh},
    {"scaled_inv_chi_square_rng", ScalarRng::ScaledInvChiSquare},
    {"skew_double_exponential_rng", ScalarRng::SkewDoubleExponential},
    {"skew_normal_rng", ScalarRng::SkewNormal},
    {"von_mises_rng", ScalarRng::VonMises},
};

constexpr BuiltinRow kBuiltinRowsAfterRng[] = {
    {"zeros_vector",
     constructor_builtin(BuiltinConstructor::Zeros, 1, {kInt}, kVec)},
    {"zeros_row_vector",
     constructor_builtin(BuiltinConstructor::Zeros, 1, {kInt}, kRow)},
    {"zeros_int_array",
     constructor_builtin(BuiltinConstructor::Zeros, 1, {kInt}, kArr,
                         FunctionArgumentKind::Integer)},
    {"zeros_array",
     constructor_builtin(BuiltinConstructor::Zeros, 1, {kInt}, kArr)},
    {"ones_array",
     constructor_builtin(BuiltinConstructor::Ones, 1, {kInt}, kArr)},
    {"ones_vector",
     constructor_builtin(BuiltinConstructor::Ones, 1, {kInt}, kVec)},
    {"ones_row_vector",
     constructor_builtin(BuiltinConstructor::Ones, 1, {kInt}, kRow)},
    {"ones_int_array",
     constructor_builtin(BuiltinConstructor::Ones, 1, {kInt}, kArr,
                         FunctionArgumentKind::Integer)},
    {"linspaced_vector", constructor_builtin(BuiltinConstructor::LinSpaced, 3,
                                             {kInt, kReal, kReal}, kVec)},
    {"linspaced_row_vector",
     constructor_builtin(BuiltinConstructor::LinSpaced, 3, {kInt, kReal, kReal},
                         kRow)},
    {"linspaced_array", constructor_builtin(BuiltinConstructor::LinSpaced, 3,
                                            {kInt, kReal, kReal}, kArr)},
    {"linspaced_int_array",
     constructor_builtin(BuiltinConstructor::LinSpaced, 3, {kInt, kInt, kInt},
                         kArr, FunctionArgumentKind::Integer)},
    {"identity_matrix",
     constructor_builtin(BuiltinConstructor::Identity, 1, {kInt},
                         FunctionContainerKind::Matrix)},
    {"one_hot_vector",
     constructor_builtin(BuiltinConstructor::OneHot, 2, {kInt, kInt}, kVec)},
    {"one_hot_row_vector",
     constructor_builtin(BuiltinConstructor::OneHot, 2, {kInt, kInt}, kRow)},
    {"one_hot_array",
     constructor_builtin(BuiltinConstructor::OneHot, 2, {kInt, kInt}, kArr)},
    {"one_hot_int_array",
     constructor_builtin(BuiltinConstructor::OneHot, 2, {kInt, kInt}, kArr,
                         FunctionArgumentKind::Integer)},
    {"uniform_simplex",
     constructor_builtin(BuiltinConstructor::UniformSimplex, 1, {kInt}, kVec)},
    // Slice/view selections resolved through builtin_slice_map. head, tail,
    // segment, and reverse keep an integer container's element kind, so each
    // registers both element variants.
    {"head", slice_builtin(BuiltinSlice::Head, 2)},
    {"head", slice_builtin(BuiltinSlice::Head, 2, kInt)},
    {"tail", slice_builtin(BuiltinSlice::Tail, 2)},
    {"tail", slice_builtin(BuiltinSlice::Tail, 2, kInt)},
    {"segment", slice_builtin(BuiltinSlice::Segment, 3)},
    {"segment", slice_builtin(BuiltinSlice::Segment, 3, kInt)},
    {"reverse", slice_builtin(BuiltinSlice::Reverse, 1)},
    {"reverse", slice_builtin(BuiltinSlice::Reverse, 1, kInt)},
    {"col", slice_builtin(BuiltinSlice::Col, 2)},
    {"row", slice_builtin(BuiltinSlice::Row, 2)},
    {"sub_col", slice_builtin(BuiltinSlice::SubCol, 4)},
    {"sub_row", slice_builtin(BuiltinSlice::SubRow, 4)},
    {"block", slice_builtin(BuiltinSlice::Block, 5)},
    {"diagonal", slice_builtin(BuiltinSlice::Diagonal, 1)},
    // Reshapes on the same policy: identity or transpose cell maps. Integer
    // containers convert to real everywhere except to_array_1d, which keeps
    // the element kind.
    {"transpose", slice_builtin(BuiltinSlice::Transpose, 1)},
    {"Transpose__", slice_builtin(BuiltinSlice::Transpose, 1)},
    {"to_vector", slice_builtin(BuiltinSlice::ToVector, 1)},
    {"to_row_vector", slice_builtin(BuiltinSlice::ToRowVector, 1)},
    {"to_vector_array", slice_builtin(BuiltinSlice::ToVectorArray, 1)},
    {"to_row_vector_array", slice_builtin(BuiltinSlice::ToRowVectorArray, 1)},
    {"to_matrix", slice_builtin(BuiltinSlice::ToMatrix, 1)},
    {"to_matrix", slice_builtin(BuiltinSlice::ToMatrix, 3)},
    {"to_matrix", slice_builtin(BuiltinSlice::ToMatrix, 4)},
    {"to_array_1d", slice_builtin(BuiltinSlice::ToArray1d, 1)},
    {"to_array_1d", slice_builtin(BuiltinSlice::ToArray1d, 1, kInt)},
    {"to_array_2d", slice_builtin(BuiltinSlice::ToArray2d, 1)},
    // Expansions: broadcasts and concatenations. The graph keeps its
    // specialized lowerings (dynamic rep extents, the dedicated broadcast
    // kernels, append_array's data-value observations); the interpreter and
    // register machine execute the shared resolver's maps.
    {"rep_vector", slice_builtin(BuiltinSlice::RepVector, 2)},
    {"rep_row_vector", slice_builtin(BuiltinSlice::RepRowVector, 2)},
    {"rep_matrix", slice_builtin(BuiltinSlice::RepMatrix, 2)},
    {"rep_matrix", slice_builtin(BuiltinSlice::RepMatrix, 3)},
    {"rep_array", slice_builtin(BuiltinSlice::RepArray, 2)},
    {"rep_array", slice_builtin(BuiltinSlice::RepArray, 2, kInt)},
    {"rep_array", slice_builtin(BuiltinSlice::RepArray, 3)},
    {"rep_array", slice_builtin(BuiltinSlice::RepArray, 3, kInt)},
    {"rep_array", slice_builtin(BuiltinSlice::RepArray, 4)},
    {"rep_array", slice_builtin(BuiltinSlice::RepArray, 4, kInt)},
    {"append_row", append_builtin(BuiltinSlice::AppendRow)},
    {"append_col", append_builtin(BuiltinSlice::AppendCol)},
    {"append_array", append_builtin(BuiltinSlice::AppendArray)},
    {"append_array", append_builtin(BuiltinSlice::AppendArray, kInt)},
};

constexpr DensityRow kDensityRows[] = {
    {"hypergeometric_lpmf",
     all_integer_spec(4, AllIntegerDensity::HypergeometricLpmf)},
    {"discrete_range_lpmf",
     all_integer_spec(3, AllIntegerDensity::DiscreteRangeLpmf)},
    {"discrete_range_cdf",
     all_integer_spec(3, AllIntegerDensity::DiscreteRangeCdf)},
    {"discrete_range_lcdf",
     all_integer_spec(3, AllIntegerDensity::DiscreteRangeLcdf)},
    {"discrete_range_lccdf",
     all_integer_spec(3, AllIntegerDensity::DiscreteRangeLccdf)},
#define STANLI_DENSITY_ENTRY(code, fn, n) {#fn, {code, n, 0}},
    STANLI_STDLIB_DENSITY_LIST(STANLI_DENSITY_ENTRY)
        STANLI_SCALAR_CDF_LIST(STANLI_DENSITY_ENTRY)
#undef STANLI_DENSITY_ENTRY
#define STANLI_STDLIB_LPMF_ENTRY(code, fn, n_int, n_real)            \
  {#fn,                                                              \
   {code, (n_int) + (n_real), n_int, false, DensityShape::Plain, -1, \
    (n_int) == 1}},
            STANLI_STDLIB_LPMF_LIST(STANLI_STDLIB_LPMF_ENTRY)
#undef STANLI_STDLIB_LPMF_ENTRY
#define STANLI_INT_CDF_ENTRY(code, fn, nreal) \
  {#fn, {code, nreal + 1, 1, false, DensityShape::Plain, -1, true}},
                STANLI_INT_CDF_LIST(STANLI_INT_CDF_ENTRY)
#undef STANLI_INT_CDF_ENTRY
#define STANLI_TWO_INT_CDF_ENTRY(code, fn, nreal) {#fn, {code, nreal + 2, 2}},
                    STANLI_TWO_INT_CDF_LIST(STANLI_TWO_INT_CDF_ENTRY)
#undef STANLI_TWO_INT_CDF_ENTRY
#define STANLI_TAIL_CDF_ENTRY(code, fn, n) \
  {#fn, {code, n, 0, false, DensityShape::Plain, (1 << n) - 1}},
                        STANLI_TAIL_CDF_LIST(STANLI_TAIL_CDF_ENTRY)
#undef STANLI_TAIL_CDF_ENTRY
#define STANLI_TAIL_INT_CDF_ENTRY(code, fn, nreal) \
  {#fn,                                            \
   {code, nreal + 1, 1, false, DensityShape::Plain, (1 << nreal) - 1, true}},
                            STANLI_TAIL_INT_CDF_LIST(STANLI_TAIL_INT_CDF_ENTRY)
#undef STANLI_TAIL_INT_CDF_ENTRY
                                {"ordered_logistic_lpmf",
                                 {OP_ORDERED_LOGISTIC_LPMF, 3, 1, false,
                                  DensityShape::VectorizedVectors, -1, false, 0,
                                  DensityEvaluationPolicy::GraphKernel,
                                  AllIntegerDensity::None, 0x2}},
    {"categorical_lpmf",
     {OP_CATEGORICAL, 2, 0, false, DensityShape::Categorical}},
    {"categorical_logit_lpmf", categorical_logit_spec()},
    {"poisson_log_glm_lpmf",
     {OP_POISSON_LOG_GLM_LPMF, 4, 1, true, DensityShape::Plain, -1, true}},
    {"neg_binomial_2_log_glm_lpmf",
     {OP_NEG_BINOMIAL_2_LOG_GLM_LPMF, 5, 1, true, DensityShape::Plain, -1,
      true}},
    {"bernoulli_logit_glm_lpmf",
     {OP_BERNOULLI_LOGIT_GLM_LPMF, 4, 1, true, DensityShape::Plain, -1, true}},
    {"categorical_logit_glm_lpmf",
     {OP_CATEGORICAL_LOGIT_GLM_LPMF, 4, 1, true, DensityShape::Plain, -1,
      true}},
    {"ordered_logistic_glm_lpmf",
     {OP_ORDERED_LOGISTIC_GLM_LPMF, 4, 1, true, DensityShape::Plain, -1, true}},
    {"normal_id_glm_lpdf",
     {OP_NORMAL_ID_GLM_LPDF, 5, 0, true, DensityShape::Plain, -1, false, 1}},
    {"multi_normal_cholesky_lpdf",
     vectorized_mvt_spec(OP_MULTI_NORMAL_CHOL_LPDF, 3, 0x3)},
    {"multi_normal_lpdf", vectorized_mvt_spec(OP_MULTI_NORMAL_LPDF, 3, 0x3)},
    {"ordered_probit_lpmf",
     {OP_ORDERED_PROBIT_LPMF, 3, 1, false, DensityShape::VectorizedVectors, -1,
      false, 0, DensityEvaluationPolicy::GraphKernel, AllIntegerDensity::None,
      0x2}},
    {"wiener_lpdf", {OP_WIENER_LPDF, 5, 0, false, DensityShape::Plain}},
    // Stdlib-migrated densities (inlined from runtime/stdlib/matrix/; no C++
    // kernel opcode; retained here for mir_reader arity validation and
    // dump_function_specs signature coverage).
    {"poisson_binomial_lpmf", {OP_COUNT_, 2, 1}},
    {"poisson_binomial_cdf", {OP_COUNT_, 2, 1}},
    {"poisson_binomial_lcdf", {OP_COUNT_, 2, 1}},
    {"poisson_binomial_lccdf", {OP_COUNT_, 2, 1}},
    {"binomial_logit_glm_lpmf", {OP_COUNT_, 5, 2}},
    {"dirichlet_lpdf", {OP_COUNT_, 2, 0}},
    {"multi_normal_prec_lpdf", {OP_COUNT_, 3, 0}},
    {"lkj_corr_cholesky_lpdf", {OP_COUNT_, 2, 0}},
    {"lkj_corr_lpdf", {OP_COUNT_, 2, 0}},
    {"lkj_cov_lpdf", {OP_COUNT_, 4, 0}},
    {"multi_gp_lpdf", {OP_COUNT_, 3, 0}},
    {"multi_gp_cholesky_lpdf", {OP_COUNT_, 3, 0}},
    {"multi_student_t_lpdf", {OP_COUNT_, 4, 0}},
    {"multi_student_t_cholesky_lpdf", {OP_COUNT_, 4, 0}},
    {"multinomial_lpmf", {OP_COUNT_, 2, 1}},
    {"multinomial_logit_lpmf", {OP_COUNT_, 2, 1}},
    {"dirichlet_multinomial_lpmf", {OP_COUNT_, 2, 1}},
    {"wishart_lpdf", {OP_COUNT_, 3, 0}},
    {"inv_wishart_lpdf", {OP_COUNT_, 3, 0}},
    {"wishart_cholesky_lpdf", {OP_COUNT_, 3, 0}},
    {"inv_wishart_cholesky_lpdf", {OP_COUNT_, 3, 0}},
};

}  // namespace

FunctionFamily FunctionSpec::family() const {
  return std::holds_alternative<BuiltinSpec>(payload) ? FunctionFamily::Builtin
                                                      : FunctionFamily::Density;
}

const BuiltinSpec* FunctionSpec::builtin() const {
  return std::get_if<BuiltinSpec>(&payload);
}

const DensitySpec* FunctionSpec::density() const {
  return std::get_if<DensitySpec>(&payload);
}

uint16_t FunctionSpec::opcode() const {
  if (const BuiltinSpec* spec = builtin()) return spec->opcode;
  return density()->opcode;
}

size_t FunctionSpec::arity() const {
  if (const BuiltinSpec* spec = builtin()) return spec->arity;
  return static_cast<size_t>(density()->arity);
}

FunctionArgumentKind FunctionSpec::result() const {
  if (const BuiltinSpec* spec = builtin()) return spec->result;
  return FunctionArgumentKind::Real;
}

int FunctionSpec::activity_mask() const {
  if (const BuiltinSpec* spec = builtin()) return spec->activity_mask;
  return density()->activity_mask;
}

FunctionArgumentKind FunctionSpec::argument_kind(size_t index) const {
  if (index >= arity()) throw std::out_of_range("function argument index");
  if (const BuiltinSpec* spec = builtin()) return spec->arguments[index];
  // Density kernels keep their integer payload first, followed by real graph
  // inputs. This is an explicit part of DensitySpec's existing contract.
  const bool categorical_outcome =
      density()->shape == DensityShape::Categorical && index == 0;
  return categorical_outcome ||
                 index < static_cast<size_t>(density()->integer_args)
             ? FunctionArgumentKind::Integer
             : FunctionArgumentKind::Real;
}

bool FunctionSpec::accepts(size_t call_arity,
                           uint64_t integer_arguments) const {
  if (call_arity != arity() || call_arity > 64) return false;
  const uint64_t valid =
      call_arity == 64 ? ~uint64_t{0} : (uint64_t{1} << call_arity) - 1;
  if ((integer_arguments & ~valid) != 0) return false;
  for (size_t index = 0; index < call_arity; ++index) {
    const bool actual_integer =
        (integer_arguments & (uint64_t{1} << index)) != 0;
    if (argument_kind(index) == FunctionArgumentKind::Integer &&
        !actual_integer)
      return false;
  }
  return true;
}

const std::vector<FunctionSpec>& function_specs() {
  static const std::vector<FunctionSpec> entries = [] {
    std::vector<FunctionSpec> result;
    result.reserve(std::size(kBuiltinRowsBeforeRng) + std::size(kRngRows) +
                   std::size(kBuiltinRowsAfterRng) + std::size(kDensityRows));
    for (const BuiltinRow& row : kBuiltinRowsBeforeRng)
      result.emplace_back(row.name, row.spec);
    for (const RngRow& row : kRngRows)
      result.emplace_back(row.name, rng_builtin(row.family));
    for (const BuiltinRow& row : kBuiltinRowsAfterRng)
      result.emplace_back(row.name, row.spec);
    for (const DensityRow& row : kDensityRows) {
      DensitySpec spec = row.spec;
      spec.size_check = density_size_check(row.name);
      result.emplace_back(row.name, spec);
    }
    return result;
  }();
  return entries;
}

bool function_registered(std::string_view name) {
  return !overloads(name).empty();
}

bool function_arity_registered(std::string_view name, size_t arity) {
  for (const FunctionSpec* spec : overloads(name))
    if (spec->arity() == arity) return true;
  return false;
}

std::optional<WienerForm> wiener_form(std::string_view name, size_t arity) {
  if (name == "wiener_lpdf") {
    if (arity < 6 || arity > 9) return std::nullopt;
    return WienerForm{WienerKind::Lpdf, arity <= 7 ? 6 : 8,
                      arity == 7 || arity == 9, 1e-4};
  }
  const bool lcdf = name == "wiener_lcdf_unnorm";
  if (!lcdf && name != "wiener_lccdf_unnorm") return std::nullopt;
  if (arity < 5 || arity > 9 || arity == 7) return std::nullopt;
  const int reals = arity <= 6 ? 5 : 8;
  return WienerForm{lcdf ? WienerKind::Lcdf : WienerKind::Lccdf, reals,
                    arity == 6 || arity == 9, reals == 5 ? 1e-4 : 1e-8};
}

const FunctionSpec* function_spec(std::string_view name, size_t arity,
                                  FunctionFamily family) {
  for (const FunctionSpec* spec : overloads(name))
    if (spec->family() == family && spec->arity() == arity) return spec;
  return nullptr;
}

const FunctionSpec* function_spec(std::string_view name,
                                  FunctionFamily family) {
  for (const FunctionSpec* spec : overloads(name))
    if (spec->family() == family) return spec;
  return nullptr;
}

const std::vector<const FunctionSpec*>& function_specs(FunctionFamily family) {
  return function_registry_index().by_family[family_index(family)];
}

const FunctionSpec* function_spec(std::string_view name, size_t arity,
                                  uint64_t integer_arguments,
                                  FunctionArgumentKind result_kind) {
  const FunctionSpec* best = nullptr;
  size_t best_promotions = 0;
  bool best_result_matches = false;
  bool ambiguous = false;
  for (const FunctionSpec* candidate : overloads(name)) {
    if (!candidate->accepts(arity, integer_arguments)) continue;
    size_t promotions = 0;
    for (size_t index = 0; index < arity; ++index)
      if ((integer_arguments & (uint64_t{1} << index)) != 0 &&
          candidate->argument_kind(index) == FunctionArgumentKind::Real)
        ++promotions;
    const bool result_matches = candidate->result() == result_kind;
    if (best == nullptr || promotions < best_promotions ||
        (promotions == best_promotions && result_matches &&
         !best_result_matches)) {
      best = candidate;
      best_promotions = promotions;
      best_result_matches = result_matches;
      ambiguous = false;
    } else if (promotions == best_promotions &&
               result_matches == best_result_matches) {
      ambiguous = true;
    }
  }
  if (ambiguous)
    throw std::logic_error("ambiguous function registry overload: " +
                           std::string(name));
  return best;
}

namespace {
bool numeric_kind(const mir::Expr& expression, FunctionArgumentKind* kind) {
  if (expression.unsized.leaf == mir::UnsizedLeaf::Int ||
      (expression.unsized.leaf == mir::UnsizedLeaf::Unknown &&
       mir::is_unsized(expression, mir::UnsizedLeaf::Int))) {
    *kind = FunctionArgumentKind::Integer;
    return true;
  }
  if (expression.unsized.leaf == mir::UnsizedLeaf::Real ||
      expression.unsized.leaf == mir::UnsizedLeaf::Vector ||
      expression.unsized.leaf == mir::UnsizedLeaf::RowVector ||
      expression.unsized.leaf == mir::UnsizedLeaf::Matrix ||
      (expression.unsized.leaf == mir::UnsizedLeaf::Unknown &&
       (mir::is_unsized(expression, mir::UnsizedLeaf::Real) ||
        mir::is_unsized(expression, mir::UnsizedLeaf::Vector) ||
        mir::is_unsized(expression, mir::UnsizedLeaf::RowVector) ||
        mir::is_unsized(expression, mir::UnsizedLeaf::Matrix)))) {
    *kind = FunctionArgumentKind::Real;
    return true;
  }
  return false;
}

}  // namespace

const FunctionSpec* function_spec(const mir::Expr& call) {
  if (call.args.size() > 64) return nullptr;
  uint64_t integer_arguments = 0;
  for (size_t index = 0; index < call.args.size(); ++index) {
    FunctionArgumentKind kind;
    if (!numeric_kind(call.args[index], &kind)) return nullptr;
    if (kind == FunctionArgumentKind::Integer)
      integer_arguments |= uint64_t{1} << index;
  }
  FunctionArgumentKind result;
  if (!numeric_kind(call, &result)) {
    // Older hand-built MIR may omit result metadata. Infer it only when the
    // argument contract admits exactly one registry result kind.
    if (call.unsized.leaf != mir::UnsizedLeaf::Unknown) return nullptr;
    const FunctionSpec* integer =
        function_spec(call.name, call.args.size(), integer_arguments,
                      FunctionArgumentKind::Integer);
    const FunctionSpec* real =
        function_spec(call.name, call.args.size(), integer_arguments,
                      FunctionArgumentKind::Real);
    return integer == real      ? integer
           : integer == nullptr ? real
           : real == nullptr    ? integer
                                : nullptr;
  }
  return function_spec(call.name, call.args.size(), integer_arguments, result);
}

}  // namespace stanli
