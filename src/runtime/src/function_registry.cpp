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

constexpr BuiltinArgumentKind kInt = BuiltinArgumentKind::Integer;
constexpr BuiltinArgumentKind kReal = BuiltinArgumentKind::Real;
constexpr FunctionContainerKind kVec = FunctionContainerKind::Vector;
constexpr FunctionContainerKind kRow = FunctionContainerKind::RowVector;
constexpr FunctionContainerKind kArr = FunctionContainerKind::Array;
constexpr FunctionContainerKind kMat = FunctionContainerKind::Matrix;
using BC = BuiltinConstructor;
using BM = BuiltinMatrixOp;
using BO = BuiltinOrdering;
using BP = BuiltinPredicate;
using BQ = BuiltinShapeQueryKind;
using BS = BuiltinSlice;
using BSK = BuiltinSolveKind;

constexpr BuiltinSpec fr_spec(
    uint16_t opcode, uint8_t arity, BuiltinShapePolicy policy,
    std::array<BuiltinArgumentKind, 5> args = {kReal, kReal},
    FunctionArgumentKind result = FunctionArgumentKind::Real,
    BuiltinCompatibilityPolicy compat =
        BuiltinCompatibilityPolicy::LogicalShape,
    uint8_t activity_mask = 0) {
  return {opcode, arity, args, result, policy, compat, activity_mask};
}

constexpr BuiltinSpec real_binary_builtin(uint16_t opcode) {
  return fr_spec(opcode, 2, BuiltinShapePolicy::Elementwise, {kReal, kReal},
                 kReal, BuiltinCompatibilityPolicy::LogicalShape, 0x3);
}

constexpr BuiltinSpec mixed_binary_builtin(uint16_t opcode, bool int_first) {
  return fr_spec(opcode, 2, BuiltinShapePolicy::Elementwise,
                 {int_first ? kInt : kReal, int_first ? kReal : kInt}, kReal,
                 BuiltinCompatibilityPolicy::LaneCount,
                 uint8_t(int_first ? 0x2 : 0x1));
}

constexpr BuiltinSpec integer_binary_builtin(uint16_t opcode) {
  return fr_spec(opcode, 2, BuiltinShapePolicy::Elementwise, {kInt, kInt},
                 kInt);
}

constexpr BuiltinSpec integer_unary_builtin(uint16_t opcode) {
  return fr_spec(opcode, 1, BuiltinShapePolicy::Elementwise, {kInt, kInt},
                 kInt);
}

constexpr BuiltinSpec paired_reduction_builtin(uint8_t arity,
                                               bool difference = false) {
  BuiltinSpec spec = fr_spec(
      OP_DOT, arity, BuiltinShapePolicy::PairedReduction, {kReal, kReal}, kReal,
      BuiltinCompatibilityPolicy::LaneCount, uint8_t(arity == 1 ? 0x1 : 0x3));
  spec.difference = difference;
  return spec;
}

constexpr BuiltinSpec grouped_dot_builtin(BS axis, uint8_t arity) {
  BuiltinSpec spec =
      fr_spec(OP_GROUP_DOT, arity, BuiltinShapePolicy::GroupedReduction,
              {kReal, kReal}, kReal, BuiltinCompatibilityPolicy::LogicalShape,
              uint8_t(arity == 1 ? 0x1 : 0x3));
  spec.slice = axis;
  return spec;
}

constexpr BuiltinSpec product_builtin() {
  return fr_spec(OP_NONE_, 2, BuiltinShapePolicy::Product, {kReal, kReal},
                 kReal, BuiltinCompatibilityPolicy::LogicalShape, 0x3);
}

constexpr BuiltinSpec solve_builtin(uint16_t opcode, bool left, BSK kind) {
  BuiltinSpec spec =
      fr_spec(opcode, 2, BuiltinShapePolicy::Solve, {kReal, kReal}, kReal,
              BuiltinCompatibilityPolicy::LogicalShape, 0x3);
  spec.solve_left = left;
  spec.solve = kind;
  return spec;
}

constexpr BuiltinSpec matrix_builtin(BM op, uint16_t opcode, uint8_t arity) {
  BuiltinSpec spec = fr_spec(
      opcode, arity, BuiltinShapePolicy::MatrixOp, {kReal, kReal}, kReal,
      BuiltinCompatibilityPolicy::LogicalShape, uint8_t((1u << arity) - 1));
  spec.matrix_op = op;
  return spec;
}

constexpr BuiltinSpec stdlib_matrix_builtin(uint8_t arity) {
  BuiltinSpec spec = matrix_builtin(BM::None, OP_NONE_, arity);
  spec.is_stdlib = true;
  return spec;
}

constexpr DensitySpec stdlib_density_spec(int arity, int integer_args) {
  DensitySpec spec{OP_NONE_, arity, integer_args};
  spec.evaluation = DensityEvaluationPolicy::Stdlib;
  return spec;
}

constexpr BuiltinSpec matrix_power_builtin() {
  BuiltinSpec spec = matrix_builtin(BM::MatrixPower, OP_MATRIX_POWER, 2);
  spec.arguments[1] = kInt;
  spec.activity_mask = 0x1;
  return spec;
}

constexpr BuiltinSpec quantile_builtin() {
  BuiltinSpec spec = matrix_builtin(BM::Quantile, OP_QUANTILE, 2);
  spec.activity_mask = 0;
  return spec;
}

// Names taking any numeric input register a Real and an Integer variant so
// signature-driven tooling matches both; every lookup dispatches identically.
constexpr BuiltinSpec shape_query_builtin(BQ kind,
                                          FunctionArgumentKind elem = kReal) {
  BuiltinSpec spec =
      fr_spec(OP_NONE_, 1, BuiltinShapePolicy::ShapeQuery, {elem}, kInt);
  spec.shape_query = kind;
  return spec;
}

constexpr BuiltinSpec predicate_builtin(BP kind, uint8_t arity) {
  BuiltinSpec spec = fr_spec(OP_NONE_, arity, BuiltinShapePolicy::Predicate,
                             {kReal, kReal}, kInt);
  spec.predicate = kind;
  return spec;
}

// Not constexpr: arity and result kind come from the enum-keyed helpers the
// OP_RNG kernel and the draw functions already use, so the family's
// properties are stated exactly once.
inline BuiltinSpec rng_builtin(ScalarRng family) {
  BuiltinSpec spec = fr_spec(OP_RNG, uint8_t(scalar_rng_arity(family)),
                             BuiltinShapePolicy::Rng, {kReal, kReal, kReal},
                             scalar_rng_is_int(family) ? kInt : kReal);
  spec.rng = family;
  return spec;
}

constexpr BuiltinSpec constructor_builtin(
    BC kind, uint8_t arity, std::array<BuiltinArgumentKind, 5> arguments,
    FunctionContainerKind container, FunctionArgumentKind result = kReal) {
  BuiltinSpec spec = fr_spec(OP_NONE_, arity, BuiltinShapePolicy::Constructor,
                             arguments, result);
  spec.constructor = kind;
  spec.constructor_container = container;
  return spec;
}

// One container argument (whose element kind is the result kind) followed by
// integer indexes. Names whose result preserves an integer input register a
// Real and an Integer variant; the two share every policy field, so any
// name-and-arity lookup dispatches identically.
constexpr BuiltinSpec slice_builtin(BS kind, uint8_t arity,
                                    FunctionArgumentKind elem = kReal) {
  BuiltinSpec spec = fr_spec(OP_NONE_, arity, BuiltinShapePolicy::SliceView,
                             {elem, kInt, kInt, kInt, kInt}, elem,
                             BuiltinCompatibilityPolicy::LogicalShape, 0x1);
  spec.slice = kind;
  return spec;
}

// Two containers of one element kind, mapped over their concatenated cells.
constexpr BuiltinSpec append_builtin(BS kind,
                                     FunctionArgumentKind elem = kReal) {
  BuiltinSpec spec =
      fr_spec(OP_NONE_, 2, BuiltinShapePolicy::SliceView, {elem, elem}, elem,
              BuiltinCompatibilityPolicy::LogicalShape, 0x3);
  spec.slice = kind;
  return spec;
}

constexpr BuiltinSpec reduction_builtin(uint16_t opcode) {
  return fr_spec(opcode, 1, BuiltinShapePolicy::Reduction, {kReal, kReal},
                 kReal, BuiltinCompatibilityPolicy::LogicalShape, 0x1);
}

constexpr BuiltinSpec unary_builtin(uint16_t opcode) {
  const bool whole_value =
      opcode == OP_SOFTMAX || opcode == OP_LOG_SOFTMAX || opcode == OP_CUMSUM;
  return fr_spec(opcode, 1,
                 whole_value ? BuiltinShapePolicy::WholeValue
                             : BuiltinShapePolicy::Elementwise,
                 {kReal, kReal}, kReal,
                 BuiltinCompatibilityPolicy::LogicalShape, 0x1);
}

constexpr BuiltinSpec sort_builtin(uint16_t opcode, BO kind,
                                   FunctionArgumentKind elem = kReal) {
  BuiltinSpec spec = fr_spec(uint16_t(elem == kReal ? opcode : OP_ORDERING), 1,
                             BuiltinShapePolicy::WholeValue, {elem}, elem,
                             BuiltinCompatibilityPolicy::LogicalShape,
                             uint8_t(elem == kReal ? 0x1 : 0));
  spec.ordering = kind;
  return spec;
}

constexpr BuiltinSpec ordering_builtin(BO kind, uint8_t arity,
                                       FunctionArgumentKind elem = kReal) {
  BuiltinSpec spec = fr_spec(OP_ORDERING, arity, BuiltinShapePolicy::Ordering,
                             {elem, kInt}, kInt);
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

constexpr DensitySpec ordered_lpmf_spec(uint16_t opcode) {
  return {opcode,
          3,
          1,
          false,
          DensityShape::VectorizedVectors,
          -1,
          false,
          0,
          DensityEvaluationPolicy::GraphKernel,
          AllIntegerDensity::None,
          0x2};
}

constexpr DensitySpec glm_spec(uint16_t opcode, int arity, int n_int = 1,
                               uint8_t matrix_arg = 0) {
  return {opcode, arity,      n_int,     true, DensityShape::Plain,
          -1,     n_int == 1, matrix_arg};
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

#define FR_DUAL(name, fn, ...) \
  {name, fn(__VA_ARGS__)}, { name, fn(__VA_ARGS__, kInt) }
#define FR_PAIR(a, b, spec) \
  {a, spec}, { b, spec }
#define FR_MAT(name, op, code, arity) {name, matrix_builtin(op, code, arity)}
#define FR_SOLVE(name, code, left, kind) {name, solve_builtin(code, left, kind)}
#define FR_AI(name, arity, density) {name, all_integer_spec(arity, density)}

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
     fr_spec(OP_TO_INT, 1, BuiltinShapePolicy::Elementwise, {kReal}, kInt)},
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
     fr_spec(OP_STUDENT_T_QF, 4, BuiltinShapePolicy::Elementwise,
             {kReal, kReal, kReal, kReal}, kReal,
             BuiltinCompatibilityPolicy::LaneCount, 0xf)},
    {"softmax", unary_builtin(OP_SOFTMAX)},
    {"tanh", unary_builtin(OP_TANHV)},
    {"cumulative_sum", unary_builtin(OP_CUMSUM)},
    {"log_softmax", unary_builtin(OP_LOG_SOFTMAX)},
    FR_DUAL("sort_asc", sort_builtin, OP_SORT_ASC, BO::SortAsc),
    FR_DUAL("sort_desc", sort_builtin, OP_SORT_DESC, BO::SortDesc),
    FR_DUAL("sort_indices_asc", ordering_builtin, BO::IndicesAsc, 1),
    FR_DUAL("sort_indices_desc", ordering_builtin, BO::IndicesDesc, 1),
    FR_DUAL("rank", ordering_builtin, BO::Rank, 2),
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
    {"columns_dot_product", grouped_dot_builtin(BS::ColumnsDot, 2)},
    {"rows_dot_product", grouped_dot_builtin(BS::RowsDot, 2)},
    {"columns_dot_self", grouped_dot_builtin(BS::ColumnsDot, 1)},
    {"rows_dot_self", grouped_dot_builtin(BS::RowsDot, 1)},
    // Dense linear algebra with a dedicated kernel per name. The composite
    // lowerings (tcrossprod, diag_pre/post_multiply, quad_form_diag), the
    // solves the division operators share, and gp_exp_quad_cov's
    // array-argument inference stay on their specialized paths.
    // Shaped multiplication and the linear solves. Times__ also carries the
    // integer scalar overload registered above; the operator spellings and
    // the library names share one descriptor each, like the predicates.
    FR_PAIR("Times__", "multiply", product_builtin()),
    FR_SOLVE("mdivide_left", OP_MDIVIDE_LEFT, true, BSK::Plain),
    FR_SOLVE("mdivide_right", OP_MDIVIDE_RIGHT, false, BSK::Plain),
    FR_SOLVE("mdivide_left_spd", OP_MDIVIDE_LEFT_SPD, true, BSK::Spd),
    FR_SOLVE("mdivide_right_spd", OP_MDIVIDE_RIGHT_SPD, false, BSK::Spd),
    FR_SOLVE("mdivide_left_tri_low", OP_MDIVIDE_LEFT_TRI_LOW, true,
             BSK::TriLow),
    FR_SOLVE("mdivide_right_tri_low", OP_MDIVIDE_RIGHT_TRI_LOW, false,
             BSK::TriLow),
    FR_SOLVE("LDivide__", OP_MDIVIDE_LEFT, true, BSK::Plain),
    FR_MAT("cholesky_decompose", BM::CholeskyDecompose, OP_CHOLESKY, 1),
    FR_MAT("matrix_exp", BM::MatrixExp, OP_MATRIX_EXP, 1),
    FR_MAT("solve_lyapunov", BM::SolveLyapunov, OP_SOLVE_LYAPUNOV, 2),
    FR_MAT("symmetrize_from_lower_tri", BM::SymmetrizeFromLowerTri,
           OP_SYMMETRIZE_FROM_LOWER_TRI, 1),
    FR_MAT("inverse", BM::Inverse, OP_INVERSE, 1),
    FR_MAT("inverse_spd", BM::InverseSpd, OP_INVERSE_SPD, 1),
    FR_MAT("log_determinant", BM::LogDeterminant, OP_LOG_DETERMINANT, 1),
    FR_MAT("eigenvalues_sym", BM::EigenvaluesSym, OP_EIGENVALUES_SYM, 1),
    FR_MAT("eigenvectors_sym", BM::EigenvectorsSym, OP_EIGENVECTORS_SYM, 1),
    FR_MAT("crossprod", BM::Crossprod, OP_CROSSPROD, 1),
    FR_MAT("multiply_lower_tri_self_transpose",
           BM::MultiplyLowerTriSelfTranspose, OP_MULT_LOWER_TRI_SELF_TRANSPOSE,
           1),
    FR_MAT("diag_matrix", BM::DiagMatrix, OP_DIAG_MATRIX, 1),
    FR_MAT("add_diag", BM::AddDiag, OP_ADD_DIAG, 2),
    FR_MAT("quad_form", BM::QuadForm, OP_QUAD_FORM, 2),
    FR_MAT("quad_form_sym", BM::QuadFormSym, OP_QUAD_FORM_SYM, 2),
    FR_MAT("determinant", BM::Determinant, OP_DETERMINANT, 1),
    FR_MAT("log_determinant_spd", BM::LogDeterminantSpd, OP_LOG_DETERMINANT_SPD,
           1),
    FR_MAT("chol2inv", BM::Chol2inv, OP_CHOL2INV, 1),
    FR_MAT("generalized_inverse", BM::GeneralizedInverse,
           OP_GENERALIZED_INVERSE, 1),
    FR_MAT("qr_Q", BM::QrQ, OP_QR_Q, 1),
    // Tuple results, packed one after another; only a MultiAssign calls them.
    FR_MAT("qr", BM::Qr, OP_QR, 1),
    FR_MAT("qr_thin", BM::QrThin, OP_QR_THIN, 1),
    FR_MAT("eigendecompose_sym", BM::EigendecomposeSym, OP_EIGENDECOMPOSE_SYM,
           1),
    FR_MAT("svd", BM::Svd, OP_SVD, 1),
    FR_MAT("singular_values", BM::SingularValues, OP_SVD, 1),
    FR_MAT("svd_U", BM::SvdU, OP_SVD, 1),
    FR_MAT("svd_V", BM::SvdV, OP_SVD, 1),
    FR_MAT("qr_R", BM::QrR, OP_QR_R, 1),
    FR_MAT("qr_thin_Q", BM::QrThinQ, OP_QR_THIN_Q, 1),
    FR_MAT("qr_thin_R", BM::QrThinR, OP_QR_THIN_R, 1),
    {"matrix_power", matrix_power_builtin()},
    {"quantile", quantile_builtin()},
    // Stdlib-migrated matrix functions (lowered from runtime/stdlib/; no C++
    // kernel opcode; retained here for mir_reader arity validation and
    // dump_function_specs signature coverage).
    {"trace_quad_form", stdlib_matrix_builtin(2)},
    {"trace_gen_quad_form", stdlib_matrix_builtin(3)},
    FR_MAT("matrix_exp_multiply", BM::MatrixExpMultiply, OP_MATRIX_EXP_MULTIPLY,
           2),
    FR_MAT("scale_matrix_exp_multiply", BM::ScaleMatrixExpMultiply,
           OP_SCALE_MATRIX_EXP_MULTIPLY, 3),
    FR_MAT("trace_dot", BM::TraceDot, OP_TRACE_DOT, 2),
    FR_MAT("trace", BM::Trace, OP_TRACE, 1),
    FR_MAT("norm1", BM::Norm1, OP_NORM1, 1),
    FR_MAT("norm2", BM::Norm2, OP_NORM2, 1),
    FR_MAT("distance", BM::Distance, OP_DISTANCE, 2),
    FR_MAT("inc_beta", BM::IncBeta, OP_INC_BETA, 3),
    FR_MAT("inv_inc_beta", BM::InvIncBeta, OP_INV_INC_BETA, 3),
    FR_MAT("hypergeometric_2F1", BM::Hypergeometric2F1, OP_HYPERGEOMETRIC_2F1,
           4),
    FR_MAT("hypergeometric_3F2", BM::Hypergeometric3F2, OP_HYPERGEOMETRIC_3F2,
           3),
    FR_MAT("log_mix", BM::LogMix, OP_LOG_MIX_VEC, 2),
    {"hmm_marginal", stdlib_matrix_builtin(3)},
    FR_MAT("hmm_hidden_state_prob", BM::HmmHiddenStateProb,
           OP_HMM_HIDDEN_STATE_PROB, 3),
    FR_MAT("hypergeometric_pFq", BM::HypergeometricPFq, OP_HYPERGEOMETRIC_PFQ,
           3),
    // Shape queries: integer answers read from logical geometry alone.
    {"rows", shape_query_builtin(BQ::Rows)},
    {"cols", shape_query_builtin(BQ::Cols)},
    FR_DUAL("size", shape_query_builtin, BQ::Size),
    FR_DUAL("num_elements", shape_query_builtin, BQ::NumElements),
    FR_DUAL("dims", shape_query_builtin, BQ::Dims),
    // Predicates: the operator spellings and their logical_* library names
    // share one descriptor each, so both dispatch identically everywhere.
    FR_PAIR("Equals__", "logical_eq", predicate_builtin(BP::Eq, 2)),
    FR_PAIR("NEquals__", "logical_neq", predicate_builtin(BP::Neq, 2)),
    FR_PAIR("Less__", "logical_lt", predicate_builtin(BP::Lt, 2)),
    FR_PAIR("Leq__", "logical_lte", predicate_builtin(BP::Lte, 2)),
    FR_PAIR("Greater__", "logical_gt", predicate_builtin(BP::Gt, 2)),
    FR_PAIR("Geq__", "logical_gte", predicate_builtin(BP::Gte, 2)),
    {"logical_and", predicate_builtin(BP::And, 2)},
    {"logical_or", predicate_builtin(BP::Or, 2)},
    FR_PAIR("PNot__", "logical_negation", predicate_builtin(BP::Negation, 1)),
    {"is_nan", predicate_builtin(BP::IsNan, 1)},
    {"is_inf", predicate_builtin(BP::IsInf, 1)},
    {"int_step", predicate_builtin(BP::IntStep, 1)},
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

#define FR_CTOR(name, kind, arity, cont, ...) \
  {name, constructor_builtin(kind, arity, {__VA_ARGS__}, cont)}
#define FR_CTOR_I(name, kind, arity, cont, ...) \
  {name, constructor_builtin(kind, arity, {__VA_ARGS__}, cont, kInt)}

constexpr BuiltinRow kBuiltinRowsAfterRng[] = {
    FR_CTOR("zeros_vector", BC::Zeros, 1, kVec, kInt),
    FR_CTOR("zeros_row_vector", BC::Zeros, 1, kRow, kInt),
    FR_CTOR_I("zeros_int_array", BC::Zeros, 1, kArr, kInt),
    FR_CTOR("zeros_array", BC::Zeros, 1, kArr, kInt),
    FR_CTOR("ones_array", BC::Ones, 1, kArr, kInt),
    FR_CTOR("ones_vector", BC::Ones, 1, kVec, kInt),
    FR_CTOR("ones_row_vector", BC::Ones, 1, kRow, kInt),
    FR_CTOR_I("ones_int_array", BC::Ones, 1, kArr, kInt),
    FR_CTOR("linspaced_vector", BC::LinSpaced, 3, kVec, kInt, kReal, kReal),
    FR_CTOR("linspaced_row_vector", BC::LinSpaced, 3, kRow, kInt, kReal, kReal),
    FR_CTOR("linspaced_array", BC::LinSpaced, 3, kArr, kInt, kReal, kReal),
    FR_CTOR_I("linspaced_int_array", BC::LinSpaced, 3, kArr, kInt, kInt, kInt),
    FR_CTOR("identity_matrix", BC::Identity, 1, kMat, kInt),
    FR_CTOR("one_hot_vector", BC::OneHot, 2, kVec, kInt, kInt),
    FR_CTOR("one_hot_row_vector", BC::OneHot, 2, kRow, kInt, kInt),
    FR_CTOR("one_hot_array", BC::OneHot, 2, kArr, kInt, kInt),
    FR_CTOR_I("one_hot_int_array", BC::OneHot, 2, kArr, kInt, kInt),
    FR_CTOR("uniform_simplex", BC::UniformSimplex, 1, kVec, kInt),
    // Slice/view selections resolved through builtin_slice_map. head, tail,
    // segment, and reverse keep an integer container's element kind, so each
    // registers both element variants.
    FR_DUAL("head", slice_builtin, BS::Head, 2),
    FR_DUAL("tail", slice_builtin, BS::Tail, 2),
    FR_DUAL("segment", slice_builtin, BS::Segment, 3),
    FR_DUAL("reverse", slice_builtin, BS::Reverse, 1),
    {"col", slice_builtin(BS::Col, 2)},
    {"row", slice_builtin(BS::Row, 2)},
    {"sub_col", slice_builtin(BS::SubCol, 4)},
    {"sub_row", slice_builtin(BS::SubRow, 4)},
    {"block", slice_builtin(BS::Block, 5)},
    {"diagonal", slice_builtin(BS::Diagonal, 1)},
    // Reshapes on the same policy: identity or transpose cell maps. Integer
    // containers convert to real everywhere except to_array_1d, which keeps
    // the element kind.
    FR_PAIR("transpose", "Transpose__", slice_builtin(BS::Transpose, 1)),
    {"to_vector", slice_builtin(BS::ToVector, 1)},
    {"to_row_vector", slice_builtin(BS::ToRowVector, 1)},
    {"to_vector_array", slice_builtin(BS::ToVectorArray, 1)},
    {"to_row_vector_array", slice_builtin(BS::ToRowVectorArray, 1)},
    {"to_matrix", slice_builtin(BS::ToMatrix, 1)},
    {"to_matrix", slice_builtin(BS::ToMatrix, 3)},
    {"to_matrix", slice_builtin(BS::ToMatrix, 4)},
    FR_DUAL("to_array_1d", slice_builtin, BS::ToArray1d, 1),
    {"to_array_2d", slice_builtin(BS::ToArray2d, 1)},
    // Expansions: broadcasts and concatenations. The graph keeps its
    // specialized lowerings (dynamic rep extents, the dedicated broadcast
    // kernels, append_array's data-value observations); the interpreter and
    // register machine execute the shared resolver's maps.
    {"rep_vector", slice_builtin(BS::RepVector, 2)},
    {"rep_row_vector", slice_builtin(BS::RepRowVector, 2)},
    {"rep_matrix", slice_builtin(BS::RepMatrix, 2)},
    {"rep_matrix", slice_builtin(BS::RepMatrix, 3)},
    FR_DUAL("rep_array", slice_builtin, BS::RepArray, 2),
    FR_DUAL("rep_array", slice_builtin, BS::RepArray, 3),
    FR_DUAL("rep_array", slice_builtin, BS::RepArray, 4),
    {"append_row", append_builtin(BS::AppendRow)},
    {"append_col", append_builtin(BS::AppendCol)},
    FR_DUAL("append_array", append_builtin, BS::AppendArray),
};

constexpr DensityRow kDensityRows[] = {
    FR_AI("hypergeometric_lpmf", 4, AllIntegerDensity::HypergeometricLpmf),
    FR_AI("discrete_range_lpmf", 3, AllIntegerDensity::DiscreteRangeLpmf),
    FR_AI("discrete_range_cdf", 3, AllIntegerDensity::DiscreteRangeCdf),
    FR_AI("discrete_range_lcdf", 3, AllIntegerDensity::DiscreteRangeLcdf),
    FR_AI("discrete_range_lccdf", 3, AllIntegerDensity::DiscreteRangeLccdf),
#define STANLI_DENSITY_ENTRY(code, fn, n) {#fn, {code, n, 0}},
    STANLI_STDLIB_DENSITY_LIST(STANLI_DENSITY_ENTRY) STANLI_SCALAR_CDF_LIST(
        STANLI_DENSITY_ENTRY)
#undef STANLI_DENSITY_ENTRY
#define STANLI_STDLIB_LPMF_ENTRY(code, fn, n_int, n_real)            \
  {#fn,                                                              \
   {code, (n_int) + (n_real), n_int, false, DensityShape::Plain, -1, \
    (n_int) == 1}},
        STANLI_STDLIB_LPMF_LIST(STANLI_STDLIB_LPMF_ENTRY)
            STANLI_STDLIB_INT_CDF_LIST(STANLI_STDLIB_LPMF_ENTRY)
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
                                 ordered_lpmf_spec(OP_ORDERED_LOGISTIC_LPMF)},
    {"categorical_lpmf",
     {OP_CATEGORICAL, 2, 0, false, DensityShape::Categorical}},
    {"categorical_logit_lpmf", categorical_logit_spec()},
    {"poisson_log_glm_lpmf", glm_spec(OP_POISSON_LOG_GLM_LPMF, 4)},
    {"bernoulli_logit_glm_lpmf", glm_spec(OP_BERNOULLI_LOGIT_GLM_LPMF, 4)},
    {"categorical_logit_glm_lpmf", glm_spec(OP_CATEGORICAL_LOGIT_GLM_LPMF, 4)},
    {"ordered_logistic_glm_lpmf", glm_spec(OP_ORDERED_LOGISTIC_GLM_LPMF, 4)},
    {"normal_id_glm_lpdf", glm_spec(OP_NORMAL_ID_GLM_LPDF, 5, 0, 1)},
    {"multi_normal_cholesky_lpdf",
     vectorized_mvt_spec(OP_MULTI_NORMAL_CHOL_LPDF, 3, 0x3)},
    {"multi_normal_lpdf", vectorized_mvt_spec(OP_MULTI_NORMAL_LPDF, 3, 0x3)},
    {"ordered_probit_lpmf", ordered_lpmf_spec(OP_ORDERED_PROBIT_LPMF)},
    {"wiener_lpdf", {OP_WIENER_LPDF, 5, 0, false, DensityShape::Plain}},
    // Stdlib-migrated densities (inlined from runtime/stdlib/matrix/; no C++
    // kernel opcode; retained here for mir_reader arity validation and
    // dump_function_specs signature coverage).
    {"poisson_binomial_lpmf", stdlib_density_spec(2, 1)},
    {"poisson_binomial_cdf", stdlib_density_spec(2, 1)},
    {"poisson_binomial_lcdf", stdlib_density_spec(2, 1)},
    {"poisson_binomial_lccdf", stdlib_density_spec(2, 1)},
    {"binomial_logit_glm_lpmf", stdlib_density_spec(5, 2)},
    {"neg_binomial_2_log_glm_lpmf", stdlib_density_spec(5, 1)},
    {"dirichlet_lpdf", stdlib_density_spec(2, 0)},
    {"multi_normal_prec_lpdf", stdlib_density_spec(3, 0)},
    {"lkj_corr_cholesky_lpdf", stdlib_density_spec(2, 0)},
    {"lkj_corr_lpdf", stdlib_density_spec(2, 0)},
    {"lkj_cov_lpdf", stdlib_density_spec(4, 0)},
    {"multi_gp_lpdf", stdlib_density_spec(3, 0)},
    {"multi_gp_cholesky_lpdf", stdlib_density_spec(3, 0)},
    {"multi_student_t_lpdf", stdlib_density_spec(4, 0)},
    {"multi_student_t_cholesky_lpdf", stdlib_density_spec(4, 0)},
    {"multinomial_lpmf", stdlib_density_spec(2, 1)},
    {"multinomial_logit_lpmf", stdlib_density_spec(2, 1)},
    {"dirichlet_multinomial_lpmf", stdlib_density_spec(2, 1)},
    {"wishart_lpdf", stdlib_density_spec(3, 0)},
    {"inv_wishart_lpdf", stdlib_density_spec(3, 0)},
    {"wishart_cholesky_lpdf", stdlib_density_spec(3, 0)},
    {"inv_wishart_cholesky_lpdf", stdlib_density_spec(3, 0)},
};

#undef FR_AI
#undef FR_CTOR_I
#undef FR_CTOR
#undef FR_SOLVE
#undef FR_MAT
#undef FR_PAIR
#undef FR_DUAL

}  // namespace

FunctionFamily FunctionSpec::family() const {
  return std::holds_alternative<BuiltinSpec>(payload) ? FunctionFamily::Builtin
                                                      : FunctionFamily::Density;
}

FunctionImplKind FunctionSpec::impl_kind() const {
  if (const BuiltinSpec* spec = builtin()) {
    if (spec->is_stdlib) return FunctionImplKind::Stdlib;
    return spec->opcode == OP_NONE_ ? FunctionImplKind::Composite
                                    : FunctionImplKind::Kernel;
  }
  const DensitySpec* spec = density();
  if (spec->evaluation == DensityEvaluationPolicy::AllInteger)
    return FunctionImplKind::AllInteger;
  if (spec->evaluation == DensityEvaluationPolicy::Stdlib)
    return FunctionImplKind::Stdlib;
  return FunctionImplKind::Kernel;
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
  const mir::UnsizedLeaf leaf = expression.unsized.leaf;
  const auto matches = [&](mir::UnsizedLeaf target) {
    return leaf == target || (leaf == mir::UnsizedLeaf::Unknown &&
                              mir::is_unsized(expression, target));
  };
  if (matches(mir::UnsizedLeaf::Int)) {
    *kind = FunctionArgumentKind::Integer;
    return true;
  }
  if (matches(mir::UnsizedLeaf::Real) || matches(mir::UnsizedLeaf::Vector) ||
      matches(mir::UnsizedLeaf::RowVector) ||
      matches(mir::UnsizedLeaf::Matrix)) {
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
