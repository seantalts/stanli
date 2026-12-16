// C++ representation of the slice of stanc3's transformed MIR that the graph
// compiler consumes, as the portable MIR decoder (mir_decode.hpp) builds it.
// Anything outside the slice keeps the producer's description in `raw` and
// surfaces as a clear compile error, never a miscompile.
#ifndef STANLI_MIR_HPP
#define STANLI_MIR_HPP

#include <stanli/expression_layout.hpp>
#include <stanli/optable.hpp>

#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace stanli {
namespace mir {
namespace detail {
struct TupleInterface;
}

// The MIR text is not something this reader understands: malformed, or
// using a construct outside the slice.
struct MirError : std::runtime_error {
  using std::runtime_error::runtime_error;
};

enum class UnsizedLeaf : uint8_t {
  Unknown,
  Int,
  Real,
  Complex,
  Vector,
  RowVector,
  Matrix
};

struct UnsizedView {
  uint8_t depth = 0;
  UnsizedLeaf leaf = UnsizedLeaf::Unknown;
};
static_assert(sizeof(UnsizedView) == 2 &&
                  std::is_trivially_copyable_v<UnsizedView>,
              "every Expr holds an UnsizedView");

// A non-array value of this type: stanc's UInt, UReal, UVector, ...
inline bool is_unsized(const UnsizedView& view, UnsizedLeaf leaf) {
  return view.depth == 0 && view.leaf == leaf;
}

// stanc's UArray of a known element type.
inline bool is_unsized_array(const UnsizedView& view) {
  return view.depth > 0 && view.leaf != UnsizedLeaf::Unknown;
}

inline const char* leaf_spelling(UnsizedLeaf leaf) {
  switch (leaf) {
    case UnsizedLeaf::Int:
      return "UInt";
    case UnsizedLeaf::Real:
      return "UReal";
    case UnsizedLeaf::Complex:
      return "UComplex";
    case UnsizedLeaf::Vector:
      return "UVector";
    case UnsizedLeaf::RowVector:
      return "URowVector";
    case UnsizedLeaf::Matrix:
      return "UMatrix";
    case UnsizedLeaf::Unknown:
      break;
  }
  return "";
}

// The type as diagnostics name it: UArray for any array, empty if unknown.
inline std::string type_spelling(const UnsizedView& view) {
  if (view.leaf == UnsizedLeaf::Unknown) return {};
  return view.depth > 0 ? "UArray" : leaf_spelling(view.leaf);
}

// stanc3's Fun_kind suffix: the kind of function a name denotes, which the
// name's ending spells in Stan source (`_rng`, `_lpdf`, `_lp`, ...).
enum class FnSuffix : uint8_t { Plain, Rng, Lpdf, Lpmf, Target, Jacobian };

// The type of a variable that names a function, as a higher-order callback
// does: its argument views and the suffix of the function it denotes.
struct FunctionType {
  std::vector<UnsizedView> args;
  FnSuffix suffix = FnSuffix::Plain;
  bool propto = false;  // referenced as `_lupdf` / `_lupmf`
};

struct Expr {
  enum Kind : uint8_t {
    Var,
    LitInt,
    LitReal,
    LitStr,
    FunApp,
    // Wire tag 5. The compiler writes a promoted expression as itself with
    // `promoted` set, and the decoder rejects this tag.
    Promotion,
    Indexed,
    TernaryIf,
    EOr,
    EAnd,
    Unsupported,
    // The indices of an Indexed expression, after its base: `[:]`, `[i]`,
    // `[i:]`, `[i:j]` and `[is]`.
    IndexAll,
    IndexSingle,
    IndexUpfrom,
    IndexBetween,
    IndexMulti
  } kind = Unsupported;
  // The small fields are kept together so that they pack into one word.
  enum class Lib : uint8_t {
    StanLib,
    Internal,
    UserDefined
  } fn_lib = Lib::StanLib;
  FnSuffix fn_suffix = FnSuffix::Plain;
  // The call was written `_lupdf`/`_lupmf`. On a callback Var, the
  // reference was.
  bool fn_propto = false;
  bool data_only = false;  // adlevel DataOnly
  bool promoted = false;   // stanc3 promoted it to this adlevel/type
  UnsizedView unsized;
  std::string name;  // Var name or FunApp function name
  // A user function call, or a Var naming one, that selects one overload of
  // an overloaded name: that overload's signature. Empty otherwise.
  std::string fn_overload;
  std::optional<FunctionType> fn_type;  // Var naming a function
  long lit_i = 0;
  double lit = 0;
  std::string lit_s;
  std::vector<Expr> args;  // FunApp args; Indexed base+idx;
                           // an index's bounds
  std::string raw;         // Unsupported diagnostics
};

inline bool is_unsized(const Expr& e, UnsizedLeaf leaf) {
  return is_unsized(e.unsized, leaf);
}
inline bool is_unsized_array(const Expr& e) {
  return is_unsized_array(e.unsized);
}

inline bool is_index(const Expr& e) {
  return e.kind == Expr::IndexAll || e.kind == Expr::IndexSingle ||
         e.kind == Expr::IndexUpfrom || e.kind == Expr::IndexBetween ||
         e.kind == Expr::IndexMulti;
}

// stanc leaves these calls in MIR rather than folding them: four have
// non-finite/platform values, while the mathematical constants are still part
// of the same language surface. Keep name recognition and values together so
// the StanLIR lowering and MirInterp cannot grow different
// subsets. FnNegInf is the optimizer's internal spelling of the same
// negative-infinity constant.
enum class NullaryConstantKind : uint8_t {
  E,
  Pi,
  Log2,
  Log10,
  Sqrt2,
  MachinePrecision,
  NegativeInfinity,
  PositiveInfinity,
  NotANumber,
};

inline std::optional<NullaryConstantKind> nullary_constant_kind(const Expr& e) {
  if (e.kind != Expr::FunApp || !e.args.empty()) return std::nullopt;
  if (e.fn_lib == Expr::Lib::Internal)
    return e.name == "FnNegInf" ? std::optional<NullaryConstantKind>(
                                      NullaryConstantKind::NegativeInfinity)
                                : std::nullopt;
  if (e.fn_lib != Expr::Lib::StanLib) return std::nullopt;
  if (e.name == "e") return NullaryConstantKind::E;
  if (e.name == "pi") return NullaryConstantKind::Pi;
  if (e.name == "log2") return NullaryConstantKind::Log2;
  if (e.name == "log10") return NullaryConstantKind::Log10;
  if (e.name == "sqrt2") return NullaryConstantKind::Sqrt2;
  if (e.name == "machine_precision")
    return NullaryConstantKind::MachinePrecision;
  if (e.name == "negative_infinity")
    return NullaryConstantKind::NegativeInfinity;
  if (e.name == "positive_infinity")
    return NullaryConstantKind::PositiveInfinity;
  if (e.name == "not_a_number") return NullaryConstantKind::NotANumber;
  return std::nullopt;
}

inline double nullary_constant_value(NullaryConstantKind kind) {
  switch (kind) {
    case NullaryConstantKind::E:
      return 0x1.5bf0a8b145769p+1;
    case NullaryConstantKind::Pi:
      return 0x1.921fb54442d18p+1;
    case NullaryConstantKind::Log2:
      return 0x1.62e42fefa39efp-1;
    case NullaryConstantKind::Log10:
      return 0x1.26bb1bbb55516p+1;
    case NullaryConstantKind::Sqrt2:
      return 0x1.6a09e667f3bcdp+0;
    case NullaryConstantKind::MachinePrecision:
      return std::numeric_limits<double>::epsilon();
    case NullaryConstantKind::NegativeInfinity:
      return -std::numeric_limits<double>::infinity();
    case NullaryConstantKind::PositiveInfinity:
      return std::numeric_limits<double>::infinity();
    case NullaryConstantKind::NotANumber:
      return std::numeric_limits<double>::quiet_NaN();
  }
  return std::numeric_limits<double>::quiet_NaN();
}

inline std::optional<double> nullary_constant(const Expr& e) {
  const auto kind = nullary_constant_kind(e);
  return kind ? std::optional<double>(nullary_constant_value(*kind))
              : std::nullopt;
}

// Calls whose value comes from the evaluation context rather than solely
// from their arguments. Keep their recognition beside the other shared MIR
// call metadata so every backend, effect analysis, and optimizer agrees on
// the spelling and arity. Backends still own the state itself.
enum class StatefulIntrinsicKind : uint8_t { Target };

inline std::optional<StatefulIntrinsicKind> stateful_intrinsic_kind(
    const Expr& e) {
  if (e.kind == Expr::FunApp && e.fn_lib == Expr::Lib::StanLib &&
      e.name == "target" && e.args.empty())
    return StatefulIntrinsicKind::Target;
  return std::nullopt;
}

// Does any argument of the call depend on parameters?
inline bool any_argument_active(const Expr& call) {
  for (const Expr& arg : call.args)
    if (!arg.data_only) return true;
  return false;
}

// A matrix row is a non-contiguous Eigen block.  Transposing it changes the
// logical orientation but not the stride, so an outer elementwise expression
// containing it has no packet access and Stan Math's product reduces in
// ascending scalar order.  Both write_array engines consult this syntactic
// fact before materializing the expression, when the stride is still visible.
inline bool is_matrix_row_value(const Expr& value) {
  const Expr* indexed = &value;
  if (value.kind == Expr::FunApp && value.fn_lib == Expr::Lib::StanLib &&
      (value.name == "Transpose__" || value.name == "transpose") &&
      value.args.size() == 1)
    indexed = &value.args[0];
  if (indexed->kind != Expr::Indexed ||
      indexed->unsized.leaf != UnsizedLeaf::RowVector ||
      indexed->args.empty() || indexed->args[0].kind != Expr::Var ||
      indexed->args[0].unsized.depth != 0 ||
      indexed->args[0].unsized.leaf != UnsizedLeaf::Matrix)
    return false;
  const bool implicit_all =
      indexed->args.size() == 2 && indexed->args[1].kind == Expr::IndexSingle;
  const bool explicit_all = indexed->args.size() == 3 &&
                            indexed->args[1].kind == Expr::IndexSingle &&
                            indexed->args[2].kind == Expr::IndexAll;
  return implicit_all || explicit_all;
}

inline bool reduction_container(const Expr& e) {
  if (e.unsized.depth == 0)
    return e.unsized.leaf == UnsizedLeaf::Vector ||
           e.unsized.leaf == UnsizedLeaf::RowVector ||
           e.unsized.leaf == UnsizedLeaf::Matrix;
  return e.unsized.depth == 1 && (e.unsized.leaf == UnsizedLeaf::Real ||
                                  e.unsized.leaf == UnsizedLeaf::Int);
}

inline bool language_scalar(const Expr& e) {
  return e.unsized.depth == 0 && (e.unsized.leaf == UnsizedLeaf::Int ||
                                  e.unsized.leaf == UnsizedLeaf::Real);
}

inline bool eigen_leaf(const Expr& e) {
  return e.unsized.leaf == UnsizedLeaf::Vector ||
         e.unsized.leaf == UnsizedLeaf::RowVector ||
         e.unsized.leaf == UnsizedLeaf::Matrix;
}

inline uint8_t pow_zero_base_law(const Expr& base, const Expr& exponent,
                                 bool exponent_autodiff) {
  if (exponent_autodiff) return kPowZeroBaseGuarded;
  if (!eigen_leaf(base)) return kPowZeroBaseScalar;
  return eigen_leaf(exponent) ? kPowZeroBaseGuarded : kPowZeroBaseMatrix;
}

inline bool source_unary_elementwise(const std::string& name) {
  bool unary = false;
#define STANLI_SOURCE_UNARY(code, fn_name, value, delta, topology) \
  unary = unary || name == #fn_name;
  STANLI_SCALAR_UNARY_LIST(STANLI_SOURCE_UNARY)
#undef STANLI_SOURCE_UNARY
  return unary || name == "PMinus__" || name == "minus" || name == "exp" ||
         name == "log" || name == "inv_logit" || name == "sqrt" ||
         name == "square" || name == "log1m" || name == "tanh" ||
         name == "trigamma" || name == "std_normal_qf" || name == "logit";
}

inline bool source_binary_elementwise(const std::string& name) {
  bool binary = false;
#define STANLI_SOURCE_BINARY(code, fn_name, fn) \
  binary = binary || name == #fn_name;
  STANLI_SCALAR_BINARY_LIST(STANLI_SOURCE_BINARY)
  STANLI_SCALAR_BINARY_INT_FIRST_LIST(STANLI_SOURCE_BINARY)
  STANLI_SCALAR_BINARY_INT_SECOND_LIST(STANLI_SOURCE_BINARY)
  STANLI_SCALAR_BINARY_INTEGER_LIST(STANLI_SOURCE_BINARY)
#undef STANLI_SOURCE_BINARY
  return binary || name == "Plus__" || name == "Minus__" ||
         name == "EltTimes__" || name == "EltDivide__" || name == "EltPow__" ||
         name == "add" || name == "subtract" || name == "elt_multiply" ||
         name == "elt_divide" || name == "plus";
}

// True for an expression whose value is a new std::vector<double> (or a new
// std::vector<int>, for an array literal): an array literal, or a Stan Math
// call that returns a real array, such as head, tail, segment, rep_array,
// sort_asc, reverse, append_array or exp of an array. Stan Math returns each
// of these by value, so only operator new places its storage, as for an
// array literal. That holds even where the same call on a vector returns a
// view (segment, head, reverse).
inline bool new_std_vector(const Expr& e) {
  if (e.kind != Expr::FunApp) return false;
  if (e.fn_lib == Expr::Lib::Internal)
    return e.name == "FnMakeArray" && reduction_container(e);
  return e.fn_lib == Expr::Lib::StanLib && e.unsized.depth == 1 &&
         e.unsized.leaf == UnsizedLeaf::Real;
}

// Conservative source-level counterpart of Lowering::Val::layout for the MIR
// interpreter. Both product and extrema consume this one classification so a
// newly admitted expression cannot acquire two different grouping rules.
inline ExpressionLayout source_expression_layout(const Expr& e) {
  if (language_scalar(e)) return ExpressionLayout::scalar();
  if (e.kind == Expr::Var && reduction_container(e))
    return ExpressionLayout::direct();
  if (e.kind == Expr::FunApp && e.fn_lib == Expr::Lib::UserDefined &&
      reduction_container(e))
    return ExpressionLayout::direct();
  // A row vector literal is a new Eigen RowVectorXd, whose storage Eigen
  // aligns for its packets, so Stan Math reduces it from lane zero. An array
  // literal is a new std::vector, whose storage only operator new aligns.
  if (e.kind == Expr::FunApp && e.fn_lib == Expr::Lib::Internal &&
      e.name == "FnMakeRowVec" && reduction_container(e))
    return ExpressionLayout::direct();
  // A call that returns a new std::vector has a length that is not known
  // here. Its layout is then known only if every start is packet aligned.
  if (new_std_vector(e))
    return new_std_vector_layout(e.name == "FnMakeArray"
                                     ? static_cast<int64_t>(e.args.size())
                                     : std::numeric_limits<int64_t>::max());
  if (is_matrix_row_value(e)) return ExpressionLayout::scalar();
  if (e.kind == Expr::Indexed && reduction_container(e) && !e.args.empty()) {
    const Expr& base = e.args[0];
    if (base.kind != Expr::Var || e.args.size() < 2)
      return ExpressionLayout::unknown();
    const Expr& index = e.args[1];
    if (base.unsized.depth > 0) {
      // Single outer-array indices expose an independently owning Eigen leaf.
      // A following range then has a phase relative to that leaf, never the
      // flattened offset of the preceding array elements. Non-single outer
      // indices instead build a new std::vector result at offset zero.
      bool selected_one_leaf = base.unsized.leaf == UnsizedLeaf::Vector ||
                               base.unsized.leaf == UnsizedLeaf::RowVector;
      for (uint8_t i = 0; i < base.unsized.depth; ++i)
        selected_one_leaf = selected_one_leaf && i + 1 < e.args.size() &&
                            e.args[i + 1].kind == Expr::IndexSingle;
      const size_t leaf_index = static_cast<size_t>(base.unsized.depth) + 1;
      if (selected_one_leaf && leaf_index < e.args.size()) {
        const Expr& inner = e.args[leaf_index];
        if (!is_index(inner)) return ExpressionLayout::unknown();
        if (inner.kind == Expr::IndexMulti) return ExpressionLayout::scalar();
        if ((inner.kind == Expr::IndexBetween ||
             inner.kind == Expr::IndexUpfrom) &&
            !inner.args.empty() && inner.args[0].kind == Expr::LitInt &&
            inner.args[0].lit_i >= 1)
          return ExpressionLayout::direct(
              static_cast<int64_t>(inner.args[0].lit_i - 1));
        if (inner.kind != Expr::IndexAll) return ExpressionLayout::unknown();
      }
      return ExpressionLayout::direct();
    }
    if (!is_index(index)) return ExpressionLayout::unknown();
    if (index.kind == Expr::IndexMulti) return ExpressionLayout::scalar();
    if ((index.kind == Expr::IndexBetween || index.kind == Expr::IndexUpfrom) &&
        !index.args.empty() && index.args[0].kind == Expr::LitInt &&
        index.args[0].lit_i >= 1)
      return ExpressionLayout::direct(
          static_cast<int64_t>(index.args[0].lit_i - 1));
    if (index.kind == Expr::IndexAll) return source_expression_layout(base);
    return ExpressionLayout::unknown();
  }
  if (e.kind != Expr::FunApp || e.fn_lib != Expr::Lib::StanLib ||
      !reduction_container(e))
    return ExpressionLayout::unknown();
  if (e.name == "segment" && e.args.size() == 3 &&
      e.args[1].kind == Expr::LitInt && e.args[1].lit_i >= 1)
    return expression_layout::contiguous(
        source_expression_layout(e.args[0]),
        static_cast<int64_t>(e.args[1].lit_i - 1));
  if (e.args.size() == 1 &&
      (e.name == "Transpose__" || e.name == "transpose")) {
    if (e.unsized.leaf == UnsizedLeaf::Matrix)
      return ExpressionLayout::unknown();
    return source_expression_layout(e.args[0]);
  }
  if (e.args.size() == 1 && (e.name == "PPlus__" || e.name == "plus"))
    return source_expression_layout(e.args[0]);
  if (e.name == "softmax" || e.name == "log_softmax" ||
      e.name == "cumulative_sum" || e.name == "rep_vector" ||
      e.name == "rep_row_vector" || e.name == "to_vector" ||
      e.name == "to_row_vector")
    return ExpressionLayout::packet();
  if (e.args.size() == 1 && source_unary_elementwise(e.name)) {
    const ExpressionLayout input = source_expression_layout(e.args[0]);
    if (!input.known()) return ExpressionLayout::unknown();
    return input.packet_access() ? ExpressionLayout::packet()
                                 : ExpressionLayout::scalar();
  }
  if (e.args.size() == 2 && source_binary_elementwise(e.name)) {
    bool saw_container = false;
    bool all_known = true;
    bool all_packet_access = true;
    for (const Expr& operand : e.args) {
      if (language_scalar(operand)) continue;
      if (!reduction_container(operand)) return ExpressionLayout::unknown();
      const ExpressionLayout input = source_expression_layout(operand);
      saw_container = true;
      all_known = all_known && input.known();
      all_packet_access = all_packet_access && input.packet_access();
    }
    if (!saw_container) return ExpressionLayout::unknown();
    return expression_layout::elementwise(false, true, all_known,
                                          all_packet_access);
  }
  return ExpressionLayout::unknown();
}

// The layout that Stan Math's max and min see for an argument of `n`
// elements. The lowerer and the MIR interpreter both call this with the
// length that they evaluated, so a new std::vector gets the same layout in
// both.
inline ExpressionLayout extrema_layout(const Expr& e, int64_t n) {
  return new_std_vector(e) ? new_std_vector_layout(n)
                           : source_expression_layout(e);
}

// True for a new std::vector of `n` elements whose packet phase depends on
// where operator new places its storage (new_std_vector_layout is unknown).
// Stan Math's max and min of it can then differ from run to run when the
// values hold a NaN or a tie of +0 and -0.
inline bool allocation_phased(const Expr& e, int64_t n) {
  return new_std_vector(e) && !new_std_vector_layout(n).known();
}

// min/max is overloaded across scalars, arrays, matrices, and Eigen
// expressions. The overload surface is independent of expression provenance;
// the graph lowerer obtains the latter from Val::layout after lowering.
enum class ExtremaKind : uint8_t { Legacy, Min, Max };

enum class ExtremaSurface : uint8_t {
  Legacy,
  RealVector,
  RealMatrix,
  RealArray,
  IntArray,
  IntPair,
};

struct ExtremaCall {
  ExtremaKind kind = ExtremaKind::Legacy;
  ExtremaSurface surface = ExtremaSurface::Legacy;
};

inline bool extrema_typed(const Expr& e, UnsizedLeaf leaf, uint8_t depth) {
  return e.unsized.leaf == leaf && e.unsized.depth == depth;
}

// Determine the overload from language-level types only. A vector expression
// or a gathered array element is still the same overload as its named source;
// ExpressionLayout decides whether the native kernel can reproduce its
// evaluation grouping.
inline ExtremaSurface extrema_container(const Expr& arg) {
  if (extrema_typed(arg, UnsizedLeaf::Vector, 0) ||
      extrema_typed(arg, UnsizedLeaf::RowVector, 0))
    return ExtremaSurface::RealVector;
  if (extrema_typed(arg, UnsizedLeaf::Matrix, 0))
    return ExtremaSurface::RealMatrix;
  if (extrema_typed(arg, UnsizedLeaf::Real, 1))
    return ExtremaSurface::RealArray;
  if (extrema_typed(arg, UnsizedLeaf::Int, 1)) return ExtremaSurface::IntArray;
  return ExtremaSurface::Legacy;
}

inline ExtremaCall extrema_call(const Expr& call) {
  if (call.kind != Expr::FunApp || call.fn_lib != Expr::Lib::StanLib) return {};
  ExtremaKind kind = ExtremaKind::Legacy;
  if (call.name == "min")
    kind = ExtremaKind::Min;
  else if (call.name == "max")
    kind = ExtremaKind::Max;
  else
    return {};

  const bool real_result = extrema_typed(call, UnsizedLeaf::Real, 0);
  const bool int_result = extrema_typed(call, UnsizedLeaf::Int, 0);
  if (call.args.size() == 2) {
    if (!int_result || !extrema_typed(call.args[0], UnsizedLeaf::Int, 0) ||
        !extrema_typed(call.args[1], UnsizedLeaf::Int, 0))
      return {};
    return {kind, ExtremaSurface::IntPair};
  }
  if (call.args.size() != 1) return {};
  const ExtremaSurface surface = extrema_container(call.args[0]);
  if (surface == ExtremaSurface::Legacy) return {};
  const bool result_matches =
      surface == ExtremaSurface::IntArray ? int_result : real_result;
  return result_matches ? ExtremaCall{kind, surface} : ExtremaCall{};
}

struct Transform {
  // The names are stanc3's own MIR tags, so a new transform in the
  // compiler is greppable here.
  enum Kind {
    Identity,
    Lower,
    Upper,
    LowerUpper,
    Offset,
    Multiplier,
    OffsetMultiplier,
    Simplex,
    Ordered,
    PositiveOrdered,
    CholeskyCorr,
    UnitVector,
    SumToZero,
    Correlation,
    Covariance,
    CholeskyCov,
    StochasticColumn,
    StochasticRow,
    Unsupported
  } kind = Identity;
  std::vector<Expr> args;
  std::string raw;
};

inline bool is_structured_check(Transform::Kind kind) {
  switch (kind) {
    case Transform::Simplex:
    case Transform::Ordered:
    case Transform::PositiveOrdered:
    case Transform::CholeskyCorr:
    case Transform::UnitVector:
    case Transform::SumToZero:
    case Transform::Correlation:
    case Transform::Covariance:
    case Transform::CholeskyCov:
    case Transform::StochasticColumn:
    case Transform::StochasticRow:
      return true;
    default:
      return false;
  }
}

inline bool is_matrix_only_check(Transform::Kind kind) {
  switch (kind) {
    case Transform::CholeskyCorr:
    case Transform::Correlation:
    case Transform::Covariance:
    case Transform::CholeskyCov:
    case Transform::StochasticColumn:
    case Transform::StochasticRow:
      return true;
    default:
      return false;
  }
}

struct SizedType {
  std::string base;        // SInt SReal SVector SRowVector SMatrix SArray ...
  std::vector<Expr> dims;  // outer-to-inner for SArray chains
  std::string elem_base;   // for SArray: the innermost element base
  std::string raw;         // Unsupported diagnostics
  // stanc also uses unsized declarations for optimizer temporaries. Their
  // shape is supplied by the first whole-variable assignment.
  UnsizedView unsized;
};

inline bool is_complex(const SizedType& t) {
  const std::string& leaf = t.base == "SArray" ? t.elem_base : t.base;
  return leaf.rfind("SComplex", 0) == 0;
}

// How print, reject and fatal_error spell an array of tuples whose leaves
// are separate arguments. An Argument item takes one argument and prints it
// as itself. A Tuple item prints a `depth`-dimensional array of tuples,
// `[(1,[2,3]),(4,[5,6])]`; its components take consecutive arguments, each
// an array whose first `depth` dimensions are the tuple array's.
struct PrintItem {
  enum class Kind : uint8_t { Argument, Tuple } kind = Kind::Argument;
  uint8_t depth = 0;                  // Tuple
  std::vector<PrintItem> components;  // Tuple
};

struct Stmt {
  enum Kind : uint8_t {
    Decl,
    Assignment,
    TargetPE,
    Block,
    SList,
    For,
    IfElse,
    While,
    NRFunApp,
    Return,
    Break,
    Continue,
    Skip,
    Unsupported,
    // `(a, b) = f(x)`: each value the call returns goes to one declared
    // variable, in order. The call is `rhs`; the targets are the Var
    // expressions in `fn_args`.
    MultiAssign
  } kind = Unsupported;
  // The small fields are kept together so that they pack into one word.
  bool decl_data_only = false;  // Decl
  bool has_init = false;        // Decl
  // TargetPE: `jacobian += target`, a TargetPE that belongs to the change of
  // variables. Every evaluation includes the Jacobian, so it adds to the
  // target alike.
  bool jacobian = false;
  Expr::Lib fn_lib = Expr::Lib::StanLib;  // NRFunApp
  FnSuffix fn_suffix = FnSuffix::Plain;   // NRFunApp
  // Decl
  std::string decl_id;
  SizedType decl_type;
  Expr init;
  // Set iff the initializer, or an assignment's value, is FnReadParam.
  std::optional<Transform> read_transform;
  std::vector<Expr> read_dims;  // FnReadParam dims
  // Assignment
  std::string lhs;
  std::vector<Expr> lhs_idx;
  // Assignment; the call of a MultiAssign; the value of a Return that
  // has one value (`has_init` is then set).
  Expr rhs;
  // TargetPE
  Expr target;
  // NRFunApp
  std::string fn_name;
  std::string fn_overload;  // as on Expr
  // NRFunApp arguments; a MultiAssign's targets; the values of a Return
  // from a function with more than one result.
  std::vector<Expr> fn_args;
  // FnPrint, FnReject and FnFatalError that print an array of tuples: how
  // the items take `fn_args`. Empty when each argument prints as itself.
  std::vector<PrintItem> print_layout;
  // FnCheck: the relation lives in the CompilerInternal payload rather than
  // the ordinary argument list. The first fn_arg is the value and the rest
  // are its bounds.
  std::optional<Transform> check_transform;
  std::string check_var_name;
  // FnWriteParam in transform_inits: the transform to INVERT, so that a
  // constrained value supplied by the user becomes a free one. write_array's
  // own FnWriteParam leaves this empty -- its value is constrained already.
  // The decoder splits this out of the one optional-transform slot the wire
  // shares with FnCheck, so consumers never have to ask which meaning a
  // transform carries.
  std::optional<Transform> write_transform;
  // For
  std::string loopvar;
  Expr lower, upper;
  // IfElse
  Expr cond;
  // Block / SList / For body / IfElse (then at body[0], else at body[1] if
  // present, each wrapped as its own Stmt)
  std::vector<Stmt> body;
  std::string raw;
};

#ifdef _LIBCPP_VERSION
// Lowering copies MIR nodes often, so every program pays for their size.
static_assert(sizeof(void*) != 8 || sizeof(Expr) == 184, "Expr grew");
static_assert(sizeof(void*) != 8 || sizeof(Stmt) == 1696, "Stmt grew");
#endif

// Each variable the statement itself assigns, whole or in part: an
// Assignment's lhs, or each target of a MultiAssign. Child statements are
// the caller's to walk.
template <class F>
void for_each_assigned(const Stmt& s, F visit) {
  if (s.kind == Stmt::Assignment) visit(s.lhs);
  if (s.kind == Stmt::MultiAssign)
    for (const Expr& target : s.fn_args) visit(target.name);
}

// A user function called as a statement, as the call expression the
// function machinery takes. It has no value, so its type stays empty.
inline std::optional<Expr> user_defined_statement_call(const Stmt& s) {
  if (s.kind != Stmt::NRFunApp || s.fn_lib != Expr::Lib::UserDefined)
    return std::nullopt;
  Expr call;
  call.kind = Expr::FunApp;
  call.fn_lib = Expr::Lib::UserDefined;
  call.name = s.fn_name;
  call.fn_suffix = s.fn_suffix;
  call.fn_overload = s.fn_overload;
  call.args = s.fn_args;
  call.raw = s.raw;
  return call;
}

// The function a statement calls, when it is a compiler-internal or a Stan
// library one; empty otherwise, so a user function can never be mistaken
// for one of these by name.
inline std::string_view internal_name(const Stmt& s) {
  return s.kind == Stmt::NRFunApp && s.fn_lib == Expr::Lib::Internal
             ? std::string_view(s.fn_name)
             : std::string_view();
}

inline std::string_view library_name(const Stmt& s) {
  return s.kind == Stmt::NRFunApp && s.fn_lib == Expr::Lib::StanLib
             ? std::string_view(s.fn_name)
             : std::string_view();
}

// CmdStan instantiates a user `_lp` function, and a user density called as
// `_lupdf`/`_lupmf`, with the caller's propto__. Other calls get false.
inline bool inherits_propto(const Expr& call) {
  return call.fn_propto || call.fn_suffix == FnSuffix::Target;
}

// Whether CmdStan instantiates `e` as a var, which decides the terms propto
// drops. The adlevel is right for a variable at the top level, but not for a
// variable inside a user function body, where CmdStan's types come from the
// call's actual arguments. Nor is it right for an indexed formal that stanc3's
// inliner substituted in the inlined MIR of the fixtures that
// tools/gen_fixtures.py writes: `s[i]` keeps the formal's adlevel when `s`
// becomes data. So read variables through `var_autodiff` and derive the rest
// from them. `promoted_autodiff` is the type a promotion to a var produces.
template <class VarAutodiff>
bool instantiated_autodiff(const Expr& e, bool promoted_autodiff,
                           const VarAutodiff& var_autodiff) {
  if (e.unsized.leaf == UnsizedLeaf::Int || e.data_only) return false;
  if (e.promoted) return promoted_autodiff;
  if (e.kind == Expr::Var) return var_autodiff(e);
  const auto recurse = [&](const Expr& arg) {
    return instantiated_autodiff(arg, promoted_autodiff, var_autodiff);
  };
  if (e.kind == Expr::TernaryIf && e.args.size() == 3)
    return recurse(e.args[1]) || recurse(e.args[2]);
  if (e.kind == Expr::FunApp &&
      (e.name == "algebra_solver" || e.name == "algebra_solver_newton") &&
      e.args.size() >= 3)
    return recurse(e.args[2]);
  for (const Expr& arg : e.args)
    if (recurse(arg)) return true;
  return false;
}

// Every expression a statement holds itself: its own slots, the declared
// extents and the arguments of its transforms. Child statements are the
// caller's to walk.
template <class TypeRef, class F>
void for_each_dim(TypeRef& type, F&& visit) {
  for (auto& e : type.dims) visit(e);
}

template <class TransformRef, class F>
void for_each_transform_arg(TransformRef& transform, F&& visit) {
  for (auto& e : transform.args) visit(e);
}

template <class StmtRef, class F>
void for_each_expr_of(StmtRef& s, F& visit) {
  for (auto* e : {&s.init, &s.rhs, &s.target, &s.lower, &s.upper, &s.cond})
    visit(*e);
  for (auto* expressions : {&s.read_dims, &s.lhs_idx, &s.fn_args})
    for (auto& e : *expressions) visit(e);
  for_each_dim(s.decl_type, visit);
  for (auto* transform :
       {&s.read_transform, &s.check_transform, &s.write_transform})
    if (*transform) for_each_transform_arg(**transform, visit);
}

template <class F>
void for_each_expr(const Stmt& s, F visit) {
  for_each_expr_of(s, visit);
}

template <class F>
void for_each_expr(Stmt& s, F visit) {
  for_each_expr_of(s, visit);
}

// Every identifier a statement or expression spells: variables, declared
// names, loop variables and call names. Over-approximating is safe for
// callers that restrict lowering state to these names.
inline void collect_names(const Expr& e, std::set<std::string>* names) {
  if (!e.name.empty()) names->insert(e.name);
  for (const Expr& arg : e.args) collect_names(arg, names);
}

inline void collect_names(const Stmt& s, std::set<std::string>* names) {
  for (const std::string* name :
       {&s.decl_id, &s.lhs, &s.loopvar, &s.fn_name, &s.check_var_name})
    if (!name->empty()) names->insert(*name);
  for_each_expr(s, [&](const Expr& e) { collect_names(e, names); });
  for (const Stmt& child : s.body) collect_names(child, names);
}

struct FunAnnotation {
  std::string name;
  std::vector<std::string> args;
};

struct FunDef {
  std::string name;
  // The signature that tells this overload apart, when the name has more
  // than one; empty otherwise. The reader assigns it.
  std::string overload;
  std::vector<std::string> arg_names;
  std::vector<UnsizedView> arg_views;
  std::vector<bool> arg_data_only;
  // What the function returns: nothing, one value, or, for a function
  // returning a tuple, one value per leaf of the tuple, depth first. A
  // call of a function with more than one result is a MultiAssign's call.
  std::vector<UnsizedView> results;
  std::vector<Stmt> body;
  // The declaration annotations on the definition, in source order, with
  // their arguments: `@vjp(f_vjp)` is {"vjp", {"f_vjp"}}.
  std::vector<FunAnnotation> annotations;
  // The pullback that `@vjp(name)` names, or null without one.
  const std::string* vjp_fn() const { return named_fn("vjp"); }
  // The function that `@grad(name)` names, which returns f's value and its
  // partial derivatives, or null without one.
  const std::string* grad_fn() const { return named_fn("grad"); }

 private:
  // The one argument of the annotation `name`. Any other number of
  // arguments is an error: stanc3 never writes one, and a form that the
  // runtime does not know must not fall back to differentiating f's body.
  const std::string* named_fn(std::string_view name) const {
    for (const FunAnnotation& a : annotations) {
      if (a.name != name) continue;
      if (a.args.size() != 1)
        throw std::runtime_error("function '" + this->name + "': @" +
                                 std::string(name) +
                                 " takes exactly one function name, found " +
                                 std::to_string(a.args.size()) + " arguments");
      return &a.args[0];
    }
    return nullptr;
  }
};

// A density (_lpdf or _lpmf) that `@vectorize` marks, without @vjp or
// @grad. A call of one with propto (`~`, `_lupdf`, `_lupmf`) runs its body
// without the top-level additive terms of its result that read no autodiff
// argument, as Stan's own densities drop them; its checks still run. Both
// engines run the same rewritten body (user_density_propto_terms in
// Lowerer::user_call and MirInterp::udf_scope).
inline bool propto_user_density(const FunDef& f) {
  const auto ends_with = [&](std::string_view suffix) {
    return f.name.size() >= suffix.size() &&
           std::string_view(f.name).substr(f.name.size() - suffix.size()) ==
               suffix;
  };
  if (!ends_with("_lpdf") && !ends_with("_lpmf")) return false;
  bool vectorized = false;
  for (const FunAnnotation& a : f.annotations) {
    if (a.name == "vjp" || a.name == "grad") return false;
    vectorized = vectorized || a.name == "vectorize";
  }
  return vectorized;
}

// A variable write_array emits: a parameter, transformed parameter or
// generated quantity, with its constrained type.
struct OutputVar {
  std::string name;
  enum class Block : uint8_t {
    Parameters,
    TransformedParameters,
    GeneratedQuantities
  } block = Block::Parameters;
  SizedType type;
  std::vector<std::string> annotations;
};

struct Program {
  std::vector<std::pair<std::string, SizedType>> input_vars;
  std::vector<Stmt> prepare_data;
  std::vector<Stmt> log_prob;
  // stanc3's `generate_quantities` is the whole write_array body: it re-reads
  // the unconstrained draw, recomputes the transformed parameters, runs the
  // generated quantities block, and marks each CSV column with an
  // FnWriteParam. stanc3 separates the three sections with early-return
  // guards on its emit flags; stanli always emits every section, so the
  // readers drop the guards and keep where each section begins, as indices
  // into this list.
  std::vector<Stmt> generate_quantities;
  size_t transformed_parameters_begin = 0;
  size_t generated_quantities_begin = 0;
  // stanc3's `transform_inits`: reads each parameter by name from a caller
  // supplied context (FnReadData names the PARAMETER here, not model data)
  // and emits one FnWriteParam per parameter carrying the transform to
  // invert. This is the inverse direction of the log_prob graph's
  // FnReadParam constrains, and the only place stanli can learn it.
  std::vector<Stmt> transform_inits;
  std::vector<FunDef> fun_defs;
  // The parameters, transformed parameters and generated quantities in
  // the order write_array emits them, which is CmdStan's column order.
  std::vector<OutputVar> output_vars;
  // The tuple input and output variables, which the compiler split into
  // one variable per leaf. A tuple input appears in `input_vars` as its
  // leaves; a tuple output keeps its own entry in `output_vars`. Null for
  // a program without them.
  std::shared_ptr<const detail::TupleInterface> tuples;
  // Deepest nesting of statements and expressions the reader met.
  unsigned nesting = 0;
};

// Higher-order Stan functions carry their callback as a bare Var rather than
// a user-function call.  Keep family recognition here so graph lowering, the
// register compiler, the interpreter, and effect analysis cannot acquire
// different lists as support grows.

enum class HigherOrderFamily : uint8_t {
  ReduceSum,
  MapRect,
  Algebra,
  Integrate1D,
  Ode,
  Dae,
};

struct HigherOrderCall {
  HigherOrderFamily family;
};

enum class QuadratureMethod : uint8_t {
  Integrate1D,
  DoubleExponential,
  GaussKronrod,
};

struct QuadratureCall {
  QuadratureMethod method;
  bool legacy = false;
  bool with_tolerance = false;
  size_t callback_args_begin = 3;
};

enum class OdeMethod : uint8_t { Rk45, Bdf, Adams, Ckrk, Adjoint };

struct OdeCall {
  OdeMethod method;
  bool legacy = false;
  bool with_tolerance = false;
  // First callback argument after (f, y0, t0, ts) and optional controls.
  size_t callback_args_begin = 4;
};

struct DaeCall {
  bool with_tolerance = false;
  // First callback argument after (f, y0, yp0, t0, ts) and optional controls.
  size_t callback_args_begin = 5;
};

inline std::optional<DaeCall> dae_call(std::string_view name) {
  if (name == "dae") return DaeCall{};
  if (name == "dae_tol") return DaeCall{true, 8};
  return {};
}

enum class AlgebraMethod : uint8_t { Powell, Newton };

struct AlgebraCall {
  AlgebraMethod method;
  bool legacy = false;
  bool with_tolerance = false;
  size_t callback_args_begin = 2;
};

inline std::optional<AlgebraCall> algebra_call(std::string_view name) {
  if (name == "algebra_solver") return AlgebraCall{AlgebraMethod::Powell, true};
  if (name == "algebra_solver_newton")
    return AlgebraCall{AlgebraMethod::Newton, true};
  if (name == "solve_newton") return AlgebraCall{AlgebraMethod::Newton};
  if (name == "solve_powell") return AlgebraCall{AlgebraMethod::Powell};
  if (name == "solve_newton_tol")
    return AlgebraCall{AlgebraMethod::Newton, false, true, 5};
  if (name == "solve_powell_tol")
    return AlgebraCall{AlgebraMethod::Powell, false, true, 5};
  return {};
}

inline std::optional<OdeCall> ode_call(std::string_view name) {
  if (name == "integrate_ode") return OdeCall{OdeMethod::Rk45, true, false, 4};
  if (name == "integrate_ode_rk45")
    return OdeCall{OdeMethod::Rk45, true, false, 4};
  if (name == "integrate_ode_bdf")
    return OdeCall{OdeMethod::Bdf, true, false, 4};
  if (name == "integrate_ode_adams")
    return OdeCall{OdeMethod::Adams, true, false, 4};
  if (name == "ode_rk45") return OdeCall{OdeMethod::Rk45};
  if (name == "ode_bdf") return OdeCall{OdeMethod::Bdf};
  if (name == "ode_adams") return OdeCall{OdeMethod::Adams};
  if (name == "ode_ckrk") return OdeCall{OdeMethod::Ckrk};
  if (name == "ode_rk45_tol") return OdeCall{OdeMethod::Rk45, false, true, 7};
  if (name == "ode_bdf_tol") return OdeCall{OdeMethod::Bdf, false, true, 7};
  if (name == "ode_adams_tol") return OdeCall{OdeMethod::Adams, false, true, 7};
  if (name == "ode_ckrk_tol") return OdeCall{OdeMethod::Ckrk, false, true, 7};
  if (name == "ode_adjoint_tol_ctl")
    return OdeCall{OdeMethod::Adjoint, false, true, 15};
  return {};
}

inline std::optional<QuadratureCall> quadrature_call(std::string_view name) {
  if (name == "integrate_1d")
    return QuadratureCall{QuadratureMethod::Integrate1D, true, false, 3};
  if (name == "integrate_1d_double_exponential")
    return QuadratureCall{QuadratureMethod::DoubleExponential, false, false, 3};
  if (name == "integrate_1d_double_exponential_tol")
    return QuadratureCall{QuadratureMethod::DoubleExponential, false, true, 6};
  if (name == "integrate_1d_gauss_kronrod")
    return QuadratureCall{QuadratureMethod::GaussKronrod, false, false, 3};
  if (name == "integrate_1d_gauss_kronrod_tol")
    return QuadratureCall{QuadratureMethod::GaussKronrod, false, true, 6};
  return {};
}

inline std::optional<HigherOrderCall> higher_order_call(const Expr& e) {
  if (e.kind != Expr::FunApp || e.fn_lib != Expr::Lib::StanLib) return {};
  const std::string_view name = e.name;
  if (name == "reduce_sum" || name == "reduce_sum_static")
    return HigherOrderCall{HigherOrderFamily::ReduceSum};
  if (name == "map_rect") return HigherOrderCall{HigherOrderFamily::MapRect};
  if (algebra_call(name)) return HigherOrderCall{HigherOrderFamily::Algebra};
  if (quadrature_call(name))
    return HigherOrderCall{HigherOrderFamily::Integrate1D};
  if (ode_call(name)) return HigherOrderCall{HigherOrderFamily::Ode};
  if (dae_call(name)) return HigherOrderCall{HigherOrderFamily::Dae};
  return {};
}

inline bool is_reduce_sum(const Expr& e) {
  const auto call = higher_order_call(e);
  return call && call->family == HigherOrderFamily::ReduceSum;
}

// The formals reduce_sum calls its partial-sum function with, in order: the
// slice, its two bounds, then every shared argument unchanged.
inline std::vector<UnsizedView> reduce_sum_partial_views(const Expr& e) {
  std::vector<UnsizedView> views;
  if (e.args.size() < 3) return views;
  views.reserve(e.args.size());
  views.push_back(e.args[1].unsized);
  views.push_back({0, UnsizedLeaf::Int});
  views.push_back({0, UnsizedLeaf::Int});
  for (size_t i = 3; i < e.args.size(); ++i) views.push_back(e.args[i].unsized);
  return views;
}

// User functions are looked up by name and overload together.
inline std::string function_key(const std::string& name,
                                const std::string& overload) {
  return name + overload;
}

inline std::string function_key(const FunDef& f) {
  return function_key(f.name, f.overload);
}

// The key of the function a call, a statement call, or a callback Var names.
template <class Call>
std::string function_key(const Call& call) {
  if constexpr (std::is_same_v<Call, Stmt>)
    return function_key(call.fn_name, call.fn_overload);
  else
    return function_key(call.name, call.fn_overload);
}

template <class Call>
const FunDef* find_function(const std::map<std::string, const FunDef*>& funs,
                            const Call& call) {
  const auto found = funs.find(function_key(call));
  return found == funs.end() ? nullptr : found->second;
}

// Assigns each of write_array's FnWriteParam statements, in execution
// order, to the output variable whose values it writes, and to the part of
// that variable it falls in. A tuple variable's parts are its leaves, in
// order; any other variable is one part. stanc3 emits the variables in
// output_vars order. A write that reads a later output variable by name
// belongs to it once the current variable has all its columns. A write the
// optimizer turned into a literal, or into a read of another variable, no
// longer names its variable; it belongs to the first variable whose parts are
// not all written yet. An empty part counts as written once a write of no
// columns has taken it, so writes of empty leaves stay with their tuple.
class OutputCursor {
 public:
  OutputCursor() = default;
  // `whole_leaf_tuples` names the tuple variables that hold no array of
  // tuples. Each of their leaves gets one write if it is written whole, or
  // writes of one column each.
  explicit OutputCursor(const std::vector<OutputVar>& vars,
                        std::set<std::string> whole_leaf_tuples = {})
      : vars_(&vars), whole_leaf_tuples_(std::move(whole_leaf_tuples)) {}

  // `named` is the variable the write reads, or empty when there is none,
  // and `named_part` the part of it the write reads, if known. `parts(var)`
  // evaluates the column count of each of a variable's parts. Returns null
  // when the write fits no output variable.
  template <class Parts>
  const OutputVar* take(const std::string& named,
                        std::optional<size_t> named_part, int64_t width,
                        Parts parts) {
    part_taken_.reset();
    if (!vars_) return nullptr;
    for (size_t k = next_; !named.empty() && k < vars_->size(); ++k)
      if ((*vars_)[k].name == named) {
        const std::vector<int64_t> p = parts((*vars_)[k]);
        // The optimizer may have made a later variable a copy of this
        // one, which is then already written, or this variable a copy of a
        // later one, while columns of this one are still to come.
        if (k == next_ && written_ + width > total(p)) break;
        if (k != next_ && !all_written(k, parts)) break;
        if (k != next_) {
          next_ = k;
          written_ = 0;
          part_ = 0;
        }
        place(p, width, named_part);
        return &(*vars_)[next_];
      }
    for (; next_ < vars_->size(); ++next_, written_ = 0, part_ = 0) {
      const std::vector<int64_t> p = parts((*vars_)[next_]);
      const int64_t all = total(p);
      if (written_ + width > all) {
        if (written_ > 0 && written_ < all) return nullptr;
        continue;
      }
      // A write of no columns stays with such a tuple only in an empty
      // leaf not yet taken. Another variable can take any number of them.
      const bool whole_leaves = whole_leaf_tuples_.count((*vars_)[next_].name);
      if (written_ < all || (width == 0 && written_ == 0 && !whole_leaves) ||
          (width == 0 && find_part(p, width) < p.size())) {
        place(p, width, std::nullopt);
        return &(*vars_)[next_];
      }
    }
    return nullptr;
  }

  // The part of its variable the last write taken lies within, or empty
  // when it covers more than one part.
  std::optional<size_t> part() const { return part_taken_; }

 private:
  // Whether the variables before vars_[k] have no columns left to write.
  template <class Parts>
  bool all_written(size_t k, Parts& parts) const {
    if (written_ < total(parts((*vars_)[next_]))) return false;
    for (size_t j = next_ + 1; j < k; ++j)
      if (total(parts((*vars_)[j])) > 0) return false;
    return true;
  }

  static int64_t total(const std::vector<int64_t>& parts) {
    int64_t sum = 0;
    for (int64_t n : parts) sum += n;
    return sum;
  }

  // Whether a write of `width` columns at column written_ can start in
  // part k, which begins at column `start`: k holds that column, or for a
  // write of no columns k is an empty part there.
  bool starts_in(const std::vector<int64_t>& parts, size_t k, int64_t start,
                 int64_t width) const {
    return width == 0 ? parts[k] == 0 && start == written_
                      : start <= written_ && written_ < start + parts[k];
  }

  // The first part from part_ on that such a write starts in, or
  // parts.size() when there is none.
  size_t find_part(const std::vector<int64_t>& parts, int64_t width) const {
    int64_t start = 0;
    for (size_t k = 0; k < part_ && k < parts.size(); ++k) start += parts[k];
    for (size_t k = part_; k < parts.size(); start += parts[k++]) {
      if (starts_in(parts, k, start, width)) return k;
      if (start > written_) break;
    }
    return parts.size();
  }

  // Place the write in the part it reads when it can start there: a leaf
  // that got no write, such as an empty array of vectors, leaves an empty
  // part at the same column.
  void place(const std::vector<int64_t>& parts, int64_t width,
             std::optional<size_t> named_part) {
    size_t k = find_part(parts, width);
    if (named_part && *named_part < parts.size()) {
      int64_t start = 0;
      for (size_t j = 0; j < *named_part; ++j) start += parts[j];
      if (starts_in(parts, *named_part, start, width)) k = *named_part;
    }
    if (k == parts.size()) {
      written_ += width;
      return;
    }
    int64_t end = 0;
    for (size_t j = 0; j <= k; ++j) end += parts[j];
    if (written_ + width <= end) part_taken_ = k;
    written_ += width;
    part_ = written_ >= end ? k + 1 : k;
  }

  const std::vector<OutputVar>* vars_ = nullptr;
  std::set<std::string> whole_leaf_tuples_;
  size_t next_ = 0;
  int64_t written_ = 0;  // columns of vars_[next_] written so far
  size_t part_ = 0;      // the first part of vars_[next_] not all written
  std::optional<size_t> part_taken_;
};

inline bool is_density_name(std::string_view name) {
  auto ends = [&](std::string_view suf) {
    return name.size() > suf.size() &&
           name.substr(name.size() - suf.size()) == suf;
  };
  return ends("_lpdf") || ends("_lpmf") || ends("_lupdf") || ends("_lupmf");
}

inline bool expr_has_check_or_density(const Expr& e) {
  if (e.kind == Expr::FunApp) {
    if (is_density_name(e.name) ||
        (e.name.size() >= 6 && e.name.compare(0, 6, "check_") == 0))
      return true;
  }
  for (const auto& a : e.args)
    if (expr_has_check_or_density(a)) return true;
  return false;
}

inline bool stmt_has_check_or_control(const Stmt& s, bool is_tail) {
  if (s.kind == Stmt::NRFunApp) return true;
  if (s.kind == Stmt::Return) {
    if (!is_tail) return true;
    return expr_has_check_or_density(s.rhs);
  }
  if (expr_has_check_or_density(s.init) || expr_has_check_or_density(s.rhs) ||
      expr_has_check_or_density(s.target) ||
      expr_has_check_or_density(s.lower) ||
      expr_has_check_or_density(s.upper) || expr_has_check_or_density(s.cond))
    return true;
  for (const auto& e : s.lhs_idx)
    if (expr_has_check_or_density(e)) return true;
  for (const auto& e : s.fn_args)
    if (expr_has_check_or_density(e)) return true;
  for (const auto& sub : s.body)
    if (stmt_has_check_or_control(sub, false)) return true;
  return false;
}

// For a propto=true density call whose arguments are all data (no autodiff),
// Stan Math runs domain/shape checks and returns 0.0 before evaluating dead
// summands. Trim the pure-math tail after the last check/early-return so dead
// summands (e.g. mdivide_left_tri_low on a 3x2 Cholesky factor) are never
// lowered or evaluated.
inline std::optional<FunDef> density_check_only_prefix(const FunDef& f) {
  if (!is_density_name(f.name) || f.body.empty()) return std::nullopt;
  const std::vector<Stmt>* stmts = &f.body;
  bool wrapped = false;
  if (stmts->size() == 1 &&
      ((*stmts)[0].kind == Stmt::Block || (*stmts)[0].kind == Stmt::SList)) {
    stmts = &(*stmts)[0].body;
    wrapped = true;
  }
  if (stmts->empty()) return std::nullopt;
  if (stmts->back().kind == Stmt::Return &&
      expr_has_check_or_density(stmts->back().rhs))
    return std::nullopt;
  int last_keep = -1;
  for (int i = 0; i < static_cast<int>(stmts->size()); ++i) {
    const bool is_tail = (i + 1 == static_cast<int>(stmts->size()));
    if (stmt_has_check_or_control((*stmts)[static_cast<size_t>(i)], is_tail))
      last_keep = i;
  }
  if (last_keep + 1 >= static_cast<int>(stmts->size())) return std::nullopt;
  FunDef trimmed = f;
  std::vector<Stmt> body(stmts->begin(), stmts->begin() + last_keep + 1);
  Stmt ret;
  ret.kind = Stmt::Return;
  ret.has_init = true;
  ret.rhs.kind = Expr::LitReal;
  ret.rhs.lit = 0.0;
  ret.rhs.data_only = true;
  ret.rhs.unsized.leaf = UnsizedLeaf::Real;
  body.push_back(std::move(ret));
  if (wrapped) {
    trimmed.body[0].body = std::move(body);
  } else {
    trimmed.body = std::move(body);
  }
  return trimmed;
}

}  // namespace mir
}  // namespace stanli

#endif
