#include "mir_reader_internal.hpp"
#include "mir_tuples.hpp"

#include <stanli/large_stack.hpp>
#include <stanli/portable_mir_tags.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace stanli {
namespace mir {
namespace detail {
namespace {

// The envelope of each version that wire_version accepts.
using wire::kMagicSize;
using wire::kMagicV5;
using wire::kMagicV6;
constexpr size_t kMaxInputBytes = size_t{256} * 1024 * 1024;
constexpr size_t kMaxStringBytes = size_t{16} * 1024 * 1024;
constexpr size_t kMaxTotalStringBytes = size_t{256} * 1024 * 1024;
constexpr size_t kMaxListStorageBytes = size_t{256} * 1024 * 1024;
constexpr uint32_t kMaxListItems = 1000000;
constexpr size_t kMaxValues = 10000000;

[[noreturn]] void fail_wire(size_t offset, const std::string& message) {
  throw std::runtime_error("portable mir at byte " + std::to_string(offset) +
                           ": " + message);
}

int base64_value(unsigned char byte) {
  if (byte >= 'A' && byte <= 'Z') return byte - 'A';
  if (byte >= 'a' && byte <= 'z') return byte - 'a' + 26;
  if (byte >= '0' && byte <= '9') return byte - '0' + 52;
  if (byte == '+') return 62;
  if (byte == '/') return 63;
  return -1;
}

std::string decode_payload(std::string_view wire) {
  if (wire.size() > kMaxInputBytes)
    fail_wire(0, "input exceeds 268435456 bytes");
  if (!wire_version(wire)) fail_wire(0, "missing STANLI5 or STANLI6 header");
  const std::string_view encoded = wire.substr(kMagicSize);
  if (encoded.size() % 4 != 0)
    fail_wire(wire.size(), "base64 length is not a multiple of 4");

  size_t decoded_size = (encoded.size() / 4) * 3;
  if (!encoded.empty() && encoded.back() == '=') --decoded_size;
  if (encoded.size() >= 2 && encoded[encoded.size() - 2] == '=') --decoded_size;
  if (decoded_size > kMaxInputBytes)
    fail_wire(0, "decoded payload exceeds 268435456 bytes");

  std::string decoded;
  decoded.reserve(decoded_size);
  for (size_t offset = 0; offset < encoded.size(); offset += 4) {
    const bool last = offset + 4 == encoded.size();
    const unsigned char c0 = static_cast<unsigned char>(encoded[offset]);
    const unsigned char c1 = static_cast<unsigned char>(encoded[offset + 1]);
    const unsigned char c2 = static_cast<unsigned char>(encoded[offset + 2]);
    const unsigned char c3 = static_cast<unsigned char>(encoded[offset + 3]);
    const int a = base64_value(c0);
    const int b = base64_value(c1);
    const int c = c2 == '=' ? -2 : base64_value(c2);
    const int d = c3 == '=' ? -2 : base64_value(c3);
    const size_t wire_offset = kMagicSize + offset;
    if (a < 0 || b < 0 || c == -1 || d == -1)
      fail_wire(wire_offset, "invalid base64 character");
    if (!last && (c < 0 || d < 0))
      fail_wire(wire_offset, "base64 padding before final quartet");
    if (c == -2) {
      if (!last || d != -2) fail_wire(wire_offset, "invalid base64 padding");
      if ((b & 0x0f) != 0) fail_wire(wire_offset, "non-canonical base64 tail");
      decoded.push_back(static_cast<char>((a << 2) | (b >> 4)));
      continue;
    }
    decoded.push_back(static_cast<char>((a << 2) | (b >> 4)));
    decoded.push_back(static_cast<char>((b << 4) | (c >> 2)));
    if (d == -2) {
      if (!last || (c & 0x03) != 0)
        fail_wire(wire_offset, d == -2 && last ? "non-canonical base64 tail"
                                               : "invalid base64 padding");
      continue;
    }
    decoded.push_back(static_cast<char>((c << 6) | d));
  }
  if (decoded.size() != decoded_size)
    fail_wire(wire.size(), "decoded payload length mismatch");
  return decoded;
}

class Reader {
 public:
  explicit Reader(std::string_view bytes) : bytes_(bytes) {
    if (bytes.size() > kMaxInputBytes) fail("input exceeds 268435456 bytes");
  }

  void finish() {
    if (position_ != bytes_.size()) fail("trailing bytes");
  }

  uint8_t u8() {
    count_value();
    require(1);
    return static_cast<uint8_t>(bytes_[position_++]);
  }

  bool boolean() {
    const uint8_t value = u8();
    if (value > 1) fail("boolean is not 0 or 1");
    return value != 0;
  }

  uint32_t u32() {
    count_value();
    require(4);
    uint32_t value = 0;
    for (unsigned i = 0; i < 4; ++i)
      value |= static_cast<uint32_t>(
                   static_cast<unsigned char>(bytes_[position_ + i]))
               << (i * 8);
    position_ += 4;
    return value;
  }

  long i32() {
    const uint32_t bits = u32();
    int32_t value = 0;
    static_assert(sizeof(value) == sizeof(bits), "int32 width");
    std::memcpy(&value, &bits, sizeof(value));
    return static_cast<long>(value);
  }

  double f64() {
    count_value();
    require(8);
    uint64_t bits = 0;
    for (unsigned i = 0; i < 8; ++i)
      bits |= static_cast<uint64_t>(
                  static_cast<unsigned char>(bytes_[position_ + i]))
              << (i * 8);
    position_ += 8;
    static_assert(sizeof(double) == sizeof(bits) &&
                      std::numeric_limits<double>::is_iec559 &&
                      std::numeric_limits<double>::digits == 53,
                  "portable MIR requires IEEE-754 binary64 doubles");
    double value = 0;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
  }

  std::string string() {
    const uint32_t size = u32();
    if (size > kMaxStringBytes) fail("string exceeds 16777216 bytes");
    if (size > kMaxTotalStringBytes - total_string_bytes_)
      fail("decoded strings exceed 268435456 bytes");
    require(size);
    const std::string_view value = bytes_.substr(position_, size);
    validate_utf8(value);
    position_ += size;
    total_string_bytes_ += size;
    return std::string(value);
  }

  uint32_t list_size() {
    const uint32_t size = u32();
    if (size > kMaxListItems) fail("list exceeds 1000000 items");
    // Every encoded item occupies at least one byte. Reject impossible counts
    // before reserve() can allocate based on an attacker-controlled length.
    if (size > remaining()) fail("list count exceeds remaining input");
    return size;
  }

  unsigned peak_depth() const { return peak_; }

  class Depth {
   public:
    explicit Depth(Reader& reader) : reader_(reader) {
      if (reader_.depth_ >= 2 * nesting_limit())
        throw NestingTooDeep("portable mir: nested too deeply (more than " +
                             std::to_string(nesting_limit()) + " levels)");
      reader_.peak_ = std::max(reader_.peak_, ++reader_.depth_);
    }
    ~Depth() { --reader_.depth_; }

   private:
    Reader& reader_;
  };

  template <typename T, typename Read>
  std::vector<T> list(Read read) {
    Depth depth(*this);
    const uint32_t size = list_size();
    std::vector<T> result;
    if (size > (kMaxListStorageBytes - list_storage_bytes_) / sizeof(T))
      fail("decoded list storage exceeds 268435456 bytes");
    list_storage_bytes_ += static_cast<size_t>(size) * sizeof(T);
    result.reserve(size);
    for (uint32_t i = 0; i < size; ++i) result.push_back(read());
    return result;
  }

  [[noreturn]] void fail(const std::string& message) const {
    throw std::runtime_error("portable mir at byte " +
                             std::to_string(position_) + ": " + message);
  }

 private:
  size_t remaining() const { return bytes_.size() - position_; }

  void require(size_t count) const {
    if (count > remaining()) fail("truncated input");
  }

  void count_value() {
    if (++values_ > kMaxValues) fail("document exceeds 10000000 values");
  }

  void validate_utf8(std::string_view value) const {
    const auto continuation = [](unsigned char byte) {
      return (byte & 0xc0) == 0x80;
    };
    for (size_t i = 0; i < value.size();) {
      const unsigned char first = static_cast<unsigned char>(value[i]);
      if (first < 0x80) {
        ++i;
      } else if (first >= 0xc2 && first <= 0xdf) {
        if (i + 1 >= value.size() ||
            !continuation(static_cast<unsigned char>(value[i + 1])))
          fail("invalid UTF-8 string");
        i += 2;
      } else if (first >= 0xe0 && first <= 0xef) {
        if (i + 2 >= value.size()) fail("invalid UTF-8 string");
        const unsigned char second = static_cast<unsigned char>(value[i + 1]);
        const unsigned char third = static_cast<unsigned char>(value[i + 2]);
        if (!continuation(third) ||
            (first == 0xe0   ? second < 0xa0 || second > 0xbf
             : first == 0xed ? second < 0x80 || second > 0x9f
                             : !continuation(second)))
          fail("invalid UTF-8 string");
        i += 3;
      } else if (first >= 0xf0 && first <= 0xf4) {
        if (i + 3 >= value.size()) fail("invalid UTF-8 string");
        const unsigned char second = static_cast<unsigned char>(value[i + 1]);
        if ((first == 0xf0   ? second < 0x90 || second > 0xbf
             : first == 0xf4 ? second < 0x80 || second > 0x8f
                             : !continuation(second)) ||
            !continuation(static_cast<unsigned char>(value[i + 2])) ||
            !continuation(static_cast<unsigned char>(value[i + 3])))
          fail("invalid UTF-8 string");
        i += 4;
      } else {
        fail("invalid UTF-8 string");
      }
    }
  }

  std::string_view bytes_;
  size_t position_ = 0;
  size_t values_ = 0;
  size_t total_string_bytes_ = 0;
  size_t list_storage_bytes_ = 0;
  unsigned depth_ = 0;
  unsigned peak_ = 0;
};

template <typename T, size_t N>
T read_tag(Reader& reader, uint8_t tag, const std::array<T, N>& values,
           const char* diagnostic) {
  if (tag >= values.size()) reader.fail(diagnostic);
  return values[tag];
}

constexpr std::array<UnsizedLeaf, wire::kLeafCount> kLeafTags = {
    UnsizedLeaf::Unknown, UnsizedLeaf::Int,    UnsizedLeaf::Real,
    UnsizedLeaf::Complex, UnsizedLeaf::Vector, UnsizedLeaf::RowVector,
    UnsizedLeaf::Matrix};
static_assert(kLeafTags[wire::kLeafUnknown] == UnsizedLeaf::Unknown);
static_assert(kLeafTags[wire::kLeafInt] == UnsizedLeaf::Int);
static_assert(kLeafTags[wire::kLeafReal] == UnsizedLeaf::Real);
static_assert(kLeafTags[wire::kLeafComplex] == UnsizedLeaf::Complex);
static_assert(kLeafTags[wire::kLeafVector] == UnsizedLeaf::Vector);
static_assert(kLeafTags[wire::kLeafRowVector] == UnsizedLeaf::RowVector);
static_assert(kLeafTags[wire::kLeafMatrix] == UnsizedLeaf::Matrix);

constexpr std::array<Expr::Kind, wire::kExprCount> kExprTags = {
    Expr::Var,         Expr::LitInt,      Expr::LitReal,      Expr::LitStr,
    Expr::FunApp,      Expr::Promotion,   Expr::Indexed,      Expr::TernaryIf,
    Expr::EOr,         Expr::EAnd,        Expr::Unsupported,  Expr::IndexAll,
    Expr::IndexSingle, Expr::IndexUpfrom, Expr::IndexBetween, Expr::IndexMulti};
static_assert(kExprTags[wire::kExprVar] == Expr::Var);
static_assert(kExprTags[wire::kExprLitInt] == Expr::LitInt);
static_assert(kExprTags[wire::kExprLitReal] == Expr::LitReal);
static_assert(kExprTags[wire::kExprLitStr] == Expr::LitStr);
static_assert(kExprTags[wire::kExprFunApp] == Expr::FunApp);
static_assert(kExprTags[wire::kExprPromotion] == Expr::Promotion);
static_assert(kExprTags[wire::kExprIndexed] == Expr::Indexed);
static_assert(kExprTags[wire::kExprTernaryIf] == Expr::TernaryIf);
static_assert(kExprTags[wire::kExprEOr] == Expr::EOr);
static_assert(kExprTags[wire::kExprEAnd] == Expr::EAnd);
static_assert(kExprTags[wire::kExprUnsupported] == Expr::Unsupported);
static_assert(kExprTags[wire::kExprIndexAll] == Expr::IndexAll);
static_assert(kExprTags[wire::kExprIndexSingle] == Expr::IndexSingle);
static_assert(kExprTags[wire::kExprIndexUpfrom] == Expr::IndexUpfrom);
static_assert(kExprTags[wire::kExprIndexBetween] == Expr::IndexBetween);
static_assert(kExprTags[wire::kExprIndexMulti] == Expr::IndexMulti);

constexpr std::array<Expr::Lib, wire::kLibCount> kLibraryTags = {
    Expr::Lib::StanLib, Expr::Lib::Internal, Expr::Lib::UserDefined};
static_assert(kLibraryTags[wire::kLibStanLib] == Expr::Lib::StanLib);
static_assert(kLibraryTags[wire::kLibInternal] == Expr::Lib::Internal);
static_assert(kLibraryTags[wire::kLibUserDefined] == Expr::Lib::UserDefined);

constexpr std::array<FnSuffix, wire::kSuffixCount> kSuffixTags = {
    FnSuffix::Plain, FnSuffix::Rng,    FnSuffix::Lpdf,
    FnSuffix::Lpmf,  FnSuffix::Target, FnSuffix::Jacobian};
static_assert(kSuffixTags[wire::kSuffixPlain] == FnSuffix::Plain);
static_assert(kSuffixTags[wire::kSuffixRng] == FnSuffix::Rng);
static_assert(kSuffixTags[wire::kSuffixLpdf] == FnSuffix::Lpdf);
static_assert(kSuffixTags[wire::kSuffixLpmf] == FnSuffix::Lpmf);
static_assert(kSuffixTags[wire::kSuffixTarget] == FnSuffix::Target);
static_assert(kSuffixTags[wire::kSuffixJacobian] == FnSuffix::Jacobian);

constexpr std::array<Transform::Kind, wire::kTransformCount> kTransformTags = {
    Transform::Identity,
    Transform::Lower,
    Transform::Upper,
    Transform::LowerUpper,
    Transform::Offset,
    Transform::Multiplier,
    Transform::OffsetMultiplier,
    Transform::Simplex,
    Transform::Ordered,
    Transform::PositiveOrdered,
    Transform::CholeskyCorr,
    Transform::UnitVector,
    Transform::SumToZero,
    Transform::Correlation,
    Transform::Covariance,
    Transform::CholeskyCov,
    Transform::StochasticColumn,
    Transform::StochasticRow,
    Transform::Unsupported};
static_assert(kTransformTags[wire::kTransformIdentity] == Transform::Identity);
static_assert(kTransformTags[wire::kTransformLower] == Transform::Lower);
static_assert(kTransformTags[wire::kTransformUpper] == Transform::Upper);
static_assert(kTransformTags[wire::kTransformLowerUpper] ==
              Transform::LowerUpper);
static_assert(kTransformTags[wire::kTransformOffset] == Transform::Offset);
static_assert(kTransformTags[wire::kTransformMultiplier] ==
              Transform::Multiplier);
static_assert(kTransformTags[wire::kTransformOffsetMultiplier] ==
              Transform::OffsetMultiplier);
static_assert(kTransformTags[wire::kTransformSimplex] == Transform::Simplex);
static_assert(kTransformTags[wire::kTransformOrdered] == Transform::Ordered);
static_assert(kTransformTags[wire::kTransformPositiveOrdered] ==
              Transform::PositiveOrdered);
static_assert(kTransformTags[wire::kTransformCholeskyCorr] ==
              Transform::CholeskyCorr);
static_assert(kTransformTags[wire::kTransformUnitVector] ==
              Transform::UnitVector);
static_assert(kTransformTags[wire::kTransformSumToZero] ==
              Transform::SumToZero);
static_assert(kTransformTags[wire::kTransformCorrelation] ==
              Transform::Correlation);
static_assert(kTransformTags[wire::kTransformCovariance] ==
              Transform::Covariance);
static_assert(kTransformTags[wire::kTransformCholeskyCov] ==
              Transform::CholeskyCov);
static_assert(kTransformTags[wire::kTransformStochasticColumn] ==
              Transform::StochasticColumn);
static_assert(kTransformTags[wire::kTransformStochasticRow] ==
              Transform::StochasticRow);
static_assert(kTransformTags[wire::kTransformUnsupported] ==
              Transform::Unsupported);

// kStmtJacobianPE is `jacobian +=`, a TargetPE with its jacobian flag set.
constexpr std::array<Stmt::Kind, wire::kStmtCount> kStmtTags = {
    Stmt::Decl,     Stmt::Assignment,  Stmt::TargetPE, Stmt::Block,
    Stmt::SList,    Stmt::For,         Stmt::IfElse,   Stmt::While,
    Stmt::NRFunApp, Stmt::Return,      Stmt::Break,    Stmt::Continue,
    Stmt::Skip,     Stmt::Unsupported, Stmt::TargetPE, Stmt::MultiAssign};
static_assert(kStmtTags[wire::kStmtDecl] == Stmt::Decl);
static_assert(kStmtTags[wire::kStmtAssignment] == Stmt::Assignment);
static_assert(kStmtTags[wire::kStmtTargetPE] == Stmt::TargetPE);
static_assert(kStmtTags[wire::kStmtBlock] == Stmt::Block);
static_assert(kStmtTags[wire::kStmtSList] == Stmt::SList);
static_assert(kStmtTags[wire::kStmtFor] == Stmt::For);
static_assert(kStmtTags[wire::kStmtIfElse] == Stmt::IfElse);
static_assert(kStmtTags[wire::kStmtWhile] == Stmt::While);
static_assert(kStmtTags[wire::kStmtNRFunApp] == Stmt::NRFunApp);
static_assert(kStmtTags[wire::kStmtReturn] == Stmt::Return);
static_assert(kStmtTags[wire::kStmtBreak] == Stmt::Break);
static_assert(kStmtTags[wire::kStmtContinue] == Stmt::Continue);
static_assert(kStmtTags[wire::kStmtSkip] == Stmt::Skip);
static_assert(kStmtTags[wire::kStmtUnsupported] == Stmt::Unsupported);
static_assert(kStmtTags[wire::kStmtJacobianPE] == Stmt::TargetPE);
static_assert(kStmtTags[wire::kStmtMultiAssign] == Stmt::MultiAssign);

UnsizedView read_view(Reader& reader) {
  UnsizedView view;
  view.depth = reader.u8();
  const uint8_t leaf = reader.u8();
  view.leaf = read_tag(reader, leaf, kLeafTags, "unknown unsized-view tag");
  return view;
}

std::vector<bool> read_bools(Reader& reader) {
  return reader.list<bool>([&] { return reader.boolean(); });
}

Expr read_expr(Reader& reader);
Stmt read_stmt(Reader& reader);

FnSuffix read_suffix(Reader& reader) {
  const uint8_t tag = reader.u8();
  return read_tag(reader, tag, kSuffixTags, "unknown function-suffix tag");
}

FunctionType read_function_type(Reader& reader) {
  Reader::Depth depth(reader);
  FunctionType value;
  value.args = reader.list<UnsizedView>([&] { return read_view(reader); });
  value.suffix = read_suffix(reader);
  value.propto = reader.boolean();
  return value;
}

std::vector<Expr> read_exprs(Reader& reader) {
  return reader.list<Expr>([&] { return read_expr(reader); });
}

void read_meta(Reader& reader, Expr& value) {
  value.unsized = read_view(reader);
  value.data_only = reader.boolean();
  value.promoted = reader.boolean();
  value.raw = reader.string();
}

Expr read_expr(Reader& reader) {
  Reader::Depth depth(reader);
  Expr value;
  const uint8_t tag = reader.u8();
  value.kind = read_tag(reader, tag, kExprTags, "unknown expression tag");
  switch (value.kind) {
    case Expr::Var: {
      value.name = reader.string();
      const uint8_t present = reader.u8();
      if (present > 1) reader.fail("optional marker is not 0 or 1");
      if (present) {
        value.fn_type = read_function_type(reader);
        value.fn_propto = value.fn_type->propto;
      }
      break;
    }
    case Expr::LitInt:
      value.lit_i = reader.i32();
      value.lit = static_cast<double>(value.lit_i);
      break;
    case Expr::LitReal:
      value.lit = reader.f64();
      break;
    case Expr::LitStr:
      value.lit_s = reader.string();
      break;
    case Expr::FunApp: {
      const uint8_t library = reader.u8();
      value.fn_lib = read_tag(reader, library, kLibraryTags,
                              "unknown function-library tag");
      value.name = reader.string();
      value.fn_suffix = read_suffix(reader);
      value.fn_propto = reader.boolean();
      value.args = read_exprs(reader);
      break;
    }
    case Expr::Promotion:
      // The producer writes a promoted expression as itself with `promoted`
      // set (SCHEMA.md), so no compiler writes this tag.
      reader.fail(
          "expression tag 5 (Promotion) is not written by any "
          "compiler");
    case Expr::Indexed:
    case Expr::TernaryIf:
    case Expr::EOr:
    case Expr::EAnd:
    case Expr::IndexAll:
    case Expr::IndexSingle:
    case Expr::IndexUpfrom:
    case Expr::IndexBetween:
    case Expr::IndexMulti:
      value.args = read_exprs(reader);
      break;
    case Expr::Unsupported:
      break;
  }
  read_meta(reader, value);
  return value;
}

Transform read_transform(Reader& reader) {
  Reader::Depth depth(reader);
  Transform value;
  const uint8_t tag = reader.u8();
  value.kind = read_tag(reader, tag, kTransformTags, "unknown transform tag");
  value.args = read_exprs(reader);
  value.raw = reader.string();
  return value;
}

std::optional<Transform> read_optional_transform(Reader& reader) {
  const uint8_t present = reader.u8();
  if (present > 1) reader.fail("optional marker is not 0 or 1");
  if (!present) return std::nullopt;
  return read_transform(reader);
}

// A sized type of an input or output variable, which may be a tuple.
TupleType read_interface_type(Reader& reader) {
  Reader::Depth depth(reader);
  TupleType value;
  value.type.base = reader.string();
  value.type.dims = read_exprs(reader);
  value.type.elem_base = reader.string();
  value.type.raw = reader.string();
  if (is_tuple(value.type))
    value.components =
        reader.list<TupleType>([&] { return read_interface_type(reader); });
  return value;
}

SizedType read_sized(Reader& reader) {
  Reader::Depth depth(reader);
  SizedType value;
  value.base = reader.string();
  value.dims = read_exprs(reader);
  value.elem_base = reader.string();
  value.raw = reader.string();
  if (is_tuple(value))
    reader.fail("a tuple type outside the input and output variables");
  return value;
}

// A declaration's type: wire::kDeclTypeSized is sized, wire::kDeclTypeUnsized
// unsized.
SizedType read_decl_type(Reader& reader) {
  const uint8_t tag = reader.u8();
  if (tag == wire::kDeclTypeSized) return read_sized(reader);
  if (tag != wire::kDeclTypeUnsized)
    reader.fail("unknown declaration-type tag");
  const UnsizedView view = read_view(reader);
  std::string raw = reader.string();
  return unsized_declaration(view, std::move(raw));
}

std::vector<std::string> read_strings(Reader& reader) {
  return reader.list<std::string>([&] { return reader.string(); });
}

PrintItem read_print_item(Reader& reader) {
  Reader::Depth depth(reader);
  PrintItem item;
  const uint8_t kind = reader.u8();
  if (kind != wire::kPrintItemArg && kind != wire::kPrintItemTuple)
    reader.fail("unknown print-item tag");
  if (kind == wire::kPrintItemTuple) {
    item.kind = PrintItem::Kind::Tuple;
    item.depth = reader.u8();
    item.components =
        reader.list<PrintItem>([&] { return read_print_item(reader); });
  }
  return item;
}

std::vector<PrintItem> read_print_layout(Reader& reader) {
  return reader.list<PrintItem>([&] { return read_print_item(reader); });
}

std::vector<Stmt> read_stmts(Reader& reader) {
  return reader.list<Stmt>([&] { return read_stmt(reader); });
}

Stmt read_stmt(Reader& reader) {
  Reader::Depth depth(reader);
  Stmt value;
  const uint8_t tag = reader.u8();
  value.kind = read_tag(reader, tag, kStmtTags, "unknown statement tag");
  value.jacobian = tag == wire::kStmtJacobianPE;
  switch (value.kind) {
    case Stmt::Decl:
      value.decl_id = reader.string();
      value.decl_type = read_decl_type(reader);
      value.decl_data_only = reader.boolean();
      value.has_init = reader.boolean();
      if (value.has_init) value.init = read_expr(reader);
      value.read_transform = read_optional_transform(reader);
      value.read_dims = read_exprs(reader);
      value.raw = reader.string();
      break;
    case Stmt::Assignment:
      value.lhs = reader.string();
      value.lhs_idx = read_exprs(reader);
      value.rhs = read_expr(reader);
      value.raw = reader.string();
      break;
    case Stmt::TargetPE:
      value.target = read_expr(reader);
      value.raw = reader.string();
      break;
    case Stmt::Block:
    case Stmt::SList:
      value.body = read_stmts(reader);
      value.raw = reader.string();
      break;
    case Stmt::For:
      value.loopvar = reader.string();
      value.lower = read_expr(reader);
      value.upper = read_expr(reader);
      value.body = read_stmts(reader);
      value.raw = reader.string();
      break;
    case Stmt::IfElse:
    case Stmt::While:
      value.cond = read_expr(reader);
      value.body = read_stmts(reader);
      value.raw = reader.string();
      break;
    case Stmt::NRFunApp: {
      const uint8_t library = reader.u8();
      value.fn_lib = read_tag(reader, library, kLibraryTags,
                              "unknown function-library tag");
      value.fn_name = reader.string();
      value.fn_suffix = read_suffix(reader);
      value.fn_args = read_exprs(reader);
      // FnCheck's and FnWriteParam's value leads their operand list, ahead
      // of a check's bounds.
      const uint8_t payload = reader.u8();
      const std::string_view internal = internal_name(value);
      const bool prints = internal == "FnPrint" || internal == "FnReject" ||
                          internal == "FnFatalError";
      if (payload != (internal == "FnCheck" ? wire::kStmtPayloadCheck
                      : internal == "FnWriteParam"
                          ? wire::kStmtPayloadWriteParam
                      : prints && payload == wire::kStmtPayloadPrintLayout
                          ? wire::kStmtPayloadPrintLayout
                          : wire::kStmtPayloadNone))
        reader.fail("statement payload does not match its function");
      if (payload == wire::kStmtPayloadPrintLayout) {
        value.print_layout = read_print_layout(reader);
        if (value.print_layout.empty()) reader.fail("empty print layout");
      } else if (payload == wire::kStmtPayloadCheck) {
        value.check_transform = read_transform(reader);
        value.check_var_name = reader.string();
      } else if (payload == wire::kStmtPayloadWriteParam) {
        value.write_transform = read_optional_transform(reader);
      }
      if (payload == wire::kStmtPayloadCheck ||
          payload == wire::kStmtPayloadWriteParam)
        value.fn_args.insert(value.fn_args.begin(), read_expr(reader));
      value.raw = reader.string();
      break;
    }
    case Stmt::Return: {
      // One value is the statement's `rhs`; several are its `fn_args`.
      std::vector<Expr> values = read_exprs(reader);
      if (values.size() == 1) {
        value.has_init = true;
        value.rhs = std::move(values[0]);
      } else {
        value.fn_args = std::move(values);
      }
      value.raw = reader.string();
      break;
    }
    case Stmt::MultiAssign: {
      const std::vector<std::string> targets = read_strings(reader);
      value.rhs = read_expr(reader);
      value.raw = reader.string();
      if (targets.size() < 2)
        reader.fail("MultiAssign of fewer than two values");
      for (const std::string& name : targets) {
        Expr target;
        target.kind = Expr::Var;
        target.name = name;
        value.fn_args.push_back(std::move(target));
      }
      break;
    }
    case Stmt::Break:
    case Stmt::Continue:
      break;
    case Stmt::Skip:
    case Stmt::Unsupported:
      value.raw = reader.string();
      break;
  }
  return value;
}

FunDef read_fun(Reader& reader, WireVersion version) {
  Reader::Depth depth(reader);
  FunDef value;
  value.name = reader.string();
  value.arg_names = read_strings(reader);
  value.arg_views = reader.list<UnsizedView>([&] { return read_view(reader); });
  value.arg_data_only = read_bools(reader);
  const size_t arity = value.arg_names.size();
  if (value.arg_views.size() != arity || value.arg_data_only.size() != arity)
    reader.fail("function argument field lengths disagree");
  value.results = reader.list<UnsizedView>([&] { return read_view(reader); });
  value.body = read_stmts(reader);
  if (version >= WireVersion::V6)
    value.annotations = reader.list<FunAnnotation>([&] {
      FunAnnotation annotation;
      annotation.name = reader.string();
      annotation.args = read_strings(reader);
      return annotation;
    });
  // @vjp and @grad take one function name; the accessors refuse any other
  // form, here once for the whole program.
  try {
    (void)value.vjp_fn();
    (void)value.grad_fn();
  } catch (const std::runtime_error& e) {
    reader.fail(e.what());
  }
  return value;
}

constexpr std::array<OutputVar::Block, wire::kBlockCount> kBlockTags = {
    OutputVar::Block::Parameters, OutputVar::Block::TransformedParameters,
    OutputVar::Block::GeneratedQuantities};
static_assert(kBlockTags[wire::kBlockParameters] ==
              OutputVar::Block::Parameters);
static_assert(kBlockTags[wire::kBlockTransformedParameters] ==
              OutputVar::Block::TransformedParameters);
static_assert(kBlockTags[wire::kBlockGeneratedQuantities] ==
              OutputVar::Block::GeneratedQuantities);

// The tuple types of the input and output variables, which stay out of
// the program's SizedTypes.
struct Interface {
  std::map<std::string, TupleType> tuple_types;
  std::vector<std::pair<size_t, std::string>> tuple_inputs;
};

OutputVar read_output_var(Reader& reader, Interface& interface) {
  Reader::Depth depth(reader);
  OutputVar value;
  value.name = reader.string();
  const uint8_t block = reader.u8();
  value.block = read_tag(reader, block, kBlockTags, "unknown output-block tag");
  TupleType type = read_interface_type(reader);
  if (!is_tuple(type.type)) {
    value.type = std::move(type.type);
  } else {
    value.type = type.type;
    if (!interface.tuple_types.emplace(value.name, std::move(type)).second)
      reader.fail("two tuple variables named " + value.name);
  }
  value.annotations = reader.list<std::string>([&] { return reader.string(); });
  return value;
}

std::pair<std::string, SizedType> read_input(Reader& reader,
                                             Interface& interface,
                                             size_t position) {
  Reader::Depth depth(reader);
  std::string name = reader.string();
  TupleType type = read_interface_type(reader);
  if (!is_tuple(type.type)) return {std::move(name), std::move(type.type)};
  SizedType sized = type.type;
  {
    if (!interface.tuple_types.emplace(name, std::move(type)).second)
      reader.fail("two tuple variables named " + name);
    interface.tuple_inputs.emplace_back(position, name);
  }
  return {std::move(name), std::move(sized)};
}

WireTupleLeaf read_tuple_leaf(Reader& reader) {
  Reader::Depth depth(reader);
  WireTupleLeaf leaf;
  leaf.variable = reader.string();
  leaf.base = reader.string();
  leaf.path = reader.list<TupleSlot>([&] {
    TupleSlot slot;
    slot.before = reader.u32();
    slot.component = static_cast<int>(reader.u32());
    if (slot.component < 1) reader.fail("tuple component numbered below 1");
    return slot;
  });
  if (leaf.path.empty()) reader.fail("tuple leaf without a path");
  return leaf;
}

Program read_program(Reader& reader, WireVersion version) {
  Program result;
  Interface interface;
  size_t position = 0;
  result.input_vars = reader.list<std::pair<std::string, SizedType>>(
      [&] { return read_input(reader, interface, position++); });
  result.prepare_data = read_stmts(reader);
  result.log_prob = read_stmts(reader);
  result.generate_quantities = read_stmts(reader);
  result.transformed_parameters_begin = reader.u32();
  result.generated_quantities_begin = reader.u32();
  if (result.transformed_parameters_begin > result.generated_quantities_begin ||
      result.generated_quantities_begin > result.generate_quantities.size())
    reader.fail("write_array section boundaries out of order");
  result.fun_defs =
      reader.list<FunDef>([&] { return read_fun(reader, version); });
  result.output_vars = reader.list<OutputVar>(
      [&] { return read_output_var(reader, interface); });
  result.transform_inits = read_stmts(reader);
  std::vector<WireTupleLeaf> leaves =
      reader.list<WireTupleLeaf>([&] { return read_tuple_leaf(reader); });
  result.nesting = (reader.peak_depth() + 1) / 2;
  attach_tuple_interface(result, std::move(interface.tuple_types),
                         std::move(interface.tuple_inputs), std::move(leaves));
  return result;
}

}  // namespace

std::optional<WireVersion> wire_version(std::string_view text) {
  const std::string_view magic = text.substr(0, kMagicSize);
  if (magic == kMagicV6) return WireVersion::V6;
  if (magic == kMagicV5) return WireVersion::V5;
  return std::nullopt;
}

Program read_portable_program(std::string_view bytes) {
  const std::string payload = decode_payload(bytes);
  return read_portable_payload(payload, *wire_version(bytes));
}

Program read_portable_payload(std::string_view payload, WireVersion version) {
  Reader reader(payload);
  Program result = read_program(reader, version);
  reader.finish();
  validate_portable_program(result);
  finalize_program(result);
  return result;
}

}  // namespace detail
}  // namespace mir
}  // namespace stanli
