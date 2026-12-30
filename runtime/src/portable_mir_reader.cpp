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

// The STANLI6 envelope prefix and shared schema limits.
using wire::kMagicSize;
using wire::kMagicV6;
using wire::kMaxInputBytes;
using wire::kMaxListItems;
using wire::kMaxStringBytes;
using wire::kMaxTotalListItems;
using wire::kMaxTotalStringBytes;
using wire::kMaxValues;

[[noreturn]] [[gnu::noinline]] void fail_wire(size_t offset,
                                              const char* message) {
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
  if (wire.substr(0, kMagicSize) != kMagicV6)
    fail_wire(0, "missing STANLI6 header");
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

  [[gnu::noinline]] std::string string() {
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

  [[gnu::noinline]] uint32_t list_size() {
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
    [[gnu::noinline]] explicit Depth(Reader& reader) : reader_(reader) {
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
    const uint32_t size = begin_list_count();
    // Cap upfront reservation so a malformed list count cannot request
    // gigabytes for large node types (e.g. Stmt) before decoding the first
    // item.
    constexpr size_t kMaxInitialReserveBytes = 4u * 1024u * 1024u;
    const size_t initial_cap = std::min<size_t>(
        size, std::max<size_t>(1u, kMaxInitialReserveBytes / sizeof(T)));
    std::vector<T> result;
    result.reserve(initial_cap);
    for (uint32_t i = 0; i < size; ++i) result.push_back(read());
    return result;
  }

  [[noreturn]] [[gnu::noinline]] void fail(const char* message) const {
    throw std::runtime_error("portable mir at byte " +
                             std::to_string(position_) + ": " + message);
  }

  [[noreturn]] [[gnu::noinline]] void fail(const std::string& message) const {
    fail(message.c_str());
  }

 private:
  size_t remaining() const { return bytes_.size() - position_; }

  [[gnu::noinline]] uint32_t begin_list_count() {
    const uint32_t size = list_size();
    if (size > kMaxTotalListItems - total_list_items_)
      fail("decoded list items exceed " + std::to_string(kMaxTotalListItems));
    total_list_items_ += size;
    return size;
  }

  [[gnu::noinline]] void require(size_t count) const {
    if (count > remaining()) fail("truncated input");
  }

  [[gnu::noinline]] void count_value() {
    if (++values_ > kMaxValues) fail("document exceeds 10000000 values");
  }

  [[gnu::noinline]] void validate_utf8(std::string_view value) const {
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
  size_t total_list_items_ = 0;
  unsigned depth_ = 0;
  unsigned peak_ = 0;
};

template <typename T, size_t N>
T read_tag(Reader& reader, uint8_t tag, const std::array<T, N>& values,
           const char* diagnostic) {
  if (tag >= values.size()) reader.fail(diagnostic);
  return values[tag];
}

// The tuple types of the input and output variables, which stay out of
// the program's SizedTypes.
struct Interface {
  std::map<std::string, TupleType> tuple_types;
  std::vector<std::pair<size_t, std::string>> tuple_inputs;
};

// Semantic hooks invoked by the schema-generated reader routines below.
void validate_stmt_payload_tag(Reader& reader, const Stmt& value,
                               uint8_t payload) {
  const std::string_view internal = internal_name(value);
  const bool prints = internal == "FnPrint" || internal == "FnReject" ||
                      internal == "FnFatalError";
  if (payload != (internal == "FnCheck"        ? wire::kStmtPayloadCheck
                  : internal == "FnWriteParam" ? wire::kStmtPayloadWriteParam
                  : prints && payload == wire::kStmtPayloadPrintLayout
                      ? wire::kStmtPayloadPrintLayout
                      : wire::kStmtPayloadNone))
    reader.fail("statement payload does not match its function");
}

void finalize_fun_def(Reader& reader, FunDef& value) {
  // @vjp and @grad take one function name; the accessors refuse any other
  // form, here once for the whole program.
  try {
    (void)value.vjp_fn();
    (void)value.grad_fn();
  } catch (const std::runtime_error& e) {
    reader.fail(e.what());
  }
}

void attach_output_tuple_type(Reader& reader, Interface& interface,
                              OutputVar& value, TupleType type) {
  if (!is_tuple(type.type)) {
    value.type = std::move(type.type);
  } else {
    value.type = type.type;
    if (!interface.tuple_types.emplace(value.name, std::move(type)).second)
      reader.fail("two tuple variables named " + value.name);
  }
}

std::pair<std::string, SizedType> attach_input_tuple_type(Reader& reader,
                                                          Interface& interface,
                                                          size_t position,
                                                          std::string name,
                                                          TupleType type) {
  if (!is_tuple(type.type)) return {std::move(name), std::move(type.type)};
  SizedType sized = type.type;
  if (!interface.tuple_types.emplace(name, std::move(type)).second)
    reader.fail("two tuple variables named " + name);
  interface.tuple_inputs.emplace_back(position, name);
  return {std::move(name), std::move(sized)};
}

#include "portable_mir_reader_gen.inc"

}  // namespace

Program read_portable_program_raw(std::string_view bytes) {
  const std::string payload = decode_payload(bytes);
  Reader reader(payload);
  Program result = read_program(reader);
  reader.finish();
  return result;
}

Program read_portable_program(std::string_view bytes) {
  const std::string payload = decode_payload(bytes);
  return read_portable_payload(payload);
}

Program read_portable_payload(std::string_view payload) {
  Reader reader(payload);
  Program result = read_program(reader);
  reader.finish();
  validate_portable_program(result);
  finalize_program(result);
  return result;
}

}  // namespace detail
}  // namespace mir
}  // namespace stanli
