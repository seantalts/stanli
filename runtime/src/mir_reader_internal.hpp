#ifndef STANLI_MIR_READER_INTERNAL_HPP
#define STANLI_MIR_READER_INTERNAL_HPP

#include <stanli/mir.hpp>

#include <cstdint>
#include <optional>
#include <string_view>

namespace stanli {
namespace mir {
namespace detail {

// The portable MIR versions this runtime reads. A v5 document is a v6
// document without each function's annotation list.
enum class WireVersion : uint8_t { V5 = 5, V6 = 6 };
inline constexpr WireVersion kWireVersion = WireVersion::V6;

// Apply the name resolution and binding checks to a decoded program. This
// records the overload each user-function call site selects. Legacy v5
// documents also run strip_eval and unmangle for pre-refactor stanc3 output.
void finalize_program(Program& program, WireVersion version = kWireVersion);

// The SizedType of a declaration stanc3 left unsized. A scalar has a fixed
// width and keeps the sized spelling; a container carries its view, and its
// first whole-variable assignment supplies the shape.
SizedType unsized_declaration(const UnsizedView& view, std::string raw);

// A name without stanc3's `_stan_` prefix for a C++ keyword, as the
// finalizer spells it.
std::string unmangled(std::string name);

// The view a sized or unsized declaration gives its variable.
UnsizedView declaration_view(const SizedType& type);

// Compact portable MIR is a closed-world format, so reject inconsistent
// kind-specific shapes and redundant type metadata before finalization.
void validate_portable_program(const Program& program);

// The version whose envelope `text` starts with, if this runtime reads it.
std::optional<WireVersion> wire_version(std::string_view text);

Program read_portable_program(std::string_view bytes);
// The same from the payload that a current (v6) envelope's base64 encodes.
Program read_portable_payload(std::string_view payload,
                              WireVersion version = kWireVersion);

}  // namespace detail
}  // namespace mir
}  // namespace stanli

#endif
