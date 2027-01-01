#ifndef STANLI_MIR_READER_INTERNAL_HPP
#define STANLI_MIR_READER_INTERNAL_HPP

#include <stanli/mir.hpp>

#include <string>
#include <string_view>

namespace stanli {
namespace mir {
namespace detail {

// Apply the name resolution and binding checks to a decoded program. This
// records the overload each user-function call site selects.
void finalize_program(Program& program);

// The SizedType of a declaration stanc3 left unsized. A scalar has a fixed
// width and keeps the sized spelling; a container carries its view, and its
// first whole-variable assignment supplies the shape.
SizedType unsized_declaration(const UnsizedView& view, std::string raw);

// Canonical overload signature for a user function's argument views, e.g.
// `(real,vector[])`. Shared by mir_reader and mir_desugar_complex.
std::string view_signature(const std::vector<UnsizedView>& views);

// The view a sized or unsized declaration gives its variable.
UnsizedView declaration_view(const SizedType& type);

// Compact portable MIR is a closed-world format, so reject inconsistent
// kind-specific shapes and redundant type metadata before finalization.
void validate_portable_program(const Program& program);

Program read_portable_program(std::string_view bytes);
// Decodes the raw STANLI6 AST before validation or finalization (for tests).
Program read_portable_program_raw(std::string_view bytes);
// The same from the payload that a STANLI6 envelope's base64 encodes.
Program read_portable_payload(std::string_view payload);

}  // namespace detail
}  // namespace mir
}  // namespace stanli

#endif
