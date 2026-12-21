#ifndef STANLI_MIR_READER_INTERNAL_HPP
#define STANLI_MIR_READER_INTERNAL_HPP

#include <stanli/mir.hpp>

#include <cstdint>
#include <optional>
#include <string_view>

namespace stanli {
namespace mir {
namespace detail {

// Apply the name resolution and binding checks to a decoded program. This
// records the overload each user-function call site selects.
void finalize_program(Program& program);

// Gives each call of a @vectorize function that passes containers where the
// function takes scalars (stanc3's @vectorize) a generated overload of the
// function, for its argument types, so that overload resolution points the
// call at it. Its body is the loop that a model would write by hand, over
// the elements in storage order (column by column for a matrix):
//  - a density (_lpdf, _lpmf, _lcdf, _lccdf) returns the sum of the
//    elements' values, `acc__ = acc__ + f(y[n__], mu, ...)`; an _lpdf or
//    _lpmf element call is written `_lupdf`/`_lupmf`, so it has the caller's
//    propto;
//  - any other function returns the containers' shape with real elements,
//    `r__[i__] = f(x[i__], a, ...)`, calling the overload for the elements'
//    types when they are containers again (an array of vectors).
// First, a fatal error (Stan Math's invalid_argument) when two containers
// have different sizes. The interpreter and the lowering run the overload
// like any other user function.
// A density's call that is a whole `target +=` statement (or `~`) becomes
// that loop in place instead, `target += f(y[n__], ...)`, after the
// arguments are evaluated once into locals (a variable indexed by an int
// array variable, `mu[g]`, is read as `mu[g[n__]]` instead).
// vectorize_loops can turn such a loop into block kernels; a sum that a
// function's loop carries stays a scalar loop.
void expand_vectorized_calls(Program& program);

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

// The portable MIR versions this runtime reads. A v5 document is a v6
// document without each function's annotation list.
enum class WireVersion : uint8_t { V5 = 5, V6 = 6 };
inline constexpr WireVersion kWireVersion = WireVersion::V6;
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
