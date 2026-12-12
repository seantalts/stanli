// Decoder for the portable MIR that stanli's compiler writes.
#ifndef STANLI_MIR_DECODE_HPP
#define STANLI_MIR_DECODE_HPP

#include <stanli/mir.hpp>

#include <string_view>

namespace stanli {

// Decode a versioned stanli portable-MIR envelope (STANLI6:..., or STANLI5:...
// without function annotations). Any other text, including stock stanc's
// --debug-optimized-mir s-expressions, is rejected with an error that names the
// compilers that write portable MIR.
mir::Program decode_program(std::string_view text);

// The same from the binary payload that an envelope's base64 encodes, for
// MIR that the runtime embeds (runtime/stdlib/gen/matrix_stdlib.inc).
mir::Program decode_program_payload(std::string_view payload);

}  // namespace stanli

#endif
