// Decoder for the portable MIR that stanli's compiler writes.
#ifndef STANLI_MIR_DECODE_HPP
#define STANLI_MIR_DECODE_HPP

#include <stanli/mir.hpp>

#include <string_view>

namespace stanli {

// Decode a stanli STANLI6 portable-MIR envelope. Any other text, including
// older envelopes and stock stanc's --debug-optimized-mir s-expressions, is
// rejected with an error that names the compilers that write portable MIR.
mir::Program decode_program(std::string_view text);

// The same from the binary payload that an envelope's base64 encodes, for
// MIR that the runtime embeds (runtime/stdlib/gen/stdlib_mir.inc).
mir::Program decode_program_payload(std::string_view payload);

// Destroy a decoded program iteratively without risking recursive-destructor
// stack overflow on callers with small thread stacks.
void destroy_program_safely(mir::Program&& program) noexcept;

struct SafeProgram {
  mir::Program program;
  explicit SafeProgram(mir::Program&& p) noexcept : program(std::move(p)) {}
  SafeProgram(const SafeProgram&) = delete;
  SafeProgram& operator=(const SafeProgram&) = delete;
  SafeProgram(SafeProgram&&) = default;
  SafeProgram& operator=(SafeProgram&&) = default;
  ~SafeProgram() noexcept { destroy_program_safely(std::move(program)); }
  const mir::Program* operator->() const noexcept { return &program; }
  const mir::Program& operator*() const noexcept { return program; }
};

}  // namespace stanli

#endif
