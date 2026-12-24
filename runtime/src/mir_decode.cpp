#include <stanli/compile.hpp>
#include <stanli/large_stack.hpp>
#include <stanli/mir_decode.hpp>
#include <stanli/portable_mir_tags.hpp>

#include "mir_reader_internal.hpp"

#include <cstddef>
#include <stdexcept>
#include <string>

namespace stanli {
namespace {

bool is_space(char c) {
  return c == ' ' || c == '\n' || c == '\r' || c == '\t';
}

mir::Program decode_text(std::string_view text) {
  if (text.substr(0, mir::wire::kMagicSize) == mir::wire::kMagicV6)
    return mir::detail::read_portable_program(text);
  if (text.substr(0, 6) == "STANLI")
    throw std::runtime_error(
        "mir: portable MIR " + std::string(text.substr(0, 8)) +
        " is from a different stanli compiler; this runtime reads STANLI6; "
        "recompile the model");

  size_t first = 0;
  while (first < text.size() && is_space(text[first])) ++first;
  if (first == text.size()) throw mir::MirError("mir: empty input");
  throw mir::MirError(
      "mir: not portable MIR. stanli reads only the STANLI6 portable MIR "
      "that its own compiler writes: stanli-compile, stan_to_mir() in "
      "Python, or the embedded compiler. Stock stanc's s-expression MIR "
      "(--debug-optimized-mir) is no longer read");
}

// Deeply nested MIR decodes again on a large stack.
template <typename F>
mir::Program on_any_stack(const F& decode) {
  try {
    return decode();
  } catch (const NestingTooDeep&) {
  }
  try {
    return run_on_large_stack([&] { return decode(); });
  } catch (const NestingTooDeep& e) {
    throw CompileError(e.what());
  }
}

}  // namespace

mir::Program decode_program(std::string_view text) {
  return on_any_stack([&] { return decode_text(text); });
}

mir::Program decode_program_payload(std::string_view payload) {
  return on_any_stack(
      [&] { return mir::detail::read_portable_payload(payload); });
}

}  // namespace stanli
