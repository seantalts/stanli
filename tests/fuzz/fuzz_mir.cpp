// Fuzzes the portable MIR v6 decoder (STANLI6: base64 envelope, binary wire
// codec, structural validation, and program finalization).
//
// With an even first byte, the rest of the input is fed verbatim to
// decode_program(). With an odd first byte, the rest is base64-encoded behind
// the STANLI6: prefix so libFuzzer mutations hit the binary payload directly.
#include <stanli/mir_decode.hpp>
#include <stanli/portable_mir_tags.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <string>

namespace {

std::string base64_encode(const uint8_t* data, size_t size) {
  static const char* digits =
      "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string out;
  out.reserve(stanli::mir::wire::kMagicSize + ((size + 2) / 3) * 4);
  out.append(stanli::mir::wire::kMagicV6);
  for (size_t i = 0; i < size; i += 3) {
    uint32_t word = 0;
    const size_t m = std::min<size_t>(3, size - i);
    for (size_t j = 0; j < 3; ++j)
      word = (word << 8) | (j < m ? static_cast<uint32_t>(data[i + j]) : 0u);
    for (size_t j = 0; j < 4; ++j)
      out.push_back(j <= m ? digits[(word >> (18 - 6 * j)) & 63u] : '=');
  }
  return out;
}

}  // namespace

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
  if (size == 0 || size > 65536) return 0;
  try {
    const std::string input =
        (data[0] & 1)
            ? base64_encode(data + 1, size - 1)
            : std::string(reinterpret_cast<const char*>(data + 1), size - 1);
    (void)stanli::decode_program(input);
  } catch (const std::exception&) {
    // Rejecting malformed MIR via exception is expected.
  }
  return 0;
}
