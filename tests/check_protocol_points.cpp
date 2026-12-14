// Prints eval_point from tools/check_protocol.hpp for each "variant index"
// pair read from stdin, as "variant index bits" with the double's bits in
// 16 hex digits. tests/test_check_protocol.py compares the output with the
// Python and JavaScript copies of the points.
#include "../tools/check_protocol.hpp"

#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstring>

int main() {
  int variant = 0;
  int64_t i = 0;
  while (std::scanf("%d %" SCNd64, &variant, &i) == 2) {
    const double x = stanli::check_protocol::eval_point(i, variant);
    uint64_t bits = 0;
    std::memcpy(&bits, &x, sizeof bits);
    std::printf("%d %" PRId64 " %016" PRIx64 "\n", variant, i, bits);
  }
  return 0;
}
