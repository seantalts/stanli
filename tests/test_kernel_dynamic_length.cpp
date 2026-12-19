// checked_range reads 1-based [lo, hi] runtime bounds from doubles. A NaN,
// an infinity or an out-of-range value must either yield an empty range
// (when !(hi >= lo)) or throw std::domain_error, and must never reach a
// double-to-int64_t cast (UBSan float-cast-overflow). The test needs only
// kernel_types.hpp, so it also builds by itself under UBSan:
//
//   c++ -std=c++20 -fsanitize=undefined,float-cast-overflow \
//     -fno-sanitize-recover=all -Iruntime/include -Itests \
//     tests/test_kernel_dynamic_length.cpp
#include "expect.hpp"

#include <stanli/kernel_types.hpp>

#include <cstdint>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

const double kInf = std::numeric_limits<double>::infinity();
const double kNaN = std::numeric_limits<double>::quiet_NaN();

void expect(bool ok, const std::string& what) {
  if (ok) return;
  ++failures;
  std::printf("FAIL %s\n", what.c_str());
}

template <class F>
std::string thrown(F&& f) {
  try {
    f();
  } catch (const std::domain_error&) {
    return "domain";
  } catch (...) {
    return "other";
  }
  return "none";
}

void test_checked_range() {
  const stanli::CheckedRange full = stanli::checked_range(1.0, 4.0, 4);
  expect(full.begin == 0 && full.len == 4, "checked_range [1,4] in size 4");
  const stanli::CheckedRange mid = stanli::checked_range(2.0, 3.0, 4);
  expect(mid.begin == 1 && mid.len == 2, "checked_range [2,3] in size 4");
  const stanli::CheckedRange single = stanli::checked_range(4.0, 4.0, 4);
  expect(single.begin == 3 && single.len == 1, "checked_range [4,4] in size 4");
  // Empty ranges (hi < lo or either bound is NaN) return {0, 0}.
  for (const auto& [lo, hi] :
       std::vector<std::pair<double, double>>{{3.0, 2.0},
                                              {5.0, 4.0},
                                              {kNaN, 2.0},
                                              {2.0, kNaN},
                                              {kNaN, kNaN},
                                              {kInf, -kInf},
                                              {1.0, -kInf}}) {
    const stanli::CheckedRange r = stanli::checked_range(lo, hi, 4);
    expect(r.begin == 0 && r.len == 0, "checked_range empty for [" +
                                           std::to_string(lo) + ", " +
                                           std::to_string(hi) + "]");
  }
  // Non-empty out-of-range, non-integral, or overflowing bounds throw.
  for (const auto& [lo, hi] :
       std::vector<std::pair<double, double>>{{0.0, 2.0},
                                              {-1.0, 2.0},
                                              {1.0, 5.0},
                                              {1.5, 2.0},
                                              {1.0, 2.5},
                                              {1.0, kInf},
                                              {-kInf, 2.0},
                                              {1e30, 1e30},
                                              {0x1p63, 0x1p64}}) {
    expect(thrown([&] { (void)stanli::checked_range(lo, hi, 4); }) == "domain",
           "checked_range rejects [" + std::to_string(lo) + ", " +
               std::to_string(hi) + "]");
  }
}

}  // namespace

int main() {
  test_checked_range();
  if (failures) {
    std::printf("test_kernel_dynamic_length: %d failure(s)\n", failures);
    return 1;
  }
  std::printf("test_kernel_dynamic_length: ok\n");
  return 0;
}
