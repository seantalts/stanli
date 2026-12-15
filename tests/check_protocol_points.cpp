// Prints eval_point from tools/check_protocol.hpp for each "variant index"
// pair read from stdin, as "variant index bits" with the double's bits in
// 16 hex digits. tests/test_check_protocol.py compares the output with the
// Python and JavaScript copies of the points.
//
// With --build-once it instead prints what build_once does with a maker
// that throws and with one that succeeds, one line per call, for
// tests/test_check_protocol.py to compare.
#include "../tools/check_protocol.hpp"

#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>

namespace {

int build_once_report() {
  using stanli::check_protocol::build_once;
  using stanli::check_protocol::one_line;
  // A maker that throws a domain_error: every call must rethrow that same
  // exception, as a domain_error, without calling the maker again.
  std::unique_ptr<int> failed;
  std::exception_ptr error;
  int calls = 0;
  for (int k = 0; k < 3; ++k) {
    try {
      build_once(&failed, &error, [&]() -> std::unique_ptr<int> {
        ++calls;
        throw std::domain_error("bad build\nsecond line");
      });
      std::printf("built\n");
    } catch (const std::domain_error& e) {
      std::printf("domain_error %s calls=%d\n", one_line(e.what()).c_str(),
                  calls);
    } catch (const std::exception& e) {
      std::printf("other %s calls=%d\n", one_line(e.what()).c_str(), calls);
    }
  }
  // A maker that succeeds is called once, and every call returns the same
  // object.
  std::unique_ptr<int> built;
  std::exception_ptr none;
  calls = 0;
  const int* first = nullptr;
  for (int k = 0; k < 3; ++k) {
    int& v = build_once(&built, &none, [&] {
      ++calls;
      return std::make_unique<int>(7);
    });
    if (first == nullptr) first = &v;
    std::printf("value %d same=%d calls=%d\n", v, &v == first ? 1 : 0, calls);
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc > 1 && std::strcmp(argv[1], "--build-once") == 0)
    return build_once_report();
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
