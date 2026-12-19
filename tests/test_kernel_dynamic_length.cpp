// apply_dynamic_length and live_product_cols read a logical extent from a
// double. A NaN, an infinity or an out-of-range value must give a clean
// exception, and must never reach a double-to-int64_t cast, which is
// undefined behavior for it (UBSan's float-cast-overflow). The test needs
// only kernel_types.hpp, so it also builds by itself under UBSan:
//
//   c++ -std=c++20 -fsanitize=undefined,float-cast-overflow \
//     -fno-sanitize-recover=all -Iruntime/include -Itests \
//     tests/test_kernel_dynamic_length.cpp
#include "expect.hpp"

#include <stanli/kernel_types.hpp>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

const double kInf = std::numeric_limits<double>::infinity();
const double kNaN = std::numeric_limits<double>::quiet_NaN();
const std::vector<double> kBad = {kNaN, kInf,   -kInf,  -1.0, 1e30,
                                  2.5,  0x1p63, 0x1p64, 8.0 /* > capacity */};

void expect(bool ok, const std::string& what) {
  if (ok) return;
  ++failures;
  std::printf("FAIL %s\n", what.c_str());
}

// What a call threw: "domain", "invalid", "other" or "none".
template <class F>
std::string thrown(F&& f, std::string* message = nullptr) {
  try {
    f();
  } catch (const std::domain_error& e) {
    if (message) *message = e.what();
    return "domain";
  } catch (const std::invalid_argument& e) {
    if (message) *message = e.what();
    return "invalid";
  } catch (...) {
    return "other";
  }
  return "none";
}

// One dynamic-length input of capacity 4, whose live length is in[1].
int64_t run_dynamic_length(double raw) {
  double x[4] = {1, 2, 3, 4};
  double extent = raw;
  stanli::KernelCtx c;
  c.in[0] = {x, 4};
  c.in[1] = {&extent, 1};
  c.n_in = 2;
  c.dyn_capacity = 4;
  c.dyn_extent_in = 1;
  c.dyn_lengths = 1u;
  stanli::apply_dynamic_length(c, true);
  return c.in[0].len;
}

// A matrix-vector product with runtime columns: in[3] holds the column
// count and in[4] the vector's live length, under a capacity of 4 columns.
int64_t run_product_cols(double cols, double rows) {
  double a = cols, b = rows;
  const int idata[3] = {0, 4, 1};
  stanli::KernelCtx c;
  c.in[3] = {&a, 1};
  c.in[4] = {&b, 1};
  c.idata = idata;
  c.n_idata = 3;
  c.dyn_lengths = 1u;
  return stanli::live_product_cols(c, 2);
}

void test_dynamic_length() {
  for (double ok : {0.0, 1.0, 3.0, 4.0})
    expect(run_dynamic_length(ok) == (int64_t)ok,
           "apply_dynamic_length keeps " + std::to_string(ok));
  for (double bad : kBad)
    expect(thrown([&] { run_dynamic_length(bad); }) == "domain",
           "apply_dynamic_length rejects " + std::to_string(bad));
}

void test_product_cols() {
  expect(run_product_cols(3.0, 3.0) == 3, "live_product_cols keeps 3");
  expect(run_product_cols(0.0, 0.0) == 0, "live_product_cols keeps 0");
  for (double bad : kBad)
    expect(thrown([&] { run_product_cols(bad, 2.0); }) == "domain",
           "live_product_cols rejects cols " + std::to_string(bad));
  // Valid columns with any row count: the mismatch message names both,
  // and formats a row count that no int64_t holds as a double.
  for (double rows : {kNaN, kInf, -kInf, -1.0, 1e30, 2.5, 0x1p63, 2.0}) {
    std::string message;
    expect(thrown([&] { run_product_cols(3.0, rows); }, &message) == "invalid",
           "live_product_cols rejects rows " + std::to_string(rows));
    expect(message.find("Columns of m1 (3)") != std::string::npos,
           "the mismatch message names the columns: " + message);
  }
  std::string message;
  thrown([&] { run_product_cols(3.0, 2.0); }, &message);
  expect(message.find("Rows of m2 (2)") != std::string::npos,
         "a whole row count prints as an integer: " + message);
  thrown([&] { run_product_cols(3.0, -1.0); }, &message);
  expect(message.find("Rows of m2 (-1)") != std::string::npos,
         "a negative row count prints as an integer: " + message);
  // Without the runtime-columns flag the capacity is the column count.
  stanli::KernelCtx c;
  const int idata[3] = {0, 4, 0};
  c.idata = idata;
  c.n_idata = 3;
  c.dyn_lengths = 1u;
  expect(stanli::live_product_cols(c, 2) == 4,
         "live_product_cols without the flag gives the capacity");
}

}  // namespace

int main() {
  test_dynamic_length();
  test_product_cols();
  return finish("test_kernel_dynamic_length");
}
