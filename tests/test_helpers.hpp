// Minimal stateless helpers shared by C++ tests (no global state so files with
// their own `failures` counter or assertions can include this directly).
#ifndef STANLI_TESTS_TEST_HELPERS_HPP
#define STANLI_TESTS_TEST_HELPERS_HPP

#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>

namespace stanli_test {

// Throws when `path` cannot be opened (strict fixture loader).
inline std::string slurp(const std::string& path) {
  std::ifstream f(path);
  if (!f) throw std::runtime_error("cannot open " + path);
  std::ostringstream out;
  out << f.rdbuf();
  return out.str();
}

// Returns empty string when `path` does not exist (legacy optional loader).
inline std::string slurp_optional(const std::string& path) {
  std::ifstream f(path);
  if (!f) return {};
  std::ostringstream out;
  out << f.rdbuf();
  return out.str();
}

}  // namespace stanli_test

#endif  // STANLI_TESTS_TEST_HELPERS_HPP
