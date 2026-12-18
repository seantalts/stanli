// Every program that runtime/stdlib/gen/stdlib_mir.inc packs unpacks and
// decodes, and defines each function that stdlib_names.inc points at it.
// The runtime checks the size and hash of the unpacked payloads, so a
// difference between gen_stdlib_mir.py pack() and stdlib_mir.cpp's unpacking
// fails here, at the first name.
#include <stanli/stdlib_mir.hpp>

#include <cstdio>
#include <exception>
#include <fstream>
#include <string>

int main() {
  std::ifstream in("runtime/stdlib/gen/stdlib_names.inc");
  if (!in) {
    std::printf("FAIL cannot read runtime/stdlib/gen/stdlib_names.inc\n");
    return 1;
  }
  int names = 0, failures = 0;
  for (std::string line; std::getline(in, line);) {
    // {"name", offset, size},
    if (line.rfind("{\"", 0) != 0) continue;
    const std::string name = line.substr(2, line.find('"', 2) - 2);
    ++names;
    try {
      bool defined = false;
      for (const auto& [key, f] : stanli::stdlib_functions(name))
        defined = defined || f->name == name;
      if (!defined) {
        std::printf("FAIL %s: its program does not define it\n", name.c_str());
        ++failures;
      }
    } catch (const std::exception& e) {
      std::printf("FAIL %s: %s\n", name.c_str(), e.what());
      ++failures;
    }
  }
  if (names == 0) {
    std::printf("FAIL stdlib_names.inc names no function\n");
    return 1;
  }
  std::printf("%d stdlib functions, %d failures\n", names, failures);
  return failures == 0 ? 0 : 1;
}
