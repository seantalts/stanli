// Builds outside this project's CMake, such as an import into another
// repository, compile build_id.cpp without STANLI_BUILD_SOURCE. This
// includes that file so it compiles here without the definition that
// CMakeLists.txt gives it, and checks the id it falls back to. The test
// passes the expected id, made from CMake's own system and processor names.
#include "../runtime/src/build_id.cpp"

#include <cstdio>
#include <cstring>

int main(int argc, char** argv) {
  if (argc != 2) {
    std::fprintf(stderr, "usage: %s EXPECTED_BUILD_ID\n", argv[0]);
    return 2;
  }
  const char* id = stanli::runtime_build_id();
  if (std::strcmp(id, argv[1]) != 0) {
    std::fprintf(stderr, "build id \"%s\", expected \"%s\"\n", id, argv[1]);
    return 1;
  }
  std::printf("OK %s\n", id);
  return 0;
}
