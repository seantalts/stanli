// Shared dispatcher entry point for consolidated C++ test binaries.
// Each test suite compiles as an OBJECT target with -Dmain=<suite>_main
// so every CTest invocation runs one suite in its own fresh process while
// preserving exact suite argv[0], flags (--shard, --switches, etc.), labels,
// and process isolation.
#ifndef STANLI_TESTS_TEST_DISPATCH_HPP
#define STANLI_TESTS_TEST_DISPATCH_HPP

#include <cstddef>
#include <cstdio>
#include <cstring>

struct StanliTestSuite {
  const char* name;
  int (*fn)(int argc, char** argv);
};

template <int (*Fn)(int, char**)>
int stanli_dispatch_adapt(int argc, char** argv) {
  return Fn(argc, argv);
}

template <int (*Fn)()>
int stanli_dispatch_adapt(int, char**) {
  return Fn();
}

inline int stanli_dispatch_main(int argc, char** argv,
                                const StanliTestSuite* suites,
                                std::size_t count) {
  if (argc >= 3 && std::strcmp(argv[1], "--suite") == 0) {
    for (std::size_t i = 0; i < count; ++i) {
      if (std::strcmp(argv[2], suites[i].name) == 0) {
        // Shift out "--suite <name>" so the suite sees argv[0] + its own flags.
        argv[2] = argv[0];
        return suites[i].fn(argc - 2, argv + 2);
      }
    }
    std::fprintf(stderr, "unknown test suite: %s\n", argv[2]);
    std::fprintf(stderr, "available suites:");
    for (std::size_t i = 0; i < count; ++i)
      std::fprintf(stderr, " %s", suites[i].name);
    std::fprintf(stderr, "\n");
    return 2;
  }
  std::fprintf(stderr, "usage: %s --suite <name> [suite-args...]\n",
               argc > 0 ? argv[0] : "stanli_tests");
  return 2;
}

#endif  // STANLI_TESTS_TEST_DISPATCH_HPP
