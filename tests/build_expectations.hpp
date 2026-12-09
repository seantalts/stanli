// What the library a test links can do, checked against what CMake
// configured. CMake compiles such a test with STANLI_TEST_EXPECT_EMBEDDED_STANC
// set to 1 when the build links the embedded compiler and to 0 when it does
// not. A library that disagrees means a broken build, so the test fails
// instead of passing over the cases that compile Stan source. A test that
// also defines STANLI_TEST_EXPECT_THREAD_SAFE can check stanli_thread_safe()
// the same way, for the cases that run chains in threads.
#ifndef STANLI_TESTS_BUILD_EXPECTATIONS_HPP
#define STANLI_TESTS_BUILD_EXPECTATIONS_HPP

#include <stanli/capi.h>

#include <cstdio>

#ifndef STANLI_TEST_EXPECT_EMBEDDED_STANC
#error "CMake defines STANLI_TEST_EXPECT_EMBEDDED_STANC for this test"
#ifdef STANLI_TEST_EXPECT_THREAD_SAFE
// False, after printing why, when stanli_thread_safe() disagrees with
// STANLI_THREADS in the build configuration; the caller then fails the test.
inline bool thread_safety_matches_build() {
  const bool have = stanli_thread_safe() != 0;
  const bool want = STANLI_TEST_EXPECT_THREAD_SAFE != 0;
  if (have == want) return true;
  std::fprintf(stderr,
               "FAIL stanli_thread_safe() is %d, but CMake configured this "
               "build %s STANLI_THREADS\n",
               have ? 1 : 0, want ? "with" : "without");
  return false;
}
#endif

#endif

// False, after printing why, when the library and the build configuration
// disagree about the embedded compiler; the caller then fails the test.
inline bool embedded_stanc_matches_build() {
  const bool have = stanli_has_embedded_stanc() != 0;
  const bool want = STANLI_TEST_EXPECT_EMBEDDED_STANC != 0;
  if (have == want) return true;
  std::fprintf(stderr,
               "FAIL stanli_has_embedded_stanc() is %d, but CMake configured "
               "this build %s the embedded stanc3 object\n",
               have ? 1 : 0, want ? "with" : "without");
  return false;
}

// For a test that CMake registers only in a build with the embedded compiler:
// false, after printing why, when the library does not have it.
inline bool require_embedded_stanc(const char* test) {
  if (!embedded_stanc_matches_build()) return false;
  if (stanli_has_embedded_stanc()) return true;
  std::fprintf(stderr,
               "FAIL %s compiles Stan source and needs the embedded stanc3 "
               "object; CMake registers it only in builds that link one\n",
               test);
  return false;
}

#ifdef STANLI_TEST_EXPECT_THREAD_SAFE
// False, after printing why, when stanli_thread_safe() disagrees with
// STANLI_THREADS in the build configuration; the caller then fails the test.
inline bool thread_safety_matches_build() {
  const bool have = stanli_thread_safe() != 0;
  const bool want = STANLI_TEST_EXPECT_THREAD_SAFE != 0;
  if (have == want) return true;
  std::fprintf(stderr,
               "FAIL stanli_thread_safe() is %d, but CMake configured this "
               "build %s STANLI_THREADS\n",
               have ? 1 : 0, want ? "with" : "without");
  return false;
}
#endif

#endif
