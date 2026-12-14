// Whether a test of the accelerated dense kernels has anything to check.
// Without them (a build without STANLI_ACCELERATE, macOS before 15, or the
// developer switch STANLI_NO_ACCELERATE) the canonical dense kernels stay on
// their plain paths, parallel_blas changes nothing, and such a test only
// repeats the default path without BLAS/LAPACK.
#ifndef STANLI_TESTS_ACCELERATED_KERNELS_HPP
#define STANLI_TESTS_ACCELERATED_KERNELS_HPP

#include "env_helpers.hpp"

#include <stanli/capi.h>

#include <cstdio>
#include <cstdlib>

// What the build and the system lead us to expect, found without asking
// the library, so that a library that wrongly says "off" fails the test
// instead of skipping it.
inline bool accelerated_kernels_expected() {
#if defined(STANLI_ACCELERATE) && defined(__APPLE__)
  if (debug_switches_available() &&
      std::getenv("STANLI_NO_ACCELERATE") != nullptr)
    return false;
  if (__builtin_available(macOS 15.0, *)) return true;
#endif
  return false;
}

// 1 if the accelerated kernels are active, 0 if they are off, and -1 (after
// printing FAIL) if the library and accelerated_kernels_expected disagree.
inline int accelerated_kernels_state() {
  const bool active = stanli_accelerated_kernels() != 0;
  if (active != accelerated_kernels_expected()) {
    std::printf(
        "FAIL stanli_accelerated_kernels() is %d, but this build and system "
        "should %s the accelerated kernels\n",
        active ? 1 : 0, active ? "not run" : "run");
    return -1;
  }
  return active ? 1 : 0;
}

#endif
