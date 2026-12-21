#include "build_id.hpp"

#include <stanli/capi.h>

#include "version.hpp"

#ifndef STANLI_BUILD_SOURCE
// A build that does not go through this project's CMake names the release
// instead of the git revision, and the platform as CMake would spell it
// (CMAKE_SYSTEM_NAME and CMAKE_SYSTEM_PROCESSOR).
#if defined(__EMSCRIPTEN__)
#define STANLI_BUILD_OS "Emscripten"
#elif defined(_WIN32)
#define STANLI_BUILD_OS "Windows"
#elif defined(__APPLE__)
#define STANLI_BUILD_OS "Darwin"
#elif defined(__linux__)
#define STANLI_BUILD_OS "Linux"
#else
#define STANLI_BUILD_OS "unknown"
#endif

#if defined(__EMSCRIPTEN__)
// Emscripten's CMake toolchain file sets the processor to x86.
#define STANLI_BUILD_CPU "x86"
#elif defined(_WIN32) && (defined(__x86_64__) || defined(_M_X64))
#define STANLI_BUILD_CPU "AMD64"
#elif defined(_WIN32) && (defined(__aarch64__) || defined(_M_ARM64))
#define STANLI_BUILD_CPU "ARM64"
#elif defined(__x86_64__)
#define STANLI_BUILD_CPU "x86_64"
#elif defined(__aarch64__) && defined(__APPLE__)
#define STANLI_BUILD_CPU "arm64"
#elif defined(__aarch64__)
#define STANLI_BUILD_CPU "aarch64"
#else
#define STANLI_BUILD_CPU "unknown"
#endif

#ifdef STAN_THREADS
#define STANLI_BUILD_THREADS "-threads"
#else
#define STANLI_BUILD_THREADS ""
#endif

#define STANLI_BUILD_SOURCE              \
  "v" STANLI_VERSION "-" STANLI_BUILD_OS \
  "-" STANLI_BUILD_CPU STANLI_BUILD_THREADS
#endif

#define STANLI_STRINGIFY_(x) #x
#define STANLI_STRINGIFY(x) STANLI_STRINGIFY_(x)

namespace stanli {

const char* runtime_build_id() {
  return "abi" STANLI_STRINGIFY(STANLI_ABI_VERSION) "-" STANLI_BUILD_SOURCE;
}

}  // namespace stanli
