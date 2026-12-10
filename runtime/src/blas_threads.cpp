// No Eigen here, and none of Accelerate's BLAS headers: thread_api.h
// declares only the threading controls.
#include <stanli/debug_switch.hpp>
#include <stanli/dense_blas.hpp>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <thread>

#ifdef __APPLE__
#include <sys/sysctl.h>
#endif
#ifdef __linux__
#include <sched.h>

#include <fstream>
#include <string>
#endif
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <vector>
#endif

// The functions are weak imports below a macOS 15 deployment target, so the
// library still loads on older systems.
#if defined(STANLI_ACCELERATE) && defined(__APPLE__) && \
    __has_include(<vecLib/thread_api.h>)
#include <vecLib/thread_api.h>
#define STANLI_VECLIB_THREADING 1
#endif

namespace stanli {

const char* blas_provider() {
#ifdef STANLI_ACCELERATE
  return "accelerate";
#else
  return "none";
#endif
}

bool blas_thread_control_available() {
#ifdef STANLI_VECLIB_THREADING
  if (__builtin_available(macOS 15.0, *)) return true;
#endif
  return false;
}

bool blas_may_thread(bool parallel_blas, int parallel_chains,
                     int performance_cores) {
  return parallel_blas &&
         int64_t(parallel_chains) * 2 <= int64_t(performance_cores);
}

namespace {
#ifdef __linux__
// The number of CPUs in a sysfs list such as "0-15,24", or 0.
int count_cpu_list(const char* path) {
  std::ifstream in(path);
  std::string list;
  if (!(in >> list)) return 0;
  int n = 0;
  size_t at = 0;
  while (at < list.size()) {
    const size_t comma = list.find(',', at);
    const std::string part = list.substr(
        at, comma == std::string::npos ? std::string::npos : comma - at);
    const size_t dash = part.find('-');
    const int lo = std::atoi(part.c_str());
    const int hi =
        dash == std::string::npos ? lo : std::atoi(part.c_str() + dash + 1);
    if (hi >= lo) n += hi - lo + 1;
    if (comma == std::string::npos) break;
    at = comma + 1;
  }
  return n;
}

// Physical cores of the fastest kind: on a hybrid Intel CPU the logical
// CPUs of cpu_core, else every logical CPU, divided by the threads per core.
int linux_performance_cores() {
  const int smt = std::max(
      1, count_cpu_list(
             "/sys/devices/system/cpu/cpu0/topology/thread_siblings_list"));
  int logical = count_cpu_list("/sys/devices/cpu_core/cpus");
  if (logical <= 0) {
    const unsigned hc = std::thread::hardware_concurrency();
    logical = hc > 0 ? static_cast<int>(hc) : 1;
  }
  int cores = std::max(1, logical / smt);
  // sysfs counts every CPU; a CPU mask (taskset, a container) may allow fewer.
  // The wasm build defines __linux__ for TBB, and its libc has no affinity
  // call.
#ifndef __EMSCRIPTEN__
  cpu_set_t mask;
  if (sched_getaffinity(0, sizeof mask, &mask) == 0)
    cores = std::min(cores, std::max(1, CPU_COUNT(&mask)));
#endif
  return cores;
}
#endif

// GetLogicalProcessorInformationEx needs Windows 7 headers; an older target
// falls back to hardware_concurrency.
#if defined(_WIN32) && defined(_WIN32_WINNT) && _WIN32_WINNT >= 0x0601
#define STANLI_WIN_CORES 1
#endif

#ifdef STANLI_WIN_CORES
// Physical cores of the highest efficiency class (performance cores on a
// hybrid CPU, every core otherwise).
int windows_performance_cores() {
  DWORD len = 0;
  GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
  if (len == 0) return 0;
  std::vector<char> buf(len);
  auto* info =
      reinterpret_cast<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buf.data());
  if (!GetLogicalProcessorInformationEx(RelationProcessorCore, info, &len))
    return 0;
  int best = -1, count = 0;
  for (DWORD at = 0; at < len;) {
    auto* p = reinterpret_cast<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(
        buf.data() + at);
    if (p->Relationship == RelationProcessorCore) {
      const int cls = p->Processor.EfficiencyClass;
      if (cls > best) {
        best = cls;
        count = 0;
      }
      if (cls == best) ++count;
    }
    at += p->Size;
  }
  return count;
}
#endif
}  // namespace

int performance_cores() {
  static const int cores = [] {
    if (const char* v = debug_env("STANLI_PERFORMANCE_CORES")) {
      const int n = std::atoi(v);
      if (n > 0) return n;
    }
#ifdef __APPLE__
    int n = 0;
    size_t len = sizeof n;
    if (sysctlbyname("hw.perflevel0.physicalcpu", &n, &len, nullptr, 0) == 0 &&
        n > 0)
      return n;
#endif
#ifdef __linux__
    return linux_performance_cores();
#endif
#ifdef STANLI_WIN_CORES
    if (const int w = windows_performance_cores(); w > 0) return w;
#endif
    const unsigned hc = std::thread::hardware_concurrency();
    return hc > 0 ? static_cast<int>(hc) : 1;
  }();
  return cores;
}

namespace {
thread_local bool t_parallel_blas = false;
thread_local int t_parallel_chains = 1;
std::atomic<uint64_t> g_threaded_calls{0};
}  // namespace

ParallelBlasScope::ParallelBlasScope(bool parallel_blas)
    : previous_(t_parallel_blas) {
  t_parallel_blas = parallel_blas;
}
ParallelBlasScope::~ParallelBlasScope() { t_parallel_blas = previous_; }

ParallelChainsScope::ParallelChainsScope(int chains)
    : previous_(t_parallel_chains) {
  t_parallel_chains = chains;
}
ParallelChainsScope::~ParallelChainsScope() { t_parallel_chains = previous_; }

BlasCallThreads::BlasCallThreads() {
#ifdef STANLI_VECLIB_THREADING
  if (__builtin_available(macOS 15.0, *)) {
    const BLAS_THREADING want =
        t_parallel_blas &&
                blas_may_thread(true, t_parallel_chains, performance_cores())
            ? BLAS_THREADING_MULTI_THREADED
            : BLAS_THREADING_SINGLE_THREADED;
    if (want == BLAS_THREADING_MULTI_THREADED)
      g_threaded_calls.fetch_add(1, std::memory_order_relaxed);
    saved_ = static_cast<unsigned>(BLASGetThreading());
    if (saved_ != static_cast<unsigned>(want))
      restore_ = BLASSetThreading(want) == 0;
  }
#endif
}

uint64_t BlasCallThreads::threaded_count() {
  return g_threaded_calls.load(std::memory_order_relaxed);
}

BlasCallThreads::~BlasCallThreads() {
#ifdef STANLI_VECLIB_THREADING
  if (__builtin_available(macOS 15.0, *)) {
    if (restore_) BLASSetThreading(static_cast<BLAS_THREADING>(saved_));
  }
#endif
}

}  // namespace stanli
