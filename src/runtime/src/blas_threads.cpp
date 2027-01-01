// No Eigen here, and none of Accelerate's headers: the two threading
// controls are declared below.
#include <stanli/debug_switch.hpp>
#include <stanli/dense_blas.hpp>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <type_traits>
#include <vector>

#ifdef __APPLE__
#include <sys/sysctl.h>
#endif
#ifdef __linux__
#include <sched.h>

#include <fstream>
#include <string>
#endif
#ifndef _WIN32
#include <fcntl.h>
#include <unistd.h>
#endif
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

// Accelerate's per-thread threading controls from vecLib/thread_api.h,
// which macOS 15 added. They are declared here as weak imports, so the
// library still loads on older systems and the functions are null there.
// The header marks them API_AVAILABLE(macos(15.0)), which below a macOS 15
// deployment target requires a __builtin_available check. That check links
// compiler-rt's version test, which calls __assert_rtn, an entry point that
// R CMD check rejects in compiled code; tools/check_no_stdio.sh links the
// library to catch it. BLAS_THREADING is an enum with the fixed underlying
// type unsigned int; an opaque declaration of it keeps the functions'
// types the same as the header's. An SDK without the header has no
// definitions to link against, so the library then has no thread control.
#if defined(STANLI_ACCELERATE) && defined(__APPLE__) && \
    __has_include(<vecLib/thread_api.h>)
extern "C" {
enum BLAS_THREADING : unsigned int;
int BLASSetThreading(const enum BLAS_THREADING threading)
    __attribute__((weak_import));
enum BLAS_THREADING BLASGetThreading() __attribute__((weak_import));
}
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

namespace {
#ifdef STANLI_VECLIB_THREADING
// The values of enum BLAS_THREADING.
constexpr BLAS_THREADING kBlasMultiThreaded = static_cast<BLAS_THREADING>(0);
constexpr BLAS_THREADING kBlasSingleThreaded = static_cast<BLAS_THREADING>(1);
#endif
}  // namespace

bool blas_thread_control_available() {
#ifdef STANLI_VECLIB_THREADING
  return BLASSetThreading != nullptr && BLASGetThreading != nullptr;
#else
  return false;
#endif
}

bool blas_may_thread(bool parallel_blas, int parallel_chains,
                     int performance_cores) {
  return parallel_blas &&
         int64_t(parallel_chains) * 2 <= int64_t(performance_cores);
}

namespace {
// Reads the number at `text` (digits after optional blanks), or -1 when
// there is none; `end` gets the first character after it.
int64_t read_count(const char* text, const char** end) {
  while (*text == ' ' || *text == '\t') ++text;
  if (*text < '0' || *text > '9') return -1;
  int64_t n = 0;
  while (*text >= '0' && *text <= '9') {
    if (n > (int64_t(1) << 50)) return -1;
    n = n * 10 + (*text++ - '0');
  }
  *end = text;
  return n;
}

// CPUs that `quota` microseconds per `period` allow, rounded up; 0 for no
// limit.
int quota_cpus(int64_t quota, int64_t period) {
  if (quota <= 0 || period <= 0) return 0;
  const int64_t cpus = (quota + period - 1) / period;
  return cpus > (1 << 20) ? 0 : static_cast<int>(cpus);
}
}  // namespace

int cgroup_v2_cpu_limit(const char* cpu_max) {
  if (cpu_max == nullptr) return 0;
  const char* at = cpu_max;
  const int64_t quota = read_count(at, &at);
  if (quota < 0) return 0;  // "max" or nothing to read
  const int64_t period = read_count(at, &at);
  return quota_cpus(quota, period);
}

int cgroup_v1_cpu_limit(const char* quota_us, const char* period_us) {
  if (quota_us == nullptr || period_us == nullptr) return 0;
  const char* at = quota_us;
  const int64_t quota = read_count(at, &at);  // -1 has no digits: no limit
  at = period_us;
  const int64_t period = read_count(at, &at);
  return quota_cpus(quota, period);
}

const char* cgroup_v2_below_mount_root(const char* mountinfo,
                                       const char* path) {
  if (mountinfo == nullptr || path == nullptr) return path;
  // A line is "id parent major:minor root mount-point options [optional
  // fields] - fstype source super-options", with blanks between fields.
  for (const char* line = mountinfo; *line != '\0';) {
    const char* eol = line;
    while (*eol != '\0' && *eol != '\n') ++eol;
    const char* field[5] = {};
    size_t len[5] = {};
    const char* at = line;
    int n = 0;
    for (; n < 5 && at < eol; ++n) {
      while (at < eol && *at == ' ') ++at;
      field[n] = at;
      while (at < eol && *at != ' ') ++at;
      len[n] = static_cast<size_t>(at - field[n]);
    }
    const char* dash = at;
    while (dash + 2 < eol &&
           !(dash[0] == ' ' && dash[1] == '-' && dash[2] == ' '))
      ++dash;
    static const char kMount[] = "/sys/fs/cgroup";
    static const char kType[] = "cgroup2 ";
    if (n == 5 && dash + 2 < eol && len[4] == sizeof kMount - 1 &&
        std::strncmp(field[4], kMount, len[4]) == 0 &&
        static_cast<size_t>(eol - (dash + 3)) >= sizeof kType - 1 &&
        std::strncmp(dash + 3, kType, sizeof kType - 1) == 0) {
      const char* root = field[3];
      size_t root_len = len[3];
      while (root_len > 0 && root[root_len - 1] == '/') --root_len;
      if (std::strncmp(path, root, root_len) == 0 &&
          (path[root_len] == '/' || path[root_len] == '\0'))
        return path + root_len;
      return path;
    }
    line = *eol == '\n' ? eol + 1 : eol;
  }
  return path;
}

int read_small_file(const char* path, char* buf, size_t len) {
  if (buf == nullptr || len == 0) return -1;
  buf[0] = '\0';
#ifdef _WIN32
  (void)path;
  return -1;
#else
  const int fd = ::open(path, O_RDONLY | O_CLOEXEC);
  if (fd < 0) return -1;
  size_t got = 0;
  while (got + 1 < len) {
    const ssize_t n = ::read(fd, buf + got, len - 1 - got);
    if (n < 0) {
      if (errno == EINTR) continue;
      break;
    }
    if (n == 0) break;
    got += static_cast<size_t>(n);
  }
  ::close(fd);
  buf[got] = '\0';
  return static_cast<int>(got);
#endif
}

namespace {
#if defined(__linux__) && !defined(__EMSCRIPTEN__)
// The smallest CPU quota of this process's cgroup and its parents, in
// CPUs rounded up, or 0 when none limits it. cgroup v2 keeps the quota in
// cpu.max; v1 in the cpu controller's cpu.cfs_quota_us and
// cpu.cfs_period_us. Inside a container the cgroup is usually the root of
// the mount, so the files at the root count too.
int linux_cgroup_cpu_limit() {
  char cgroups[4096];
  if (read_small_file("/proc/self/cgroup", cgroups, sizeof cgroups) < 0)
    cgroups[0] = '\0';
  int limit = 0;
  const auto take = [&limit](int cpus) {
    if (cpus > 0 && (limit == 0 || cpus < limit)) limit = cpus;
  };
  // Walks from `dir` (a path ending in the cgroup, under `root`) up to
  // `root`, calling `read_dir` on each directory.
  const auto walk = [](std::string root, std::string path,
                       const auto& read_dir) {
    for (;;) {
      read_dir(root + path);
      if (path.empty() || path == "/") break;
      const size_t slash = path.rfind('/');
      path = slash == std::string::npos ? std::string() : path.substr(0, slash);
    }
  };
  char buf[128], period[128];
  const auto v2 = [&](const std::string& dir) {
    if (read_small_file((dir + "/cpu.max").c_str(), buf, sizeof buf) > 0)
      take(cgroup_v2_cpu_limit(buf));
  };
  const auto v1 = [&](const std::string& dir) {
    if (read_small_file((dir + "/cpu.cfs_quota_us").c_str(), buf, sizeof buf) >
            0 &&
        read_small_file((dir + "/cpu.cfs_period_us").c_str(), period,
                        sizeof period) > 0)
      take(cgroup_v1_cpu_limit(buf, period));
  };
  // Lines are "id:controllers:path"; v2's is "0::path".
  for (const char* line = cgroups; *line != '\0';) {
    const char* eol = line;
    while (*eol != '\0' && *eol != '\n') ++eol;
    const std::string entry(line, eol);
    line = *eol == '\n' ? eol + 1 : eol;
    const size_t c1 = entry.find(':');
    const size_t c2 = c1 == std::string::npos ? c1 : entry.find(':', c1 + 1);
    if (c2 == std::string::npos) continue;
    const std::string controllers = entry.substr(c1 + 1, c2 - c1 - 1);
    const std::string path = entry.substr(c2 + 1);
    if (controllers.empty()) {
      // Inside a container the mount may hold only the container's subtree
      // of the hierarchy that `path` names.
      std::vector<char> mounts(256 * 1024);
      if (read_small_file("/proc/self/mountinfo", mounts.data(),
                          mounts.size()) < 0)
        mounts[0] = '\0';
      walk("/sys/fs/cgroup",
           cgroup_v2_below_mount_root(mounts.data(), path.c_str()), v2);
      continue;
    }
    bool has_cpu = false;
    for (size_t at = 0; at <= controllers.size();) {
      size_t comma = controllers.find(',', at);
      if (comma == std::string::npos) comma = controllers.size();
      if (controllers.compare(at, comma - at, "cpu") == 0) has_cpu = true;
      at = comma + 1;
    }
    if (!has_cpu) continue;
    walk("/sys/fs/cgroup/cpu", path, v1);
    walk("/sys/fs/cgroup/cpu,cpuacct", path, v1);
  }
  v2("/sys/fs/cgroup");
  v1("/sys/fs/cgroup/cpu");
  v1("/sys/fs/cgroup/cpu,cpuacct");
  return limit;
}
#endif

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
  // sysfs counts every CPU; a CPU mask (taskset, a container) may allow
  // fewer. The mask lists logical CPUs, so it too is divided by the threads
  // per core. The wasm build defines __linux__ for TBB, and its libc has no
  // affinity call.
#ifndef __EMSCRIPTEN__
  cpu_set_t mask;
  if (sched_getaffinity(0, sizeof mask, &mask) == 0)
    cores = std::min(cores, std::max(1, CPU_COUNT(&mask) / smt));
  // A CPU quota (a container's --cpus, a systemd CPUQuota) caps the time
  // the process may run, whatever the mask allows.
  if (const int quota = linux_cgroup_cpu_limit(); quota > 0)
    cores = std::min(cores, quota);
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
template <typename T, typename = void>
struct has_efficiency_class : std::false_type {};
template <typename T>
struct has_efficiency_class<
    T, std::void_t<decltype(std::declval<const T&>().EfficiencyClass)>>
    : std::true_type {};

template <typename T>
int processor_efficiency_class(const T& proc) {
  if constexpr (has_efficiency_class<T>::value)
    return static_cast<int>(proc.EfficiencyClass);
  else
    return 0;
}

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
      const int cls = processor_efficiency_class(p->Processor);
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
  if (blas_thread_control_available()) {
    const BLAS_THREADING want =
        t_parallel_blas &&
                blas_may_thread(true, t_parallel_chains, performance_cores())
            ? kBlasMultiThreaded
            : kBlasSingleThreaded;
    if (want == kBlasMultiThreaded)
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
  if (restore_) BLASSetThreading(static_cast<BLAS_THREADING>(saved_));
#endif
}

}  // namespace stanli
