// Executable memory and fork epochs (see exec.hpp).
#include "veclift/exec.hpp"

#include <atomic>
#include <cstring>
#include <limits>
#include <vector>

#if (defined(__aarch64__) || defined(__x86_64__)) && \
    (defined(__APPLE__) || defined(__linux__))
#define VECLIFT_POSIX 1
#include <pthread.h>
#include <sys/mman.h>
#include <unistd.h>
#if defined(__APPLE__) && defined(__aarch64__)
#include <libkern/OSCacheControl.h>
#endif
#elif defined(_WIN32) && (defined(__x86_64__) || defined(_M_X64))
#define VECLIFT_WIN64 1
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace veclift {

namespace detail {
std::atomic<uint64_t> g_epoch{1};
}
namespace {
#ifdef VECLIFT_POSIX
uint64_t pid_epoch() noexcept { return static_cast<uint64_t>(::getpid()); }
void sync_epoch() noexcept {
  detail::g_epoch.store(pid_epoch(), std::memory_order_relaxed);
}
// Register the fork child handler once at load time (before main() and before
// threads or fork() exist). Avoids std::call_once / mutexes, which can
// deadlock a forked child if another thread held the init lock across fork().
// If pthread_atfork refused the handler (e.g. ENOMEM), g_atfork_ok stays false
// and install() maps nothing.
std::atomic<bool> g_atfork_ok{false};
struct AtForkRegistrar {
  AtForkRegistrar() noexcept {
    sync_epoch();
    if (pthread_atfork(nullptr, nullptr, &sync_epoch) == 0)
      g_atfork_ok.store(true, std::memory_order_relaxed);
  }
};
const AtForkRegistrar g_atfork_registrar;
#endif
}  // namespace

uint64_t fork_epoch() noexcept {
#ifdef VECLIFT_POSIX
  const uint64_t pid = pid_epoch();
  detail::g_epoch.store(pid, std::memory_order_relaxed);
  return pid;
#else
  return epoch_now();
#endif
}

bool install_batch(const Code* codes, size_t n, ExecMem& out,
                   std::vector<size_t>& entry_offsets, std::string* err) {
  auto fail = [err](const char* m) {
    if (err) *err = m;
    return false;
  };
  out = ExecMem();
  entry_offsets.clear();
  if (!codes || n == 0) return fail("empty batch");

  std::vector<size_t> offs;
  offs.reserve(n);
  size_t cursor = 0;
  for (size_t i = 0; i < n; ++i) {
    const Code& code = codes[i];
    if (code.target.isa == Isa::Wasm)
      return fail("WebAssembly is not machine code");
    const size_t sz = code.bytes.size();
    if (sz == 0) return fail("empty code");
    const size_t align = code.entry_align < 64 ? 64 : code.entry_align;
    if (align > 4096 || (align & (align - 1)) != 0)
      return fail("invalid entry_align");
    const size_t rem = cursor & (align - 1);
    const size_t pad = rem ? (align - rem) : 0;
    if (pad > std::numeric_limits<size_t>::max() - cursor)
      return fail("slab size overflow");
    const size_t off = cursor + pad;
    if (sz > std::numeric_limits<size_t>::max() - off)
      return fail("slab size overflow");
    offs.push_back(off);
    cursor = off + sz;
  }
  const size_t code_bytes = cursor;
  const uint64_t epoch = fork_epoch();

#if defined(VECLIFT_POSIX)
  if (!g_atfork_ok.load(std::memory_order_relaxed))
    return fail("no fork handler");
  const long ps = sysconf(_SC_PAGESIZE);
  const size_t page = ps > 0 ? (size_t)ps : 16384;
  if (code_bytes > std::numeric_limits<size_t>::max() - (page - 1))
    return fail("slab size overflow");
  const size_t len = (code_bytes + page - 1) / page * page;
#if defined(__APPLE__) && defined(__aarch64__)
  void* p = mmap(nullptr, len, PROT_READ | PROT_WRITE | PROT_EXEC,
                 MAP_PRIVATE | MAP_ANON | MAP_JIT, -1, 0);
  if (p == MAP_FAILED) return fail("mmap(MAP_JIT) failed");
  pthread_jit_write_protect_np(0);
  for (size_t i = 0; i < n; ++i) {
    std::memcpy(static_cast<uint8_t*>(p) + offs[i], codes[i].bytes.data(),
                codes[i].bytes.size());
  }
  pthread_jit_write_protect_np(1);
  sys_icache_invalidate(p, code_bytes);
#else
  void* p =
      mmap(nullptr, len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
  if (p == MAP_FAILED) return fail("mmap failed");
  for (size_t i = 0; i < n; ++i) {
    std::memcpy(static_cast<uint8_t*>(p) + offs[i], codes[i].bytes.data(),
                codes[i].bytes.size());
  }
  if (mprotect(p, len, PROT_READ | PROT_EXEC) != 0) {
    munmap(p, len);
    return fail("mprotect(PROT_EXEC) refused");
  }
  __builtin___clear_cache(static_cast<char*>(p),
                          static_cast<char*>(p) + code_bytes);
#endif
  out.mem = p;
  out.len = len;
  out.epoch = epoch;
  entry_offsets = std::move(offs);
  return true;
#elif defined(VECLIFT_WIN64)
  // Layout: aligned code blobs, 4-byte-aligned UNWIND_INFO blobs, contiguous
  // RUNTIME_FUNCTION array (sorted by ascending BeginAddress).
  constexpr size_t kMaxSlab = 0x7FFFFFFFu;
  if (code_bytes > kMaxSlab) return fail("slab exceeds Win64 2 GiB limit");
  auto align4_checked = [&](size_t v, size_t& out_v) -> bool {
    const size_t pad = (4 - (v & 3)) & 3;
    if (pad > kMaxSlab - v) return false;
    out_v = v + pad;
    return true;
  };
  std::vector<size_t> uw_offs(n, 0);
  size_t num_rf = 0;
  size_t tail = code_bytes;
  for (size_t i = 0; i < n; ++i) {
    if (codes[i].unwind.empty()) continue;
    size_t uw_off = 0;
    if (!align4_checked(tail, uw_off))
      return fail("slab exceeds Win64 2 GiB limit");
    const size_t uwsz = codes[i].unwind.size();
    if (uwsz > kMaxSlab - uw_off) return fail("slab exceeds Win64 2 GiB limit");
    uw_offs[i] = uw_off;
    tail = uw_off + uwsz;
    ++num_rf;
  }
  size_t rf_off = 0;
  if (!align4_checked(tail, rf_off))
    return fail("slab exceeds Win64 2 GiB limit");
  if (num_rf > (kMaxSlab - rf_off) / sizeof(RUNTIME_FUNCTION))
    return fail("slab exceeds Win64 2 GiB limit");
  const size_t total = rf_off + num_rf * sizeof(RUNTIME_FUNCTION);

  SYSTEM_INFO si;
  GetSystemInfo(&si);
  const size_t page = si.dwPageSize ? (size_t)si.dwPageSize : 4096;
  if (total > std::numeric_limits<size_t>::max() - (page - 1))
    return fail("slab size overflow");
  const size_t len = (total + page - 1) / page * page;
  uint8_t* p = static_cast<uint8_t*>(
      VirtualAlloc(nullptr, len, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE));
  if (!p) return fail("VirtualAlloc failed");
  for (size_t i = 0; i < n; ++i) {
    std::memcpy(p + offs[i], codes[i].bytes.data(), codes[i].bytes.size());
  }
  RUNTIME_FUNCTION* rf = nullptr;
  if (num_rf > 0) {
    rf = reinterpret_cast<RUNTIME_FUNCTION*>(p + rf_off);
    size_t r = 0;
    for (size_t i = 0; i < n; ++i) {
      if (codes[i].unwind.empty()) continue;
      std::memcpy(p + uw_offs[i], codes[i].unwind.data(),
                  codes[i].unwind.size());
      rf[r].BeginAddress = (DWORD)offs[i];
      rf[r].EndAddress = (DWORD)(offs[i] + codes[i].bytes.size());
      rf[r].UnwindData = (DWORD)uw_offs[i];
      ++r;
    }
  }
  DWORD old = 0;
  if (!VirtualProtect(p, len, PAGE_EXECUTE_READ, &old)) {
    VirtualFree(p, 0, MEM_RELEASE);
    return fail("VirtualProtect(PAGE_EXECUTE_READ) refused");
  }
  FlushInstructionCache(GetCurrentProcess(), p, code_bytes);
  if (rf && !RtlAddFunctionTable(rf, static_cast<DWORD>(num_rf),
                                 (DWORD64)(uintptr_t)p)) {
    VirtualFree(p, 0, MEM_RELEASE);
    return fail("RtlAddFunctionTable failed");
  }
  out.mem = p;
  out.len = len;
  out.epoch = epoch;
  out.unwind_table = rf;
  entry_offsets = std::move(offs);
  return true;
#else
  (void)code_bytes;
  (void)epoch;
  return fail("veclift: executable memory is not supported on this platform");
#endif
}

bool install(const Code& code, ExecMem& out, std::string* err) {
  std::vector<size_t> offs;
  return install_batch(&code, 1, out, offs, err);
}

bool install_supported() noexcept {
#if defined(VECLIFT_POSIX) || defined(VECLIFT_WIN64)
  return true;
#else
  return false;
#endif
}

void release(ExecMem& m) noexcept {
#if defined(VECLIFT_POSIX)
  // munmap only modifies this process's own page tables, so releasing an
  // inherited mapping in a forked child cannot affect the parent while
  // preventing address-space leaks across fork/destroy cycles.
  if (m.mem && m.len) munmap(m.mem, m.len);
#elif defined(VECLIFT_WIN64)
  if (m.unwind_table)
    RtlDeleteFunctionTable(static_cast<RUNTIME_FUNCTION*>(m.unwind_table));
  if (m.mem) VirtualFree(m.mem, 0, MEM_RELEASE);
#endif
  m = ExecMem();
}

}  // namespace veclift
