// Executable memory and fork epochs (see exec.hpp).
#include "veclift/exec.hpp"

#include <atomic>
#include <cstring>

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

bool install(const Code& code, ExecMem& out, std::string* err) {
  auto fail = [err](const char* m) {
    if (err) *err = m;
    return false;
  };
  out = ExecMem();
  if (code.target.isa == Isa::Wasm)
    return fail("WebAssembly is not machine code");
  const size_t bytes = code.bytes.size();
  const uint64_t epoch = fork_epoch();
#if defined(VECLIFT_POSIX)
  if (!g_atfork_ok.load(std::memory_order_relaxed))
    return fail("no fork handler");
  const long ps = sysconf(_SC_PAGESIZE);
  const size_t page = ps > 0 ? (size_t)ps : 16384;
  const size_t len = (bytes + page - 1) / page * page;
  if (len == 0) return fail("empty code");
#if defined(__APPLE__) && defined(__aarch64__)
  void* p = mmap(nullptr, len, PROT_READ | PROT_WRITE | PROT_EXEC,
                 MAP_PRIVATE | MAP_ANON | MAP_JIT, -1, 0);
  if (p == MAP_FAILED) return fail("mmap(MAP_JIT) failed");
  pthread_jit_write_protect_np(0);
  std::memcpy(p, code.bytes.data(), bytes);
  pthread_jit_write_protect_np(1);
  sys_icache_invalidate(p, bytes);
#else
  void* p =
      mmap(nullptr, len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
  if (p == MAP_FAILED) return fail("mmap failed");
  std::memcpy(p, code.bytes.data(), bytes);
  if (mprotect(p, len, PROT_READ | PROT_EXEC) != 0) {
    munmap(p, len);
    return fail("mprotect(PROT_EXEC) refused");
  }
  __builtin___clear_cache(static_cast<char*>(p), static_cast<char*>(p) + bytes);
#endif
  out.mem = p;
  out.len = len;
  out.epoch = epoch;
  return true;
#elif defined(VECLIFT_WIN64)
  // Layout: code, UNWIND_INFO (4-byte aligned), RUNTIME_FUNCTION.
  const size_t uw_off = (bytes + 3) / 4 * 4;
  const size_t rf_off = (uw_off + code.unwind.size() + 3) / 4 * 4;
  const size_t total = rf_off + sizeof(RUNTIME_FUNCTION);
  SYSTEM_INFO si;
  GetSystemInfo(&si);
  const size_t page = si.dwPageSize ? (size_t)si.dwPageSize : 4096;
  const size_t len = (total + page - 1) / page * page;
  uint8_t* p = static_cast<uint8_t*>(
      VirtualAlloc(nullptr, len, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE));
  if (!p) return fail("VirtualAlloc failed");
  std::memcpy(p, code.bytes.data(), bytes);
  RUNTIME_FUNCTION* rf = nullptr;
  if (!code.unwind.empty()) {
    std::memcpy(p + uw_off, code.unwind.data(), code.unwind.size());
    rf = reinterpret_cast<RUNTIME_FUNCTION*>(p + rf_off);
    rf->BeginAddress = 0;
    rf->EndAddress = (DWORD)bytes;
    rf->UnwindData = (DWORD)uw_off;
  }
  DWORD old = 0;
  if (!VirtualProtect(p, len, PAGE_EXECUTE_READ, &old)) {
    VirtualFree(p, 0, MEM_RELEASE);
    return fail("VirtualProtect(PAGE_EXECUTE_READ) refused");
  }
  FlushInstructionCache(GetCurrentProcess(), p, bytes);
  if (rf && !RtlAddFunctionTable(rf, 1, (DWORD64)(uintptr_t)p)) {
    VirtualFree(p, 0, MEM_RELEASE);
    return fail("RtlAddFunctionTable failed");
  }
  out.mem = p;
  out.len = len;
  out.epoch = epoch;
  out.unwind_table = rf;
  return true;
#else
  (void)bytes;
  (void)epoch;
  return fail("veclift: executable memory is not supported on this platform");
#endif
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
  // A child never unmaps what its parent mapped: the pages are copies, but
  // a later mapping of its own may reuse the address.
  if (m.mem && m.epoch == fork_epoch()) munmap(m.mem, m.len);
#elif defined(VECLIFT_WIN64)
  if (m.unwind_table)
    RtlDeleteFunctionTable(static_cast<RUNTIME_FUNCTION*>(m.unwind_table));
  if (m.mem) VirtualFree(m.mem, 0, MEM_RELEASE);
#endif
  m = ExecMem();
}

}  // namespace veclift
