// Executable memory under W^X for compiled Code.
//
// macOS arm64: mmap(MAP_JIT), written with pthread_jit_write_protect_np
// off, then sys_icache_invalidate. A process under the hardened runtime
// needs the com.apple.security.cs.allow-jit entitlement (else mmap fails
// and install() returns false). A process with the
// com.apple.security.cs.jit-write-allowlist entitlement cannot host
// veclift: macOS terminates any caller of pthread_jit_write_protect_np
// there, and no public API reports that entitlement beforehand.
// Other POSIX: mmap read-write, copy,
// mprotect read-execute, __builtin___clear_cache. Windows x64:
// VirtualAlloc read-write, copy, VirtualProtect execute-read, and the
// function's unwind data registered with RtlAddFunctionTable (code and
// unwind data share one allocation, because RUNTIME_FUNCTION holds 32-bit
// offsets from a base address).
//
// A mapping belongs to the fork epoch that made it. After fork() a child
// must install its own copy before running code (current() is false for
// the parent's mapping); release() in the child never unmaps the parent's
// pages.
#ifndef VECLIFT_EXEC_HPP
#define VECLIFT_EXEC_HPP

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "veclift/codegen.hpp"

namespace veclift {

struct ExecMem {
  void* mem = nullptr;
  size_t len = 0;
  uint64_t epoch = 0;
  void* unwind_table = nullptr;  // Win64: the registered RUNTIME_FUNCTION
  void* entry() const { return mem; }
};

// Copies code into fresh executable memory. False with err when the
// process refuses executable memory or the platform is unsupported.
bool install(const Code& code, ExecMem& out, std::string* err);
// Packs n compiled functions contiguously into one page-rounded executable
// slab, respecting each entry's entry_align (minimum 64). On success, fills
// entry_offsets with the byte offset of each function from out.mem.
bool install_batch(const Code* codes, size_t n, ExecMem& out,
                   std::vector<size_t>& entry_offsets, std::string* err);
void release(ExecMem& m) noexcept;
// Whether install() has an implementation on this platform (POSIX on
// ARM64 or x86-64, Windows on x86-64). A process may still refuse
// executable memory at run time.
bool install_supported() noexcept;
namespace detail {
extern std::atomic<uint64_t> g_epoch;
}
// The current fork epoch (getpid() on POSIX, 1 elsewhere): a child process of
// fork() sees a new value. The fork handler that updates detail::g_epoch is
// registered once at load time (no std::call_once or mutexes). Where the
// handler cannot be registered, install() fails.
uint64_t fork_epoch() noexcept;
// fork_epoch() without the getpid() syscall, for the hot path: the load-time
// fork handler updates detail::g_epoch in every forked child.
inline uint64_t epoch_now() noexcept {
  return detail::g_epoch.load(std::memory_order_relaxed);
}
inline bool current(const ExecMem& m) noexcept {
  return m.mem != nullptr && m.epoch == epoch_now();
}

// Clang's -fsanitize=function reads a type signature just before the
// target of an indirect call. JIT code has none, so invoke JIT entry
// points through call_entry() (or mark callers VECLIFT_NO_SANITIZE_FUNCTION).
#if defined(__clang__)
#define VECLIFT_NO_SANITIZE_FUNCTION __attribute__((no_sanitize("function")))
#else
#define VECLIFT_NO_SANITIZE_FUNCTION
#endif

template <class F>
F entry_as(const ExecMem& m) {
  return reinterpret_cast<F>(m.mem);
}

template <class F, class... Args>
VECLIFT_NO_SANITIZE_FUNCTION inline decltype(auto) call_entry(F fn,
                                                              Args&&... args) {
  return fn(std::forward<Args>(args)...);
}

}  // namespace veclift

#endif
