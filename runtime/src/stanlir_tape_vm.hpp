// Internal aligned storage and optional VM-backed growth for TapeArena::f64.
//
// Ownership contract (no TapeArena layout change):
//   A non-null f64 buffer is VM-backed if and only if
//   `tape_is_vm_backed(f64_cap)` is true (`kTapeVmEnabled &&
//   f64_cap >= kVmTapeThresholdDoubles`).
//   When `kTapeVmEnabled` is true, allocations at or above the threshold use
//   VM mappings exclusively with no heap fallback; failures throw
//   std::bad_alloc without mutating the existing buffer pointer or capacity.
//
// ASan/TSan/MSan, WASM, Windows, and unsupported Unix builds keep heap storage
// (on Windows, _aligned_malloc/_aligned_realloc/_aligned_free on every path).
#ifndef STANLI_STANLIR_TAPE_VM_HPP
#define STANLI_STANLIR_TAPE_VM_HPP

#include <stanli/poison_scratch.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>

#ifdef _WIN32
#include <malloc.h>
#elif !defined(__EMSCRIPTEN__) && !defined(__wasm__) && \
    (defined(__APPLE__) || defined(__linux__))
#include <sys/mman.h>
#include <unistd.h>
#if defined(__APPLE__)
#include <mach/mach.h>
#include <mach/mach_vm.h>
#include <mach/vm_inherit.h>
#include <mach/vm_prot.h>
#endif
#endif

namespace stanli {
namespace ir {
namespace tape_vm {

#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__)
#define STANLI_TAPE_SANITIZER 1
#elif defined(__has_feature)
#if __has_feature(address_sanitizer) || __has_feature(thread_sanitizer) || \
    __has_feature(memory_sanitizer)
#define STANLI_TAPE_SANITIZER 1
#endif
#endif

#if !defined(STANLI_TAPE_SANITIZER) && !defined(__EMSCRIPTEN__) && \
    !defined(__wasm__) && !defined(_WIN32) &&                      \
    (defined(__APPLE__) || (defined(__linux__) && defined(MREMAP_MAYMOVE)))
inline constexpr bool kTapeVmEnabled = true;
#else
inline constexpr bool kTapeVmEnabled = false;
#endif

#if defined(__linux__) && defined(MREMAP_MAYMOVE) && \
    !defined(__EMSCRIPTEN__) && !defined(__wasm__)
inline constexpr bool kTapeUseMremap = true;
#else
inline constexpr bool kTapeUseMremap = false;
#endif

static_assert(sizeof(double) == 8, "TapeArena::f64 expects IEEE-754 double");

inline constexpr size_t kTapeAlignBytes = 64;
inline constexpr size_t kVmTapeThresholdBytes = size_t{256} * 1024;
inline constexpr int64_t kVmTapeThresholdDoubles =
    static_cast<int64_t>(kVmTapeThresholdBytes / sizeof(double));
inline constexpr size_t kTapeFastGrowCapBytes = size_t{64} * 1024 * 1024;
inline constexpr int64_t kTapeFastGrowCapDoubles =
    static_cast<int64_t>(kTapeFastGrowCapBytes / sizeof(double));

inline constexpr bool tape_is_vm_backed(
    int64_t cap, bool vm_enabled = kTapeVmEnabled) noexcept {
  return vm_enabled && cap >= kVmTapeThresholdDoubles;
}

inline constexpr bool tape_is_valid_page_size(size_t page_size) noexcept {
  return page_size > 0 && (page_size % kTapeAlignBytes) == 0 &&
         (page_size & (page_size - 1)) == 0;
}

inline size_t tape_checked_mul_bytes(int64_t count, size_t elem_size) {
  if (count < 0) throw std::bad_alloc();
  constexpr uint64_t kMaxSizeBytes = std::numeric_limits<size_t>::max();
  constexpr uint64_t kMaxSignedBytes =
      static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
  const uint64_t max_bytes = std::min<uint64_t>(kMaxSizeBytes, kMaxSignedBytes);
  const uint64_t n = static_cast<uint64_t>(count);
  if (n > max_bytes / elem_size) throw std::bad_alloc();
  return static_cast<size_t>(n * elem_size);
}

struct TapeGrowPlan {
  int64_t new_cap = 0;
  size_t new_bytes = 0;
  bool vm_new = false;
};

// Computes the next capacity for TapeArena::f64 (2x below 64 MiB, 1.5x above)
// with overflow checks on growth arithmetic, byte conversion, and page
// rounding. Never falls back to heap when vm_enabled && target >= threshold.
inline TapeGrowPlan tape_plan_f64_grow(int64_t cap, int64_t need,
                                       size_t page_size, bool vm_enabled) {
  if (cap < 0 || need <= 0) throw std::bad_alloc();
  constexpr uint64_t kMaxSizeBytes = std::numeric_limits<size_t>::max();
  constexpr uint64_t kMaxSignedBytes =
      static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
  const uint64_t max_bytes = std::min<uint64_t>(kMaxSizeBytes, kMaxSignedBytes);
  const uint64_t max_doubles = max_bytes / sizeof(double);

  const uint64_t ucap = static_cast<uint64_t>(cap);
  const uint64_t uneed = static_cast<uint64_t>(need);
  if (uneed > max_doubles) throw std::bad_alloc();

  uint64_t grown = 0;
  if (ucap < static_cast<uint64_t>(kTapeFastGrowCapDoubles)) {
    grown = ucap <= max_doubles / 2 ? ucap * 2 : max_doubles;
  } else {
    const uint64_t half = ucap / 2;
    grown = ucap <= max_doubles - half ? ucap + half : max_doubles;
  }
  uint64_t target = std::max<uint64_t>({uneed, grown, uint64_t{64}});
  const bool vm_new =
      vm_enabled && target >= static_cast<uint64_t>(kVmTapeThresholdDoubles);
  size_t new_bytes =
      tape_checked_mul_bytes(static_cast<int64_t>(target), sizeof(double));
  if (vm_new) {
    if (!tape_is_valid_page_size(page_size)) throw std::bad_alloc();
    const size_t rem = new_bytes % page_size;
    if (rem != 0) {
      const size_t add = page_size - rem;
      if (static_cast<uint64_t>(new_bytes) > max_bytes - add)
        throw std::bad_alloc();
      new_bytes += add;
    }
    const uint64_t rounded_doubles = new_bytes / sizeof(double);
    if (rounded_doubles > max_doubles) throw std::bad_alloc();
    target = rounded_doubles;
  }
  return {static_cast<int64_t>(target), new_bytes, vm_new};
}

struct TapeRemapResult {
  bool ok = false;
  uintptr_t dst = 0;
  bool readable_writable = false;
};

template <typename Ops>
class TapeVmGuard {
 public:
  TapeVmGuard(Ops& ops, void* ptr, size_t bytes) noexcept
      : ops_(ops), ptr_(ptr), bytes_(bytes) {}
  TapeVmGuard(const TapeVmGuard&) = delete;
  TapeVmGuard& operator=(const TapeVmGuard&) = delete;
  ~TapeVmGuard() {
    if (ptr_ && bytes_ > 0) (void)ops_.vm_munmap(ptr_, bytes_);
  }
  void* get() const noexcept { return ptr_; }
  void* release() noexcept {
    void* p = ptr_;
    ptr_ = nullptr;
    bytes_ = 0;
    return p;
  }

 private:
  Ops& ops_;
  void* ptr_;
  size_t bytes_;
};

template <typename Ops>
void tape_free_f64_impl(double* p, int64_t cap, Ops& ops,
                        bool vm_enabled) noexcept {
  if (!p) return;
  if (tape_is_vm_backed(cap, vm_enabled)) {
    const size_t bytes =
        cap > 0 ? static_cast<size_t>(cap) * sizeof(double) : 0;
    if (bytes > 0) (void)ops.vm_munmap(p, bytes);
  } else {
    ops.heap_free(p);
  }
}

template <typename Ops>
void tape_regrow_f64_impl(double*& data, int64_t& cap, int64_t need, Ops& ops,
                          bool vm_enabled, bool use_mremap) {
  if (need <= cap) return;
  if (cap < 0 || need <= 0) throw std::bad_alloc();
  if (data == nullptr && cap > 0) throw std::bad_alloc();

  const bool has_old = (data != nullptr && cap > 0);
  const size_t old_bytes =
      has_old ? tape_checked_mul_bytes(cap, sizeof(double)) : 0;
  const bool vm_old = has_old && tape_is_vm_backed(cap, vm_enabled);
  const size_t page_size = vm_enabled ? ops.page_size() : 0;
  const TapeGrowPlan plan =
      tape_plan_f64_grow(cap, need, page_size, vm_enabled);
  if (vm_old && !plan.vm_new) throw std::bad_alloc();
  const int64_t old_cap = cap;

  if (!vm_old && !plan.vm_new) {
    // Heap -> Heap. On Windows, _aligned_realloc grows large buffers without
    // losing the original block on failure.
    if (has_old && plan.new_bytes >= kVmTapeThresholdBytes &&
        ops.supports_heap_realloc()) {
      void* fresh = ops.heap_realloc(data, plan.new_bytes);
      if (!fresh) throw std::bad_alloc();
      data = static_cast<double*>(fresh);
      cap = plan.new_cap;
      if (plan.new_cap > old_cap)
        ops.poison(data + old_cap, static_cast<size_t>(plan.new_cap - old_cap));
      return;
    }
    void* fresh = ops.heap_alloc(plan.new_bytes);
    if (!fresh) throw std::bad_alloc();
    if (has_old) ops.copy_bytes(fresh, data, old_bytes);
    ops.heap_free(data);
    data = static_cast<double*>(fresh);
    cap = plan.new_cap;
    if (plan.new_cap > old_cap)
      ops.poison(data + old_cap, static_cast<size_t>(plan.new_cap - old_cap));
    return;
  }

  if (!vm_old && plan.vm_new) {
    // Heap -> VM. Keep old heap buffer until the fresh mapping is validated
    // and populated.
    TapeVmGuard<Ops> guard(ops, ops.vm_mmap(plan.new_bytes), plan.new_bytes);
    if (!guard.get()) throw std::bad_alloc();
    if ((reinterpret_cast<uintptr_t>(guard.get()) % kTapeAlignBytes) != 0)
      throw std::bad_alloc();
    if (has_old) ops.copy_bytes(guard.get(), data, old_bytes);
    ops.heap_free(data);
    data = static_cast<double*>(guard.release());
    cap = plan.new_cap;
    if (plan.new_cap > old_cap)
      ops.poison(data + old_cap, static_cast<size_t>(plan.new_cap - old_cap));
    return;
  }

  // VM -> VM.
  if (old_bytes == 0 || (old_bytes % page_size) != 0 ||
      old_bytes > plan.new_bytes) {
    throw std::bad_alloc();
  }

  if (use_mremap) {
    void* fresh = ops.vm_mremap(data, old_bytes, plan.new_bytes);
    if (!fresh) throw std::bad_alloc();
    data = static_cast<double*>(fresh);
    cap = plan.new_cap;
    if (plan.new_cap > old_cap)
      ops.poison(data + old_cap, static_cast<size_t>(plan.new_cap - old_cap));
    return;
  }

  if ((reinterpret_cast<uintptr_t>(data) % page_size) != 0)
    throw std::bad_alloc();

  TapeVmGuard<Ops> guard(ops, ops.vm_mmap(plan.new_bytes), plan.new_bytes);
  if (!guard.get()) throw std::bad_alloc();
  const uintptr_t expected_dst = reinterpret_cast<uintptr_t>(guard.get());
  if ((expected_dst % kTapeAlignBytes) != 0) throw std::bad_alloc();

  const TapeRemapResult r = ops.vm_remap(guard.get(), data, old_bytes);
  if (!r.ok || r.dst != expected_dst || !r.readable_writable) {
    // Do not copy into a failed fixed-overwrite reservation: release the
    // reservation via TapeVmGuard and retain the original mapping untouched.
    throw std::bad_alloc();
  }

  // Unmap the old alias before releasing the destination guard and publishing
  // the new state. On failure, retain the original mapping and let
  // TapeVmGuard release the fresh reservation so no alias leaks.
  if (ops.vm_munmap(data, old_bytes) != 0) throw std::bad_alloc();
  data = static_cast<double*>(guard.release());
  cap = plan.new_cap;
  if (plan.new_cap > old_cap)
    ops.poison(data + old_cap, static_cast<size_t>(plan.new_cap - old_cap));
}

struct DefaultTapeOps {
  static size_t page_size() noexcept {
#if !defined(_WIN32) && !defined(__EMSCRIPTEN__) && !defined(__wasm__) && \
    (defined(__APPLE__) || defined(__linux__))
    const long ps = ::sysconf(_SC_PAGESIZE);
    return ps > 0 ? static_cast<size_t>(ps) : 0;
#else
    return 0;
#endif
  }

  static constexpr bool supports_heap_realloc() noexcept {
#ifdef _WIN32
    return true;
#else
    return false;
#endif
  }

  static void* heap_alloc(size_t bytes) noexcept {
#ifdef _WIN32
    return _aligned_malloc(bytes, kTapeAlignBytes);
#else
    void* fresh = nullptr;
    return (::posix_memalign(&fresh, kTapeAlignBytes, bytes) == 0 && fresh)
               ? fresh
               : nullptr;
#endif
  }

  static void* heap_realloc(void* ptr, size_t bytes) noexcept {
#ifdef _WIN32
    return _aligned_realloc(ptr, bytes, kTapeAlignBytes);
#else
    (void)ptr;
    (void)bytes;
    return nullptr;
#endif
  }

  static void heap_free(void* ptr) noexcept {
#ifdef _WIN32
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
  }

  static void* vm_mmap(size_t bytes) noexcept {
#if !defined(_WIN32) && !defined(__EMSCRIPTEN__) && !defined(__wasm__) && \
    (defined(__APPLE__) || defined(__linux__))
#ifdef MAP_ANONYMOUS
    constexpr int kMapAnon = MAP_ANONYMOUS;
#else
    constexpr int kMapAnon = MAP_ANON;
#endif
    void* p = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | kMapAnon, -1, 0);
    return p == MAP_FAILED ? nullptr : p;
#else
    (void)bytes;
    return nullptr;
#endif
  }

  static int vm_munmap(void* ptr, size_t bytes) noexcept {
#if !defined(_WIN32) && !defined(__EMSCRIPTEN__) && !defined(__wasm__) && \
    (defined(__APPLE__) || defined(__linux__))
    return ::munmap(ptr, bytes);
#else
    (void)ptr;
    (void)bytes;
    return 0;
#endif
  }

  static void* vm_mremap(void* ptr, size_t old_bytes,
                         size_t new_bytes) noexcept {
#if defined(__linux__) && defined(MREMAP_MAYMOVE) && \
    !defined(__EMSCRIPTEN__) && !defined(__wasm__)
    void* p = ::mremap(ptr, old_bytes, new_bytes, MREMAP_MAYMOVE);
    return p == MAP_FAILED ? nullptr : p;
#else
    (void)ptr;
    (void)old_bytes;
    (void)new_bytes;
    return nullptr;
#endif
  }

  static TapeRemapResult vm_remap(void* dst_ptr, void* src_ptr,
                                  size_t bytes) noexcept {
#if defined(__APPLE__) && !defined(__EMSCRIPTEN__) && !defined(__wasm__)
    mach_vm_address_t dst =
        static_cast<mach_vm_address_t>(reinterpret_cast<uintptr_t>(dst_ptr));
    const mach_vm_address_t src =
        static_cast<mach_vm_address_t>(reinterpret_cast<uintptr_t>(src_ptr));
    vm_prot_t cur_prot = VM_PROT_NONE;
    vm_prot_t max_prot = VM_PROT_NONE;
    const kern_return_t kr = mach_vm_remap(
        mach_task_self(), &dst, static_cast<mach_vm_size_t>(bytes),
        /*mask=*/0, VM_FLAGS_FIXED | VM_FLAGS_OVERWRITE, mach_task_self(), src,
        /*copy=*/FALSE, &cur_prot, &max_prot, VM_INHERIT_DEFAULT);
    const bool rw = (cur_prot & (VM_PROT_READ | VM_PROT_WRITE)) ==
                    (VM_PROT_READ | VM_PROT_WRITE);
    return {kr == KERN_SUCCESS, static_cast<uintptr_t>(dst), rw};
#else
    (void)dst_ptr;
    (void)src_ptr;
    (void)bytes;
    return {};
#endif
  }

  static void copy_bytes(void* dst, const void* src, size_t bytes) noexcept {
    std::memcpy(dst, src, bytes);
  }

  static void poison(double* ptr, size_t n) noexcept { poison_doubles(ptr, n); }
};

inline void tape_free_f64(double* p, int64_t cap) noexcept {
  DefaultTapeOps ops;
  tape_free_f64_impl(p, cap, ops, kTapeVmEnabled);
}

inline void tape_regrow_f64(double*& data, int64_t& cap, int64_t need) {
  DefaultTapeOps ops;
  tape_regrow_f64_impl(data, cap, need, ops, kTapeVmEnabled, kTapeUseMremap);
}

}  // namespace tape_vm
}  // namespace ir
}  // namespace stanli

#endif  // STANLI_STANLIR_TAPE_VM_HPP
