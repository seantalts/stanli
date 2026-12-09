//! Executable memory under W^X, per OS, and fork detection.
//!
//! | OS            | allocate                         | write              | make executable                |
//! |---------------|----------------------------------|--------------------|--------------------------------|
//! | macOS arm64   | mmap RWX + MAP_JIT               | write protect off  | write protect on, icache flush |
//! | macOS x86_64  | mmap RW                          | memcpy             | mprotect RX                    |
//! | Linux         | mmap RW                          | memcpy             | mprotect RX (+ cache flush)    |
//! | Windows       | VirtualAlloc RW                  | memcpy             | VirtualProtect RX + flush      |
//!
//! Every failure returns `Err`, so the caller can fall back to the
//! interpreter. On macOS arm64 `pthread_jit_write_protect_np` is called only
//! after a `MAP_JIT` mapping has succeeded: a hardened process without the
//! `allow-jit` entitlement can crash in that call otherwise.
//!
//! The write-protect toggle is per thread. Only the installing thread writes,
//! and it runs no generated code while its protection is off.
//!
//! Fork: a child inherits the parent's mappings, but a `MAP_JIT` mapping in a
//! forked child is not something we rely on. Every mapping records the fork
//! epoch in which it was made. `pthread_atfork` advances the epoch in the
//! child, and code from an older epoch is refused (`STANLI_JIT_ERR_FORKED`)
//! until it is reinstalled. A mapping from an older epoch is never unmapped:
//! the child leaves it alone.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Once;

/// Advanced in the child of every `fork()`.
static FORK_EPOCH: AtomicU64 = AtomicU64::new(0);
static ATFORK: Once = Once::new();
/// Whether the atfork handler is registered, so that the epoch alone
/// detects a fork.
static ATFORK_OK: AtomicBool = AtomicBool::new(false);

#[cfg(unix)]
extern "C" fn on_fork_child() {
    FORK_EPOCH.fetch_add(1, Ordering::SeqCst);
}

/// Register the fork handler once per process.
pub fn ensure_fork_tracking() {
    ATFORK.call_once(|| {
        #[cfg(unix)]
        unsafe {
            // A failure leaves the epoch fixed. The pid check below still
            // catches a fork in that case.
            if libc::pthread_atfork(None, None, Some(on_fork_child)) == 0 {
                ATFORK_OK.store(true, Ordering::Release);
            }
        }
    });
}

/// Current fork epoch and process id. A mapping is valid only while both
/// match. The epoch catches every fork that runs the atfork handlers; the
/// pid catches a fork when registering the handler failed (see
/// `Origin::is_current`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Origin {
    epoch: u64,
    pid: u32,
}

pub fn current_pid() -> u32 {
    #[cfg(unix)]
    unsafe {
        libc::getpid() as u32
    }
    #[cfg(windows)]
    unsafe {
        win::GetCurrentProcessId()
    }
}

/// A value that differs between this process and any process forked from
/// it: the fork epoch, and the pid as well when the atfork handler is not
/// registered. Never 0.
pub fn process_token() -> u64 {
    ensure_fork_tracking();
    let epoch = FORK_EPOCH.load(Ordering::Acquire) & 0xffff_ffff;
    let pid = if ATFORK_OK.load(Ordering::Acquire) {
        0
    } else {
        u64::from(current_pid())
    };
    (pid << 32) | (epoch + 1)
}

pub fn origin() -> Origin {
    Origin {
        epoch: FORK_EPOCH.load(Ordering::Acquire),
        pid: current_pid(),
    }
}

/// The epoch half of the check: one atomic load.
#[inline]
pub fn same_epoch(o: &Origin) -> bool {
    FORK_EPOCH.load(Ordering::Relaxed) == o.epoch
}

impl Origin {
    /// The check run on every call into generated code. With the atfork
    /// handler registered, every `fork()` advances the epoch, so one atomic
    /// load decides; `getpid` is a system call on macOS and costs more than
    /// a small callback. Without the handler the pid decides as well.
    #[inline]
    pub fn is_current(&self) -> bool {
        same_epoch(self) && (ATFORK_OK.load(Ordering::Relaxed) || self.pid == current_pid())
    }
}

/// A block of executable memory holding one copy of the code.
pub struct ExecMem {
    ptr: *mut u8,
    map_len: usize,
    origin: Origin,
}

// The mapping is immutable once installed; it may be called from any thread.
unsafe impl Send for ExecMem {}
unsafe impl Sync for ExecMem {}

impl ExecMem {
    pub fn ptr(&self) -> *const u8 {
        self.ptr
    }
    pub fn origin(&self) -> &Origin {
        &self.origin
    }

    /// Copy `code` into fresh executable memory.
    pub fn install(code: &[u8]) -> Result<ExecMem, String> {
        if code.is_empty() {
            return Err("empty code buffer".into());
        }
        ensure_fork_tracking();
        let page = page_size();
        let map_len = code
            .len()
            .checked_add(page - 1)
            .ok_or("code size overflow")?
            & !(page - 1);
        let origin = origin();
        let ptr = unsafe { sys::install(code, map_len)? };
        Ok(ExecMem {
            ptr,
            map_len,
            origin,
        })
    }
}

impl Drop for ExecMem {
    fn drop(&mut self) {
        // In a forked child the mapping belongs to the parent's image; leave
        // it alone rather than unmap a range that we did not create here.
        if self.origin.is_current() {
            unsafe { sys::release(self.ptr, self.map_len) };
        }
    }
}

fn page_size() -> usize {
    #[cfg(unix)]
    {
        let p = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        if p > 0 && (p as usize).is_power_of_two() {
            p as usize
        } else {
            16384
        }
    }
    #[cfg(windows)]
    {
        65536 // allocation granularity; a multiple of the page size
    }
}

// ---------------------------------------------------------------------------
// The availability probe.

/// 0 = not probed, 1 = available, 2 = unavailable. Paired with the origin of
/// the probe, so a forked child probes again.
static PROBE_STATE: AtomicU64 = AtomicU64::new(0);
static PROBE_EPOCH: AtomicU64 = AtomicU64::new(u64::MAX);
static PROBE_PID: AtomicU64 = AtomicU64::new(u64::MAX);

/// A tiny function that returns 42, in this host's machine code.
fn probe_code() -> &'static [u8] {
    #[cfg(target_arch = "aarch64")]
    {
        // mov w0, #42 ; ret
        &[0x40, 0x05, 0x80, 0x52, 0xc0, 0x03, 0x5f, 0xd6]
    }
    #[cfg(target_arch = "x86_64")]
    {
        // mov eax, 42 ; ret
        &[0xb8, 0x2a, 0x00, 0x00, 0x00, 0xc3]
    }
}

fn run_probe() -> bool {
    let mem = match ExecMem::install(probe_code()) {
        Ok(m) => m,
        Err(_) => return false,
    };
    let f: extern "C" fn() -> i32 = unsafe { std::mem::transmute(mem.ptr()) };
    f() == 42
}

/// Cached per process: a fork in between makes the child probe again.
pub fn available() -> bool {
    ensure_fork_tracking();
    let o = origin();
    let state = PROBE_STATE.load(Ordering::Acquire);
    if state != 0
        && PROBE_EPOCH.load(Ordering::Acquire) == o.epoch
        && PROBE_PID.load(Ordering::Acquire) == o.pid as u64
    {
        return state == 1;
    }
    let ok = run_probe();
    // Benign race: two threads may both probe and store the same answer.
    PROBE_EPOCH.store(o.epoch, Ordering::Release);
    PROBE_PID.store(o.pid as u64, Ordering::Release);
    PROBE_STATE.store(if ok { 1 } else { 2 }, Ordering::Release);
    ok
}

// ---------------------------------------------------------------------------
// Per-OS implementations.

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod sys {
    use std::ffi::c_void;

    extern "C" {
        fn pthread_jit_write_protect_np(enabled: libc::c_int);
        fn sys_icache_invalidate(start: *mut c_void, len: libc::size_t);
    }

    pub unsafe fn install(code: &[u8], map_len: usize) -> Result<*mut u8, String> {
        let p = libc::mmap(
            std::ptr::null_mut(),
            map_len,
            libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC,
            libc::MAP_PRIVATE | libc::MAP_ANON | libc::MAP_JIT,
            -1,
            0,
        );
        if p == libc::MAP_FAILED {
            // Never touch the write-protect toggle without a MAP_JIT page.
            return Err("mmap(MAP_JIT) failed".into());
        }
        let p = p as *mut u8;
        pthread_jit_write_protect_np(0);
        std::ptr::copy_nonoverlapping(code.as_ptr(), p, code.len());
        pthread_jit_write_protect_np(1);
        sys_icache_invalidate(p as *mut c_void, code.len());
        Ok(p)
    }

    pub unsafe fn release(p: *mut u8, map_len: usize) {
        libc::munmap(p as *mut c_void, map_len);
    }
}

#[cfg(all(unix, not(all(target_os = "macos", target_arch = "aarch64"))))]
mod sys {
    use std::ffi::c_void;

    #[cfg(target_arch = "aarch64")]
    extern "C" {
        // From libgcc / compiler-rt.
        fn __clear_cache(start: *mut libc::c_char, end: *mut libc::c_char);
    }

    pub unsafe fn install(code: &[u8], map_len: usize) -> Result<*mut u8, String> {
        let p = libc::mmap(
            std::ptr::null_mut(),
            map_len,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANON,
            -1,
            0,
        );
        if p == libc::MAP_FAILED {
            return Err("mmap(RW) failed".into());
        }
        std::ptr::copy_nonoverlapping(code.as_ptr(), p as *mut u8, code.len());
        if libc::mprotect(p, map_len, libc::PROT_READ | libc::PROT_EXEC) != 0 {
            // SELinux execmem, a noexec policy, or a hardened macOS host.
            libc::munmap(p, map_len);
            return Err("mprotect(RX) denied".into());
        }
        #[cfg(target_arch = "aarch64")]
        __clear_cache(
            p as *mut libc::c_char,
            (p as *mut libc::c_char).add(code.len()),
        );
        Ok(p as *mut u8)
    }

    pub unsafe fn release(p: *mut u8, map_len: usize) {
        libc::munmap(p as *mut c_void, map_len);
    }
}

#[cfg(windows)]
mod win {
    use std::ffi::c_void;
    pub const MEM_COMMIT: u32 = 0x1000;
    pub const MEM_RESERVE: u32 = 0x2000;
    pub const MEM_RELEASE: u32 = 0x8000;
    pub const PAGE_READWRITE: u32 = 0x04;
    pub const PAGE_EXECUTE_READ: u32 = 0x20;
    #[link(name = "kernel32")]
    extern "system" {
        pub fn VirtualAlloc(addr: *mut c_void, size: usize, ty: u32, protect: u32) -> *mut c_void;
        pub fn VirtualProtect(addr: *mut c_void, size: usize, protect: u32, old: *mut u32) -> i32;
        pub fn VirtualFree(addr: *mut c_void, size: usize, ty: u32) -> i32;
        pub fn FlushInstructionCache(process: *mut c_void, addr: *const c_void, size: usize)
            -> i32;
        pub fn GetCurrentProcess() -> *mut c_void;
        pub fn GetCurrentProcessId() -> u32;
    }
}

#[cfg(windows)]
mod sys {
    use super::win::*;
    use std::ffi::c_void;

    pub unsafe fn install(code: &[u8], map_len: usize) -> Result<*mut u8, String> {
        let p = VirtualAlloc(
            std::ptr::null_mut(),
            map_len,
            MEM_COMMIT | MEM_RESERVE,
            PAGE_READWRITE,
        );
        if p.is_null() {
            return Err("VirtualAlloc failed".into());
        }
        std::ptr::copy_nonoverlapping(code.as_ptr(), p as *mut u8, code.len());
        let mut old = 0u32;
        if VirtualProtect(p, map_len, PAGE_EXECUTE_READ, &mut old) == 0 {
            // Arbitrary Code Guard (dynamic code policy) lands here.
            VirtualFree(p, 0, MEM_RELEASE);
            return Err("VirtualProtect(PAGE_EXECUTE_READ) denied".into());
        }
        FlushInstructionCache(GetCurrentProcess(), p as *const c_void, code.len());
        Ok(p as *mut u8)
    }

    pub unsafe fn release(p: *mut u8, _map_len: usize) {
        VirtualFree(p as *mut c_void, 0, MEM_RELEASE);
    }
}
