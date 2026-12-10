//! Cranelift code generator for post-AD StanLIR modules.
//!
//! The C ABI is `include/stanli_jit.h` (a byte-for-byte copy of the
//! runtime's locked header) plus `include/stanli_jit_exec.h` (executable
//! memory). `stanli_jit_compile` decodes an SLR1 buffer (`slr1.rs`), lowers
//! every present entry function (`lower.rs`) and returns position-independent
//! machine code with no relocations. Every `extern "C"` function catches
//! panics, so a Rust panic never unwinds into C or C++.

use std::ffi::c_char;
use std::panic::{catch_unwind, AssertUnwindSafe};

mod header;
mod lower;
mod memory;
mod perf_map;
mod slr1;
#[cfg(test)]
mod tests;

// ---- stanli_jit.h ----------------------------------------------------------

use header::define;

pub const OK: i32 = define("STANLI_JIT_OK") as i32;
pub const ERR_RUNTIME: i32 = define("STANLI_JIT_ERR_RUNTIME") as i32;
pub const ERR_BAD_ABI: i32 = define("STANLI_JIT_ERR_BAD_ABI") as i32;
pub const ERR_BAD_IR: i32 = define("STANLI_JIT_ERR_BAD_IR") as i32;
pub const ERR_TOO_LARGE: i32 = define("STANLI_JIT_ERR_TOO_LARGE") as i32;
pub const ERR_RELOC: i32 = define("STANLI_JIT_ERR_RELOC") as i32;
pub const ERR_UNSUPPORTED: i32 = define("STANLI_JIT_ERR_UNSUPPORTED") as i32;
pub const ERR_INTERNAL: i32 = define("STANLI_JIT_ERR_INTERNAL") as i32;

pub const FLAG_FAST_MODE: u32 = define("STANLI_JIT_FLAG_FAST_MODE") as u32;
pub const FLAG_VECTORIZE: u32 = define("STANLI_JIT_FLAG_VECTORIZE") as u32;
pub const FLAG_VERIFY_IR: u32 = define("STANLI_JIT_FLAG_VERIFY_IR") as u32;

// stanli_jit_fn_id.
pub mod fns {
    pub const CALL_KERNEL: u32 = 0;
    pub const TAPE_GROW: u32 = 1;
    pub const REJECT: u32 = 2;
    pub const PRINT: u32 = 3;
    pub const DIV_ZERO: u32 = 4;
    pub const INDEX_ERR: u32 = 5;
    pub const EXP: u32 = 6;
    pub const LOG: u32 = 7;
    pub const LOG1P: u32 = 8;
    pub const EXPM1: u32 = 9;
    pub const SIN: u32 = 10;
    pub const COS: u32 = 11;
    pub const TAN: u32 = 12;
    pub const SQRT: u32 = 13;
    pub const POW: u32 = 14;
    pub const LGAMMA: u32 = 15;
    pub const ERF: u32 = 16;
    pub const ERFC: u32 = 17;
    pub const FLOOR: u32 = 18;
    pub const CEIL: u32 = 19;
    pub const TRUNC: u32 = 20;
    pub const ROUND: u32 = 21;
    pub const FABS: u32 = 22;
    pub const TANH: u32 = 23;
    pub const SINH: u32 = 24;
    pub const COSH: u32 = 25;
    pub const ATAN: u32 = 26;
    pub const ASIN: u32 = 27;
    pub const ACOS: u32 = 28;
    // ABI 2.
    pub const TABLE_VALUE: u32 = 29;
    pub const TABLE_PULLBACK: u32 = 30;
    pub const SPECIAL_VALUE: u32 = 31;
    pub const SPECIAL_PULLBACK: u32 = 32;
    pub const MESSAGE_SPEC: u32 = 33;
    pub const CALL_KERNEL_DYN: u32 = 34;
    pub const CHECK_INDEX: u32 = 35;
    pub const UNARY_VALUE: u32 = 36;
    pub const UNARY_PULLBACK: u32 = 37;
    pub const BINARY_VALUE: u32 = 38;
    pub const BINARY_PULLBACK: u32 = 39;
    pub const REDUCE_VALUE: u32 = 40;
    pub const REDUCE_PULLBACK: u32 = 41;
    pub const DOT_VALUE: u32 = 42;
    pub const DOT_PULLBACK: u32 = 43;
    pub const BULK_ZERO: u32 = 44;
    pub const BULK_COPY: u32 = 45;
    pub const BULK_FILL: u32 = 46;
    pub const BULK_ADD_ADJ: u32 = 47;
    pub const BULK_GATHER: u32 = 48;
    pub const BULK_SCATTER_ADD: u32 = 49;
    pub const COUNT: u32 = 50;
}

#[repr(C)]
pub struct Options {
    pub abi_version: u32,
    pub flags: u32,
    pub opt_level: u32,
    pub reserved: u32,
}

#[repr(C)]
pub struct Code {
    pub code: *mut u8,
    pub code_len: usize,
    pub n_entries: u32,
    pub reserved: u32,
    pub entry_offset: [u64; slr1::ENTRY_COUNT],
    pub unwind: *mut u8,
    pub unwind_len: usize,
}

// ---- stanli_jit_exec.h -----------------------------------------------------

pub const EXEC_ERR_INVALID: i32 = -1;
pub const EXEC_ERR_UNAVAILABLE: i32 = -2;
pub const EXEC_ERR_FORKED: i32 = -3;
pub const EXEC_ERR_NO_ENTRY: i32 = -4;
pub const EXEC_ERR_PANIC: i32 = -5;
pub const NO_ENTRY: u64 = u64::MAX;
pub const FLAG_TEST_PANIC: u32 = 1 << 31;

/// One installed copy of a module's code.
pub struct Exec {
    mem: memory::ExecMem,
    entry_offset: [u64; slr1::ENTRY_COUNT],
}

// ---- helpers ---------------------------------------------------------------

fn write_err(err: *mut c_char, err_len: usize, msg: &str) {
    if err.is_null() || err_len == 0 {
        return;
    }
    let bytes = msg.as_bytes();
    let n = bytes.len().min(err_len - 1);
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), err as *mut u8, n);
        *err.add(n) = 0;
    }
}

/// Runs `f`, turning a panic into `fallback`. No panic unwinds into C.
fn guard_or<T, F: FnOnce() -> T>(fallback: T, f: F) -> T {
    catch_unwind(AssertUnwindSafe(f)).unwrap_or(fallback)
}

fn empty_code() -> Code {
    Code {
        code: std::ptr::null_mut(),
        code_len: 0,
        n_entries: 0,
        reserved: 0,
        entry_offset: [NO_ENTRY; slr1::ENTRY_COUNT],
        unwind: std::ptr::null_mut(),
        unwind_len: 0,
    }
}

// ---- stanli_jit.h entry points ---------------------------------------------

#[no_mangle]
pub extern "C" fn stanli_jit_version() -> *const c_char {
    #[cfg(target_arch = "aarch64")]
    const S: &std::ffi::CStr = c"stanli_jit 0.3.0 (SLR1 4, ABI 5, cranelift 0.138.1, aarch64)";
    #[cfg(target_arch = "x86_64")]
    const S: &std::ffi::CStr = c"stanli_jit 0.3.0 (SLR1 4, ABI 5, cranelift 0.138.1, x86_64)";
    guard_or(c"".as_ptr(), || S.as_ptr())
}

/// Compiles an SLR1 buffer (see `stanli_jit_compile` in stanli_jit.h).
///
/// # Safety
/// `slr` must point to `slr_len` readable bytes; `opt` must be NULL or
/// valid; `out` must be writable; `err` must be NULL or point to `err_len`
/// writable bytes.
#[no_mangle]
pub unsafe extern "C" fn stanli_jit_compile(
    slr: *const u8,
    slr_len: usize,
    opt: *const Options,
    out: *mut Code,
    err: *mut c_char,
    err_len: usize,
) -> i32 {
    let mut msg = String::new();
    let rc = guard_or(ERR_INTERNAL, || {
        if out.is_null() {
            msg = "out is NULL".into();
            return ERR_INTERNAL;
        }
        unsafe { out.write(empty_code()) };
        if slr.is_null() {
            msg = "the SLR1 buffer is NULL".into();
            return ERR_BAD_IR;
        }
        let defaults = Options {
            abi_version: slr1::ABI_VERSION,
            flags: 0,
            opt_level: 1,
            reserved: 0,
        };
        let opt = if opt.is_null() {
            &defaults
        } else {
            unsafe { &*opt }
        };
        if opt.flags & FLAG_TEST_PANIC != 0 {
            panic!("STANLI_JIT_FLAG_TEST_PANIC: a deliberate panic");
        }
        if opt.abi_version != slr1::ABI_VERSION {
            msg = format!(
                "stanli_jit_options.abi_version is {}; this generator implements {}",
                opt.abi_version,
                slr1::ABI_VERSION
            );
            return ERR_BAD_ABI;
        }
        if slr_len > slr1::MAX_IR_BYTES {
            msg = format!(
                "SLR1 buffer of {slr_len} bytes exceeds STANLI_JIT_MAX_IR_BYTES ({})",
                slr1::MAX_IR_BYTES
            );
            return ERR_TOO_LARGE;
        }
        let bytes = unsafe { std::slice::from_raw_parts(slr, slr_len) };
        let module = match slr1::decode(bytes) {
            Ok(m) => m,
            Err((rc, m)) => {
                msg = m;
                return rc;
            }
        };
        let compiled = match lower::compile(&module, opt) {
            Ok(c) => c,
            Err((rc, m)) => {
                msg = m;
                return rc;
            }
        };
        let len = compiled.code.len();
        let ptr = Box::into_raw(compiled.code.into_boxed_slice()) as *mut u8;
        if perf_map::enabled() {
            perf_map::remember(ptr, compiled.symbols);
        }
        unsafe {
            out.write(Code {
                code: ptr,
                code_len: len,
                n_entries: slr1::ENTRY_COUNT as u32,
                reserved: 0,
                entry_offset: compiled.entry_offset,
                unwind: std::ptr::null_mut(),
                unwind_len: 0,
            })
        };
        OK
    });
    if rc == ERR_INTERNAL && msg.is_empty() {
        msg = "internal panic in stanli_jit_compile".into();
    }
    if rc != OK {
        write_err(err, err_len, &msg);
    }
    rc
}

/// Frees the buffers of a `stanli_jit_code` and clears it.
///
/// # Safety
/// `code` must be NULL or a struct that `stanli_jit_compile` filled.
#[no_mangle]
pub unsafe extern "C" fn stanli_jit_code_free(code: *mut Code) {
    if code.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| unsafe {
        let c = &mut *code;
        if !c.code.is_null() {
            perf_map::forget(c.code);
            drop(Box::from_raw(std::ptr::slice_from_raw_parts_mut(
                c.code, c.code_len,
            )));
        }
        code.write(empty_code());
    }));
}

// ---- stanli_jit_exec.h entry points ----------------------------------------

#[no_mangle]
pub extern "C" fn stanli_jit_available() -> i32 {
    guard_or(0, || memory::available() as i32)
}

/// Maps a compiled module into executable memory.
///
/// # Safety
/// `code` must be NULL or a struct that `stanli_jit_compile` filled; `out`
/// must be writable; `err` must be NULL or point to `err_len` bytes.
#[no_mangle]
pub unsafe extern "C" fn stanli_jit_exec_install(
    code: *const Code,
    out: *mut *mut Exec,
    err: *mut c_char,
    err_len: usize,
) -> i32 {
    let mut msg = String::new();
    let rc = guard_or(EXEC_ERR_PANIC, || {
        if out.is_null() {
            msg = "out is NULL".into();
            return EXEC_ERR_INVALID;
        }
        unsafe { *out = std::ptr::null_mut() };
        if code.is_null() {
            msg = "code is NULL".into();
            return EXEC_ERR_INVALID;
        }
        let c = unsafe { &*code };
        if c.code.is_null() || c.code_len == 0 || c.n_entries as usize > slr1::ENTRY_COUNT {
            msg = "stanli_jit_code holds no code".into();
            return EXEC_ERR_INVALID;
        }
        let mut entry_offset = [NO_ENTRY; slr1::ENTRY_COUNT];
        for (k, e) in entry_offset
            .iter_mut()
            .enumerate()
            .take(c.n_entries as usize)
        {
            let o = c.entry_offset[k];
            if o != NO_ENTRY && o >= c.code_len as u64 {
                msg = format!("entry {k} offset {o} lies outside {} bytes", c.code_len);
                return EXEC_ERR_INVALID;
            }
            *e = o;
        }
        if !memory::available() {
            msg = "executable memory is not available in this process".into();
            return EXEC_ERR_UNAVAILABLE;
        }
        let bytes = unsafe { std::slice::from_raw_parts(c.code, c.code_len) };
        match memory::ExecMem::install(bytes) {
            Ok(mem) => {
                perf_map::installed(c.code, mem.ptr());
                let e = Box::new(Exec { mem, entry_offset });
                unsafe { *out = Box::into_raw(e) };
                OK
            }
            Err(m) => {
                msg = m;
                EXEC_ERR_UNAVAILABLE
            }
        }
    });
    if rc == EXEC_ERR_PANIC && msg.is_empty() {
        msg = "internal panic in stanli_jit_exec_install".into();
    }
    if rc != OK {
        write_err(err, err_len, &msg);
    }
    rc
}

/// Runs one entry point.
///
/// # Safety
/// `exec` must come from `stanli_jit_exec_install` and be live. `frame` must
/// be an IrFrame laid out as the SLR1 header's frame offsets describe, whose
/// buffers cover the module's values, adjoint cells and kernel sites.
#[no_mangle]
pub unsafe extern "C" fn stanli_jit_exec_run(
    exec: *const Exec,
    entry_idx: u32,
    frame: *mut u8,
) -> i32 {
    if exec.is_null() || frame.is_null() {
        return EXEC_ERR_INVALID;
    }
    guard_or(EXEC_ERR_PANIC, || {
        let e = unsafe { &*exec };
        // Epoch and pid (see memory::Origin): code installed before a fork
        // never runs in the child.
        if !e.mem.origin().is_current() {
            return EXEC_ERR_FORKED;
        }
        let Some(&off) = e.entry_offset.get(entry_idx as usize) else {
            return EXEC_ERR_NO_ENTRY;
        };
        if off == NO_ENTRY {
            return EXEC_ERR_NO_ENTRY;
        }
        // The Jacobian entry takes its io as well (stanli_jit_exec_entry).
        if entry_idx as usize == slr1::ENTRY_JACOBIAN {
            return EXEC_ERR_INVALID;
        }
        // The generated code cannot panic, and the callouts that it makes
        // are noexcept C functions. Its second argument is the code's base
        // address, where it finds its chunks (lower::compile).
        let base = e.mem.ptr();
        let f: extern "C" fn(*mut u8, *const u8) -> i32 =
            unsafe { std::mem::transmute(base.add(off as usize)) };
        f(frame, base)
    })
}

/// The address of entry `entry_idx` and the base address that its code
/// takes as its second argument, for a caller that runs the entry many times
/// (a solver callback). The address stays valid while `exec` lives, but only
/// in the process and fork epoch where `stanli_jit_exec_current` returns 1.
///
/// # Safety
/// `exec` must come from `stanli_jit_exec_install` and be live; `out_fn` and
/// `out_base` must be writable.
#[no_mangle]
pub unsafe extern "C" fn stanli_jit_exec_entry(
    exec: *const Exec,
    entry_idx: u32,
    out_fn: *mut *const u8,
    out_base: *mut *const u8,
) -> i32 {
    if exec.is_null() || out_fn.is_null() || out_base.is_null() {
        return EXEC_ERR_INVALID;
    }
    guard_or(EXEC_ERR_PANIC, || {
        let e = unsafe { &*exec };
        let Some(&off) = e.entry_offset.get(entry_idx as usize) else {
            return EXEC_ERR_NO_ENTRY;
        };
        if off == NO_ENTRY {
            return EXEC_ERR_NO_ENTRY;
        }
        let base = e.mem.ptr();
        unsafe {
            *out_fn = base.add(off as usize);
            *out_base = base;
        }
        OK
    })
}

/// 1 when `exec` was installed in this process and fork epoch, so that its
/// entries may run; 0 otherwise. This is the check that
/// `stanli_jit_exec_run` makes on every call.
///
/// # Safety
/// `exec` must be NULL or live.
#[no_mangle]
pub unsafe extern "C" fn stanli_jit_exec_current(exec: *const Exec) -> i32 {
    if exec.is_null() {
        return 0;
    }
    let e = unsafe { &*exec };
    i32::from(e.mem.origin().is_current())
}

/// A value that differs between this process and any process forked from
/// it (`memory::process_token`).
#[no_mangle]
pub extern "C" fn stanli_jit_process_token() -> u64 {
    memory::process_token()
}

/// Frees an exec.
///
/// # Safety
/// `exec` must be NULL or live, and must not be used afterwards.
#[no_mangle]
pub unsafe extern "C" fn stanli_jit_exec_free(exec: *mut Exec) {
    if exec.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| unsafe {
        drop(Box::from_raw(exec));
    }));
}
