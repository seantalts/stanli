//! A developer switch for profiling generated code on Linux. With
//! STANLI_JIT_PERF_MAP=1 (or true, yes, on) every install appends a line
//! `START SIZE name` (hex) per compiled function and chunk to
//! /tmp/perf-<pid>.map, the file that `perf report` reads for code that has
//! no symbols. Names are `stanli_jit<N>_<role>` for an entry and
//! `stanli_jit<N>_<role>_r<region>_ops<a>_<b>` for a chunk, where N counts
//! installs in the process. Off by default and on other systems.

use std::collections::HashMap;
use std::io::Write;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

type Symbols = Vec<(u64, u64, String)>;

/// The names of compiled code between `stanli_jit_compile` and
/// `stanli_jit_code_free`, by the code buffer's address.
static PENDING: Mutex<Option<HashMap<usize, Symbols>>> = Mutex::new(None);
static INSTALLS: AtomicU64 = AtomicU64::new(0);

pub fn enabled() -> bool {
    cfg!(target_os = "linux")
        && std::env::var("STANLI_JIT_PERF_MAP")
            .is_ok_and(|v| matches!(v.to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on"))
}

pub fn remember(code: *const u8, symbols: Symbols) {
    if let Ok(mut p) = PENDING.lock() {
        p.get_or_insert_with(HashMap::new)
            .insert(code as usize, symbols);
    }
}

pub fn forget(code: *const u8) {
    if let Ok(mut p) = PENDING.lock() {
        if let Some(m) = p.as_mut() {
            m.remove(&(code as usize));
        }
    }
}

/// Appends the names of `code`, installed at `base`, to the process's map.
/// A failure to write only loses the names.
pub fn installed(code: *const u8, base: *const u8) {
    let Ok(p) = PENDING.lock() else { return };
    let Some(symbols) = p.as_ref().and_then(|m| m.get(&(code as usize))) else {
        return;
    };
    let seq = INSTALLS.fetch_add(1, Ordering::Relaxed);
    let mut text = Vec::new();
    let _ = write(&mut text, base as u64, seq, symbols);
    let path = format!("/tmp/perf-{}.map", std::process::id());
    if let Ok(mut f) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
    {
        let _ = f.write_all(&text);
    }
}

pub fn write(out: &mut impl Write, base: u64, seq: u64, symbols: &Symbols) -> std::io::Result<()> {
    for (off, len, name) in symbols {
        writeln!(out, "{:x} {:x} stanli_jit{seq}_{name}", base + off, len)?;
    }
    Ok(())
}
