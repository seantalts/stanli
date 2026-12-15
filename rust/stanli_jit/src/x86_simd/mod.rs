//! Direct x86-64 AVX code for the inner loops of `FOR_BLOCK` bodies.
//!
//! Cranelift lowers block bodies with 128-bit `F64X2` vectors. On a CPU
//! with AVX2 and FMA, `lower/avx_block.rs` instead turns a body that is
//! plain lane arithmetic into a [`kernel::Kernel`] and emits it here as a
//! leaf function of 256-bit (4-lane) code. The function is placed in the
//! module's code buffer like a chunk, and the Cranelift code calls it at
//! `code_base + offset`, so the code still needs no relocation.
//!
//! - `enc.rs` encodes the instructions (VEX AVX and FMA3 forms, and a few
//!   integer ones).
//! - `kernel.rs` holds the kernel IR, the register allocator and the
//!   function's prologue, loop and epilogue, for the SysV and Win64 ABIs.
//!
//! The emitted code uses only AVX and FMA3 encodings (no AVX2 integer
//! forms, no AVX-512), and only after `host_supports` has checked the CPU at
//! run time. The static text of the library stays x86-64 baseline: this
//! crate writes these instructions as data and never executes them itself
//! on a CPU without them.
//!
//! Lanes are bit-for-bit the `F64X2` code's lanes: each lane operation is
//! the same IEEE-754 operation, fused multiply-adds appear only where the
//! Cranelift lowering fuses, and reductions keep the `F64X2` code's
//! accumulator order (see `kernel.rs`).

pub mod enc;
pub mod kernel;

#[cfg(test)]
mod tests;

/// Whether this CPU runs the kernels' instructions: AVX2 (which implies
/// AVX, and the OS support for the ymm state that the detection checks) and
/// FMA3.
pub fn host_supports() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Allocates registers for `k` and encodes it as a function
/// `extern fn(args: *mut u8)` in `abi`. `Err` when it does not fit.
pub fn compile(k: &kernel::Kernel, abi: kernel::Abi) -> Result<Vec<u8>, kernel::TooBig> {
    Ok(kernel::allocate(k, abi)?.encode())
}
