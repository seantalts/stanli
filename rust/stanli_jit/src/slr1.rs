//! Decoder for the SLR1 wire format that `serialize_slr1` writes
//! (runtime/src/stanlir_ad.cpp).
//!
//! Every integer is little-endian. The layout, in order:
//!
//! ```text
//! u32 magic, u32 version, u32 abi_version
//! u32 n_entries (= 4), u32 entry_fn[4]
//! u32 n_words (= 51), u32 stanli_jit_frame_offsets[51]
//! u32 n_types, { u8 elem, rank, layout, flags, size_class;
//!                i32 dims[4]; i64 val_offset } per value
//! i64 n_vals
//! u32 n_ops, { u16 kind, sub; u8 law, flags; u16 n_in, n_out, n_regions;
//!              u32 first_in, first_out, first_region, aux } per op
//! u32 n_operands, u32 operand[]
//! u32 n_regions, { u32 n_args, u32 args[]; u32 n_ops, u32 ops[] } per region
//! u32 n_functions, { u32 body; u8 role, multi_sweep; u32 n, u32 params[];
//!                    u8 param_active[n];
//!                    u32 n, u32 results[]; i64 n_adj; u32 n_adj_cells;
//!                    i64 adj_cell_offset[n_adj_cells];
//!                    u32 n, u32 val_to_adj_cell[] } per function
//! u32 n_pool, f64 pool[]
//! u32 n_sites, { u16 opcode; u8 variant, unit_seed, n_in, has_backward,
//!                stateful, may_throw, in_mask, out_mask, adjoint_mask,
//!                dyn_lengths; i8 dyn_extent_in; i64 dyn_capacity;
//!                i64 scratch_len; u32 n_idata, i32 idata[] } per site
//! u32 n_messages, { u32 len, u8 bytes[len] } per message
//! { u8 error; u32 n, { u32 len, u8 bytes[len] } chunks[n];
//!   u32 n, { u8 flags; u32 n, i64 dims[n] } shapes[n]; u8 tuple } per message
//! u8 jacobian, u32 n_zero, { i64 begin, end } per zeroed adjoint range
//! { u32 n, u32 comp_cell[n] } per function (n is 0 or n_adj_cells)
//! [optional trailing PLN1 section:
//!   u32 magic (= 0x314E4C50 "PLN1"), u32 n_plans,
//!   { u32 fn_idx, u32 op_idx, u8 flags,
//!     u32 n, u32 val_tiles[n],
//!     u32 n, u32 body_vals[n],
//!     u32 n, i64 cell_tiles[n],
//!     u32 n, { u32 val, f64 value } const_vals[n],
//!     u32 n, { u32 val, i32 off, u8 wrapped } affine_iv[n],
//!     u32 n, { u32 base, i32 off, u8 wrapped } contig_checks[n],
//!     u32 n, { u32 op_idx, u8 reject_on_true } reject_ifs[n],
//!     u32 n, { u32 val, u8 comp } target_adds[n],
//!     u32 n, { u32 op_idx, u8 occ, u32 dst, i64 adj_off, u8 comp } shadow_writes[n],
//!     u32 n, u32 proven_indirect_adj_idx[n] } per plan]
//! ```
//!
//! Version 2 added the parameter activity bytes, the site's adjoint mask
//! and dynamic-length contract, and the message templates. Version 3 added
//! the request for the Jacobian entry of the pair in entries 0 and 1 (whose
//! backward must be multi-sweep), with the adjoint cells that it zeroes
//! before each sweep. Version 4 added each function's compensation cells
//! (Function::comp_cell) for the kCompensated ops. The generator
//! hands every message to the runtime's FN_MESSAGE_SPEC callout, so it
//! checks the templates' structure and keeps none of them.
//!
//! The decoder checks structure only: every count against the bytes that
//! remain (before it allocates), every index against its table, and every
//! value's storage against `n_vals`. Whether an op makes sense is checked
//! when it is lowered, and only for ops that a compiled entry can reach.

use std::collections::{HashMap, HashSet};

use crate::header::define;
use crate::{ERR_BAD_ABI, ERR_BAD_IR, ERR_TOO_LARGE};

pub const BLOCK_PLAN_MAGIC: u32 = 0x314E_4C50; // "PLN1" little-endian

pub type Fail = (i32, String);

pub const SLR1_MAGIC: u32 = define("STANLI_SLR1_MAGIC") as u32;
pub const SLR1_VERSION: u32 = define("STANLI_SLR1_VERSION") as u32;
pub const ABI_VERSION: u32 = define("STANLI_JIT_ABI_VERSION") as u32;
/// The functions that the header names (STANLI_SLR1_ENTRY_COUNT).
pub const SLR1_ENTRY_COUNT: usize = define("STANLI_SLR1_ENTRY_COUNT") as usize;
/// Entry points of the compiled code (STANLI_JIT_ENTRY_COUNT): the four
/// functions and the Jacobian driver.
pub const ENTRY_COUNT: usize = define("STANLI_JIT_ENTRY_COUNT") as usize;
pub const ENTRY_JACOBIAN: usize = define("STANLI_JIT_ENTRY_JACOBIAN") as usize;
/// Reserved site opcodes (stanli_jit.h): runtime kernels whose contract
/// generated code may compute inline.
pub const SITE_TABLE_READ: u16 = define("STANLI_JIT_SITE_TABLE_READ") as u16;
pub const SITE_LOOP_BOUNDS: u16 = define("STANLI_JIT_SITE_LOOP_BOUNDS") as u16;
pub const SITE_NOEXCEPT: u16 = define("STANLI_JIT_SITE_NOEXCEPT") as u16;
pub const SITE_DIRECT_COMP: u16 = define("STANLI_JIT_SITE_DIRECT_COMP") as u16;
pub const SITE_RANGED_DOT: u16 = define("STANLI_JIT_SITE_RANGED_DOT") as u16;
pub const MAX_IR_BYTES: usize = define("STANLI_JIT_MAX_IR_BYTES") as usize;
pub const NONE: u32 = u32::MAX;

/// Largest element count of one value, and largest `n_vals`. A value slot
/// is a double, so this is 16 GiB of values: far beyond any real model, and
/// small enough that byte offsets never overflow an i64.
const MAX_ELEMS: i64 = 1 << 31;

// OpKind (generated from tools/ir_schema/ops.py).
pub use crate::slr1_gen::op;

/// `stanli_jit_frame_offsets`, word for word.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct FrameOffsets {
    pub frame_size: u32,
    pub vals: u32,
    pub n_vals: u32,
    pub adj: u32,
    pub n_adj: u32,
    pub data: u32,
    pub pool: u32,
    pub tape_f64: u32,
    pub tape_f64_top: u32,
    pub tape_f64_cap: u32,
    pub tape_f64_cursor: u32,
    pub tape_bits: u32,
    pub tape_bit_top: u32,
    pub tape_bit_cap: u32,
    pub tape_bit_cursor: u32,
    pub tape_trips: u32,
    pub tape_trip_top: u32,
    pub tape_trip_cap: u32,
    pub tape_trip_cursor: u32,
    pub ctxs: u32,
    pub n_ctxs: u32,
    pub fns: u32,
    pub site_fns: u32,
    pub eval_state: u32,
    pub lp: u32,
    pub lp_adj: u32,
    pub mode: u32,
    pub reverse_ready: u32,
    pub multi_sweep: u32,
    pub states: u32,
    pub module: u32,
    pub ctx_size: u32,
    pub ctx_in: u32,
    pub ctx_n_in: u32,
    pub ctx_out: u32,
    pub ctx_variant: u32,
    pub ctx_scratch: u32,
    pub ctx_idata: u32,
    pub ctx_n_idata: u32,
    pub ctx_udata: u32,
    pub ctx_eval_state: u32,
    pub ctx_state: u32,
    pub ctx_out2: u32,
    pub ctx_in_adj: u32,
    pub ctx_out_adj: u32,
    pub ctx_out_adj_vec: u32,
    pub ctx_out2_adj: u32,
    pub ctx_unit_seed: u32,
    pub desc_size: u32,
    pub scratch_alignment: u32,
    /// IrFrame::ctx_bound (u64): bit `f` is set once function `f` has
    /// filled its bound kernel contexts (`lower::bound_ctx`) in this frame.
    pub ctx_bound: u32,
    /// IrFrame::lp_comp (f64): the compensation of the function's
    /// kCompensated TargetAdds.
    pub lp_comp: u32,
}

pub const FRAME_OFFSET_WORDS: usize = std::mem::size_of::<FrameOffsets>() / 4;
const _: () = assert!(FRAME_OFFSET_WORDS == 52);

/// A value's type. Every element is stored as a double, whatever its
/// `Elem`, so the generator needs only the shape and the storage.
#[derive(Clone, Copy, Debug)]
pub struct Ty {
    pub rank: u8,
    pub layout: u8,
    pub dims: [i32; 4],
    /// First slot in `IrFrame::vals`.
    pub off: i64,
    /// Number of elements (the product of the first `rank` dims).
    pub len: i64,
}

#[derive(Clone, Copy, Debug)]
pub struct Op {
    pub kind: u16,
    pub sub: u16,
    pub law: u8,
    /// OpFlags (stanlir.hpp); generated code reads kCompensated.
    pub flags: u8,
    pub n_in: u16,
    pub n_out: u16,
    pub n_regions: u16,
    pub first_in: u32,
    pub first_out: u32,
    pub first_region: u32,
    pub aux: u32,
}

#[derive(Debug, Default)]
pub struct Region {
    pub args: Vec<u32>,
    pub ops: Vec<u32>,
}

pub const ROLE_FWDBWD: u8 = 7;

#[derive(Debug, Default)]
pub struct Func {
    pub body: u32,
    /// `FunctionRole` (`stanlir.hpp`); e.g. `ROLE_FWDBWD` (7).
    pub role: u8,
    /// A backward that reads its tape below cursors, so that it can run
    /// any number of times after one forward.
    pub multi_sweep: bool,
    /// The function's parameters and results (`Function::params` and
    /// `Function::results`), which the caller writes or reads in `vals`.
    pub params: Vec<u32>,
    pub results: Vec<u32>,
    pub n_adj: i64,
    pub adj_cell_offset: Vec<i64>,
    pub val_to_adj_cell: Vec<u32>,
    /// Per adjoint cell, the cell that holds the compensation of the
    /// kCompensated additions to it, or NONE (empty: none has one).
    pub comp_cell: Vec<u32>,
}

#[derive(Debug, Default)]
pub struct Site {
    /// The kernel's opcode, or a reserved builtin (`SITE_TABLE_READ`,
    /// `SITE_LOOP_BOUNDS`) that generated code may inline.
    pub opcode: u16,
    pub variant: u8,
    pub unit_seed: u8,
    /// KernelSite::n_in: the number of inputs of a forward call.
    pub n_in: u8,
    /// The kernel has a KernelState (KernelSite::make_state): every call
    /// passes the frame's `states[site]`.
    pub stateful: bool,
    /// Inputs that may receive an adjoint; a backward call passes the
    /// others no adjoint buffer.
    pub adjoint_mask: u8,
    /// KernelSite::dyn_lengths, dyn_extent_in and dyn_capacity: when
    /// `dyn_lengths` is nonzero, every call goes through
    /// FN_CALL_KERNEL_DYN.
    pub dyn_lengths: u8,
    pub dyn_extent_in: i8,
    pub dyn_capacity: i64,
    pub scratch_len: i64,
}

#[derive(Clone, Debug)]
pub struct ShadowWrite {
    pub op_idx: u32,
    pub occ: u8,
    pub dst: u32,
    pub adj_off: i64,
    pub compensated: bool,
}

#[derive(Clone, Debug)]
pub struct ArmGuard {
    pub cond: u32,
    pub when_true: bool,
    pub finite: Vec<u32>,
}

#[derive(Clone, Debug)]
pub struct ArmSkip {
    pub op_idx: u32,
    pub guard: u32,
    pub fill_mask: u8,
    pub fill: [f64; 3],
}

/// Verified 64-lane SIMD plan for one forward `FOR_BLOCK` loop, computed in
/// C++ (`plan_block_loop`) and carried in SLR1's trailing `PLN1` section.
#[derive(Clone, Debug, Default)]
pub struct BlockSimdPlan {
    pub val_tiles: Vec<u32>,
    pub body_vals: HashSet<u32>,
    pub cell_tiles: Vec<i64>,
    pub const_vals: HashMap<u32, f64>,
    pub affine_iv: HashMap<u32, (i32, bool)>,
    pub contig_checks: Vec<(u32, i32, bool)>,
    pub reject_ifs: HashMap<u32, bool>,
    pub target_adds: Vec<(u32, bool)>,
    pub shadow_writes: Vec<ShadowWrite>,
    pub uses_adj: bool,
    pub has_block_callout: bool,
    pub has_indirect_extract: bool,
    pub has_check_index: bool,
    pub has_adj_index: bool,
    pub has_indirect_adj_index: bool,
    pub proven_indirect_adj_idx: HashSet<u32>,
    pub arm_guards: Vec<ArmGuard>,
    pub arm_skips: Vec<ArmSkip>,
    pub has_in_body_throw: bool,
    pub has_cast_to_i32: bool,
}

#[derive(Debug)]
pub struct Module {
    pub entries: [u32; SLR1_ENTRY_COUNT],
    /// The adjoint ranges `[begin, end)` that the Jacobian entry zeroes
    /// before each sweep, when the buffer asks for that entry.
    pub jacobian: Option<Vec<(i64, i64)>>,
    pub off: FrameOffsets,
    pub types: Vec<Ty>,
    pub n_vals: i64,
    pub ops: Vec<Op>,
    pub operands: Vec<u32>,
    pub regions: Vec<Region>,
    pub functions: Vec<Func>,
    pub pool: Vec<f64>,
    pub sites: Vec<Site>,
    pub messages: Vec<Vec<u8>>,
    /// Precomputed 64-lane SIMD plans keyed by `(func_idx, op_idx)`.
    pub block_plans: HashMap<(u32, u32), BlockSimdPlan>,
}

impl Module {
    pub fn input(&self, o: &Op, k: usize) -> u32 {
        self.operands[o.first_in as usize + k]
    }
    pub fn output(&self, o: &Op, k: usize) -> u32 {
        self.operands[o.first_out as usize + k]
    }
    pub fn region_of(&self, o: &Op, k: usize) -> u32 {
        o.first_region + k as u32
    }
    pub fn ty(&self, v: u32) -> &Ty {
        &self.types[v as usize]
    }
}

fn bad<T>(msg: String) -> Result<T, Fail> {
    Err((ERR_BAD_IR, msg))
}

/// `kDotEigen` (packet_unary.hpp): a double dot product as Eigen's dot().
const DOT_EIGEN: u8 = 2;

/// A kernel call whose site takes runtime ranges (KernelSite
/// kDynamicRange): the j-th flagged input takes its bounds from inputs
/// `dyn_extent_in + 2j` and `+ 2j + 1`, scalars that generated code loads
/// as doubles, and the call has one scalar result. The site's `n_in` is
/// that count of inputs. A backward call passes the forward's inputs twice
/// (`kernel_arity`): the originals, then the primal copies that the kernel
/// reads, each with its bounds. Then come the result and its saved value.
fn check_dynamic_range(
    oi: usize,
    o: &Op,
    site: &Site,
    operands: &[u32],
    types: &[Ty],
) -> Result<(), Fail> {
    use crate::slr1_gen::call;
    let fail = |why: &str| -> Result<(), Fail> {
        bad(format!(
            "op {oi} (CallKernel): dynamic-range site {} {why}",
            o.aux
        ))
    };
    let ranges = site.dyn_lengths & 0x3F;
    let e = site.dyn_extent_in;
    if site.dyn_lengths & (1 << 6) != 0 {
        return fail("has a dynamic output");
    }
    if ranges == 0 {
        return fail("flags no range");
    }
    if !(1..=6).contains(&e) || ranges >> e != 0 {
        return fail("flags an input past dyn_extent_in");
    }
    let e = e as usize;
    let n = e + 2 * ranges.count_ones() as usize;
    if n > 6 {
        return fail("has more than six inputs");
    }
    if site.n_in as usize != n {
        return fail("has a site arity that is not dyn_extent_in + 2 * ranges");
    }
    if site.opcode == SITE_RANGED_DOT && site.variant != 0 && site.variant != DOT_EIGEN {
        return fail("is a ranged dot of an unsupported variant");
    }
    // A true scalar: rank 0, not a vector of one element.
    let scalar = |v: u32| {
        types
            .get(v as usize)
            .is_some_and(|t| t.rank == 0 && t.len == 1)
    };
    let operand = |k: usize| operands[o.first_in as usize + k];
    let groups: &[usize] = match o.sub {
        call::FORWARD | call::FORWARD_SAVE_SCRATCH => {
            if o.n_in as usize != n || o.n_out != 1 {
                return fail("is called with the wrong number of inputs");
            }
            if !scalar(operands[o.first_out as usize]) {
                return fail("has a result that is not a scalar");
            }
            &[0]
        }
        call::BACKWARD_POP | call::BACKWARD_READ => {
            if o.law as usize != n || o.n_in as usize != 2 * n + 2 {
                return fail("is called with the wrong number of inputs");
            }
            if !scalar(operand(2 * n)) || !scalar(operand(2 * n + 1)) {
                return fail("has a result that is not a scalar");
            }
            &[0, 1]
        }
        _ => return fail("has an unsupported kernel call"),
    };
    for &g in groups {
        if !(e..n).all(|k| scalar(operand(g * n + k))) {
            return fail("has a bound that is not a scalar");
        }
    }
    Ok(())
}

struct Reader<'a> {
    buf: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize, what: &str) -> Result<&'a [u8], Fail> {
        if self.buf.len() - self.at < n {
            return bad(format!("SLR1 ends inside {what} (at byte {})", self.at));
        }
        let s = &self.buf[self.at..self.at + n];
        self.at += n;
        Ok(s)
    }
    fn u8(&mut self, what: &str) -> Result<u8, Fail> {
        Ok(self.take(1, what)?[0])
    }
    fn u16(&mut self, what: &str) -> Result<u16, Fail> {
        Ok(u16::from_le_bytes(self.take(2, what)?.try_into().unwrap()))
    }
    fn u32(&mut self, what: &str) -> Result<u32, Fail> {
        Ok(u32::from_le_bytes(self.take(4, what)?.try_into().unwrap()))
    }
    fn i32(&mut self, what: &str) -> Result<i32, Fail> {
        Ok(self.u32(what)? as i32)
    }
    fn i64(&mut self, what: &str) -> Result<i64, Fail> {
        Ok(i64::from_le_bytes(self.take(8, what)?.try_into().unwrap()))
    }
    fn f64(&mut self, what: &str) -> Result<f64, Fail> {
        Ok(f64::from_bits(self.i64(what)? as u64))
    }
    /// A count of records of at least `min_bytes` each, checked against the
    /// bytes that remain so that no allocation outgrows the input.
    fn count(&mut self, min_bytes: usize, what: &str) -> Result<usize, Fail> {
        let n = self.u32(what)? as usize;
        let left = self.buf.len() - self.at;
        if n.saturating_mul(min_bytes.max(1)) > left {
            return bad(format!(
                "SLR1 {what} count {n} needs more than the {left} bytes that remain"
            ));
        }
        Ok(n)
    }
    fn u32s(&mut self, what: &str) -> Result<Vec<u32>, Fail> {
        let n = self.count(4, what)?;
        (0..n).map(|_| self.u32(what)).collect()
    }
}

/// Checks that the frame offsets describe a frame that the generated code
/// can address: each field lies inside its struct with room for its width.
fn check_offsets(o: &FrameOffsets) -> Result<(), Fail> {
    let abi = |m: String| -> Result<(), Fail> { Err((ERR_BAD_ABI, m)) };
    let frame: [(&str, u32, u32); 32] = [
        ("vals", o.vals, 8),
        ("n_vals", o.n_vals, 8),
        ("adj", o.adj, 8),
        ("n_adj", o.n_adj, 8),
        ("data", o.data, 8),
        ("pool", o.pool, 8),
        ("tape_f64", o.tape_f64, 8),
        ("tape_f64_top", o.tape_f64_top, 8),
        ("tape_f64_cap", o.tape_f64_cap, 8),
        ("tape_f64_cursor", o.tape_f64_cursor, 8),
        ("tape_bits", o.tape_bits, 8),
        ("tape_bit_top", o.tape_bit_top, 8),
        ("tape_bit_cap", o.tape_bit_cap, 8),
        ("tape_bit_cursor", o.tape_bit_cursor, 8),
        ("tape_trips", o.tape_trips, 8),
        ("tape_trip_top", o.tape_trip_top, 8),
        ("tape_trip_cap", o.tape_trip_cap, 8),
        ("tape_trip_cursor", o.tape_trip_cursor, 8),
        ("ctxs", o.ctxs, 8),
        ("n_ctxs", o.n_ctxs, 8),
        ("fns", o.fns, 8),
        ("site_fns", o.site_fns, 8),
        ("eval_state", o.eval_state, 8),
        ("lp", o.lp, 8),
        ("lp_adj", o.lp_adj, 8),
        ("mode", o.mode, 4),
        ("reverse_ready", o.reverse_ready, 1),
        ("multi_sweep", o.multi_sweep, 1),
        ("states", o.states, 8),
        ("module", o.module, 8),
        ("ctx_bound", o.ctx_bound, 8),
        ("lp_comp", o.lp_comp, 8),
    ];
    for (name, at, width) in frame {
        if at as u64 + width as u64 > o.frame_size as u64 || at % width != 0 {
            return abi(format!(
                "frame offset {name}={at} does not fit a {width}-byte field \
                 in a {}-byte frame",
                o.frame_size
            ));
        }
    }
    if o.desc_size != 16 {
        return abi(format!(
            "desc_size is {}; the generator stores Desc as {{double*, int64_t}}",
            o.desc_size
        ));
    }
    let ctx: [(&str, u32, u32); 16] = [
        ("ctx_in", o.ctx_in, 6 * 16),
        ("ctx_n_in", o.ctx_n_in, 4),
        ("ctx_out", o.ctx_out, 16),
        ("ctx_variant", o.ctx_variant, 1),
        ("ctx_scratch", o.ctx_scratch, 8),
        ("ctx_idata", o.ctx_idata, 8),
        ("ctx_n_idata", o.ctx_n_idata, 8),
        ("ctx_udata", o.ctx_udata, 8),
        ("ctx_eval_state", o.ctx_eval_state, 8),
        ("ctx_state", o.ctx_state, 8),
        ("ctx_out2", o.ctx_out2, 16),
        ("ctx_in_adj", o.ctx_in_adj, 6 * 16),
        ("ctx_out_adj", o.ctx_out_adj, 8),
        ("ctx_out_adj_vec", o.ctx_out_adj_vec, 16),
        ("ctx_out2_adj", o.ctx_out2_adj, 8),
        ("ctx_unit_seed", o.ctx_unit_seed, 1),
    ];
    for (name, at, width) in ctx {
        let align = width.min(8);
        if at as u64 + width as u64 > o.ctx_size as u64 || at % align != 0 {
            return abi(format!(
                "kernel context offset {name}={at} does not fit a {width}-byte \
                 field in a {}-byte KernelCtx",
                o.ctx_size
            ));
        }
    }
    if !o.ctx_size.is_multiple_of(8) {
        return abi(format!("ctx_size {} is not a multiple of 8", o.ctx_size));
    }
    if o.scratch_alignment == 0 || o.scratch_alignment > 4096 {
        return abi(format!(
            "scratch_alignment {} is out of range",
            o.scratch_alignment
        ));
    }
    Ok(())
}

pub fn decode(buf: &[u8]) -> Result<Module, Fail> {
    if buf.len() > MAX_IR_BYTES {
        return Err((
            ERR_TOO_LARGE,
            format!(
                "SLR1 buffer of {} bytes exceeds STANLI_JIT_MAX_IR_BYTES ({MAX_IR_BYTES})",
                buf.len()
            ),
        ));
    }
    let mut r = Reader { buf, at: 0 };
    let abi = |m: String| -> Result<Module, Fail> { Err((ERR_BAD_ABI, m)) };
    let magic = r.u32("the header").map_err(|(_, m)| (ERR_BAD_ABI, m))?;
    if magic != SLR1_MAGIC {
        return abi(format!("bad SLR1 magic 0x{magic:08x}"));
    }
    let version = r.u32("the header").map_err(|(_, m)| (ERR_BAD_ABI, m))?;
    if version != SLR1_VERSION {
        return abi(format!(
            "SLR1 version {version}; this generator reads {SLR1_VERSION}"
        ));
    }
    let abi_version = r.u32("the header").map_err(|(_, m)| (ERR_BAD_ABI, m))?;
    if abi_version != ABI_VERSION {
        return abi(format!(
            "JIT ABI version {abi_version}; this generator implements {ABI_VERSION}"
        ));
    }
    let n_entries = r.u32("the entry count")?;
    if n_entries as usize != SLR1_ENTRY_COUNT {
        return abi(format!(
            "{n_entries} entry points; the ABI has {SLR1_ENTRY_COUNT}"
        ));
    }
    let mut entries = [NONE; SLR1_ENTRY_COUNT];
    for e in entries.iter_mut() {
        *e = r.u32("the entry functions")?;
    }
    let n_words = r.u32("the frame offsets")?;
    if n_words as usize != FRAME_OFFSET_WORDS {
        return abi(format!(
            "{n_words} frame offset words; the ABI has {FRAME_OFFSET_WORDS}"
        ));
    }
    let mut words = [0u32; FRAME_OFFSET_WORDS];
    for w in words.iter_mut() {
        *w = r.u32("the frame offsets")?;
    }
    // SAFETY: FrameOffsets is repr(C) and made of exactly 51 u32s.
    let off: FrameOffsets = unsafe { std::mem::transmute(words) };
    check_offsets(&off)?;

    // Values.
    let n_types = r.count(5 + 16 + 8, "types")?;
    let mut types = Vec::with_capacity(n_types);
    for v in 0..n_types {
        let elem = r.u8("a type")?;
        let rank = r.u8("a type")?;
        let layout = r.u8("a type")?;
        let _flags = r.u8("a type")?;
        let size_class = r.u8("a type")?;
        let mut dims = [0i32; 4];
        for d in dims.iter_mut() {
            *d = r.i32("a type")?;
        }
        let off = r.i64("a type")?;
        if elem > 2 || rank > 4 || layout > 1 || size_class > 2 {
            return bad(format!(
                "value {v}: bad type (elem {elem}, rank {rank}, layout {layout}, \
                 size class {size_class})"
            ));
        }
        let mut len: i64 = 1;
        for &d in &dims[..rank as usize] {
            if d < 0 {
                return bad(format!("value {v}: negative extent {d}"));
            }
            len = len.saturating_mul(d as i64);
        }
        if len > MAX_ELEMS {
            return bad(format!("value {v}: {len} elements is too many"));
        }
        types.push(Ty {
            rank,
            layout,
            dims,
            off,
            len,
        });
    }
    let n_vals = r.i64("n_vals")?;
    if !(0..=MAX_ELEMS).contains(&n_vals) {
        return bad(format!("n_vals {n_vals} is out of range"));
    }
    for (v, t) in types.iter().enumerate() {
        if t.off < 0 || t.off + t.len > n_vals {
            return bad(format!(
                "value {v}: slots [{}, {}) lie outside the {n_vals} value slots",
                t.off,
                t.off + t.len
            ));
        }
    }

    // Ops and operands.
    let n_ops = r.count(28, "ops")?;
    let mut ops = Vec::with_capacity(n_ops);
    for _ in 0..n_ops {
        let kind = r.u16("an op")?;
        let sub = r.u16("an op")?;
        let law = r.u8("an op")?;
        let flags = r.u8("an op")?;
        let n_in = r.u16("an op")?;
        let n_out = r.u16("an op")?;
        let n_regions = r.u16("an op")?;
        let first_in = r.u32("an op")?;
        let first_out = r.u32("an op")?;
        let first_region = r.u32("an op")?;
        let aux = r.u32("an op")?;
        ops.push(Op {
            kind,
            sub,
            law,
            flags,
            n_in,
            n_out,
            n_regions,
            first_in,
            first_out,
            first_region,
            aux,
        });
    }
    let operands = r.u32s("operands")?;
    for (k, &v) in operands.iter().enumerate() {
        if v as usize >= types.len() {
            return bad(format!("operand {k} names value {v} of {}", types.len()));
        }
    }

    let n_regions = r.count(8, "regions")?;
    let mut regions = Vec::with_capacity(n_regions);
    for ri in 0..n_regions {
        let args = r.u32s("region arguments")?;
        let rops = r.u32s("region ops")?;
        if let Some(&a) = args.iter().find(|&&a| a as usize >= types.len()) {
            return bad(format!("region {ri}: argument {a} is not a value"));
        }
        if let Some(&o) = rops.iter().find(|&&o| o as usize >= ops.len()) {
            return bad(format!("region {ri}: op {o} does not exist"));
        }
        regions.push(Region { args, ops: rops });
    }
    for (oi, o) in ops.iter().enumerate() {
        if o.kind >= op::COUNT {
            return bad(format!("op {oi}: unknown kind {}", o.kind));
        }
        if !crate::slr1_gen::CORE_LEGAL[o.kind as usize] {
            return bad(format!(
                "op {oi} ({}): not legal in Core stage",
                op::name(o.kind)
            ));
        }
        if o.kind == op::ADJ_ACCUM && o.sub == crate::slr1_gen::adj::REDUCE_RULE {
            return bad(format!(
                "op {oi} (AdjAccum): ReduceRule is not legal in Core stage"
            ));
        }
        let fits = |first: u32, n: u16, len: usize| first as u64 + n as u64 <= len as u64;
        if !fits(o.first_in, o.n_in, operands.len())
            || !fits(o.first_out, o.n_out, operands.len())
            || !fits(o.first_region, o.n_regions, regions.len())
        {
            return bad(format!(
                "op {oi} ({}): operands or regions out of range",
                op::name(o.kind)
            ));
        }
    }

    // Functions.
    let n_functions = r.count(4 + 2 + 4 + 4 + 8 + 4 + 4, "functions")?;
    let mut functions = Vec::with_capacity(n_functions);
    for fi in 0..n_functions {
        let body = r.u32("a function")?;
        let role = r.u8("a function")?;
        let multi_sweep = r.u8("a function")? != 0;
        let params = r.u32s("function parameters")?;
        // Function::param_active. Activity is settled before AD: an
        // inactive parameter has no adjoint cell in the post-AD module, so
        // generated code needs only the check.
        for k in 0..params.len() {
            let active = r.u8("parameter activity")?;
            if active > 1 {
                return bad(format!(
                    "function {fi}: parameter {k} has activity byte {active}"
                ));
            }
        }
        let results = r.u32s("function results")?;
        let n_adj = r.i64("a function")?;
        let n_cells = r.count(8, "adjoint cells")?;
        let mut adj_cell_offset = Vec::with_capacity(n_cells);
        for _ in 0..n_cells {
            adj_cell_offset.push(r.i64("adjoint cell offsets")?);
        }
        let val_to_adj_cell = r.u32s("the adjoint cell map")?;
        if body as usize >= regions.len() {
            return bad(format!("function {fi}: body region {body} does not exist"));
        }
        if params
            .iter()
            .chain(results.iter())
            .any(|&v| v as usize >= types.len())
        {
            return bad(format!(
                "function {fi}: a parameter or result is not a value"
            ));
        }
        if !(0..=MAX_ELEMS).contains(&n_adj) {
            return bad(format!("function {fi}: n_adj {n_adj} is out of range"));
        }
        functions.push(Func {
            body,
            role,
            multi_sweep,
            params,
            results,
            n_adj,
            adj_cell_offset,
            val_to_adj_cell,
            comp_cell: Vec::new(),
        });
    }
    let mut any_entry = false;
    for (k, &e) in entries.iter().enumerate() {
        if e != NONE {
            if e as usize >= functions.len() {
                return bad(format!(
                    "entry {k} names function {e} of {}",
                    functions.len()
                ));
            }
            any_entry = true;
        }
    }
    if !any_entry {
        return bad("the SLR1 module has no entry function".into());
    }

    let n_pool = r.count(8, "pool constants")?;
    let mut pool = Vec::with_capacity(n_pool);
    for _ in 0..n_pool {
        pool.push(r.f64("the pool")?);
    }

    let n_sites = r.count(2 + 10 + 8 + 8 + 4, "kernel sites")?;
    let mut sites = Vec::with_capacity(n_sites);
    for _ in 0..n_sites {
        let opcode = r.u16("a site")?;
        let variant = r.u8("a site")?;
        let unit_seed = r.u8("a site")?;
        let n_in = r.u8("a site")?;
        let _has_backward = r.u8("a site")?;
        let stateful = r.u8("a site")? != 0;
        let _may_throw = r.u8("a site")?;
        let _in_mask = r.u8("a site")?;
        let _out_mask = r.u8("a site")?;
        let adjoint_mask = r.u8("a site")?;
        let dyn_lengths = r.u8("a site")?;
        let dyn_extent_in = r.u8("a site")? as i8;
        let dyn_capacity = r.i64("a site")?;
        let scratch_len = r.i64("a site")?;
        let n_idata = r.count(4, "site idata")?;
        for _ in 0..n_idata {
            r.i32("site idata")?;
        }
        if !(0..=MAX_ELEMS).contains(&scratch_len) {
            return bad(format!(
                "kernel site scratch_len {scratch_len} is out of range"
            ));
        }
        if dyn_lengths != 0
            && (!(0..6).contains(&dyn_extent_in) || !(0..=MAX_ELEMS).contains(&dyn_capacity))
        {
            return bad(format!(
                "kernel site with dyn_lengths {dyn_lengths:#x} has extent input \
                 {dyn_extent_in} and capacity {dyn_capacity}"
            ));
        }
        if opcode == SITE_RANGED_DOT
            && (dyn_lengths != 0x3 | crate::slr1_gen::DYN_RANGE
                || dyn_extent_in != 2
                || scratch_len != 0
                || stateful
                || unit_seed != 0)
        {
            return bad(format!(
                "a ranged dot site with dyn_lengths {dyn_lengths:#x}, extent input \
                 {dyn_extent_in} and scratch {scratch_len}"
            ));
        }
        sites.push(Site {
            opcode,
            variant,
            unit_seed,
            n_in,
            stateful,
            adjoint_mask,
            dyn_lengths,
            dyn_extent_in,
            dyn_capacity,
            scratch_len,
        });
    }

    for (oi, o) in ops.iter().enumerate() {
        if o.kind != op::CALL_KERNEL {
            continue;
        }
        // A missing site is the lowering's error (`kernel_call`).
        if let Some(site) = sites.get(o.aux as usize) {
            if site.dyn_lengths & crate::slr1_gen::DYN_RANGE != 0 {
                check_dynamic_range(oi, o, site, &operands, &types)?;
            }
        }
    }

    let n_messages = r.count(4, "messages")?;
    let mut messages = Vec::with_capacity(n_messages);
    for _ in 0..n_messages {
        let len = r.count(1, "a message")?;
        messages.push(r.take(len, "a message")?.to_vec());
    }
    // The templates render in the runtime (FN_MESSAGE_SPEC); the decoder
    // checks their structure only.
    for _ in 0..n_messages {
        let _error = r.u8("a message template")?;
        let n_chunks = r.count(4, "template chunks")?;
        for _ in 0..n_chunks {
            let len = r.count(1, "a template chunk")?;
            r.take(len, "a template chunk")?;
        }
        let n_shapes = r.count(5, "template shapes")?;
        for _ in 0..n_shapes {
            let _flags = r.u8("a template shape")?;
            let n_dims = r.count(8, "template shape dims")?;
            for _ in 0..n_dims {
                r.i64("template shape dims")?;
            }
        }
        let _tuple = r.u8("a message template")?;
    }
    let wants_jacobian = r.u8("the Jacobian request")?;
    let n_zero = r.count(16, "Jacobian zero ranges")?;
    let mut zero = Vec::with_capacity(n_zero);
    for _ in 0..n_zero {
        zero.push((r.i64("a zero range")?, r.i64("a zero range")?));
    }
    let jacobian = match wants_jacobian {
        0 if n_zero == 0 => None,
        0 => return bad(format!("{n_zero} zero ranges without a Jacobian request")),
        1 => {
            let (fwd, bwd) = (entries[0], entries[1]);
            if fwd == NONE || bwd == NONE || !functions[bwd as usize].multi_sweep {
                return bad(
                    "the Jacobian entry needs a multi-sweep pair in entries 0 and 1".into(),
                );
            }
            let n_adj = functions[bwd as usize].n_adj;
            let mut end = 0;
            for &(b, e) in &zero {
                if b < end || e <= b || e > n_adj {
                    return bad(format!(
                        "Jacobian zero range [{b}, {e}) is not sorted, disjoint and within {n_adj} adjoint cells"
                    ));
                }
                end = e;
            }
            Some(zero)
        }
        _ => return bad(format!("Jacobian request byte {wants_jacobian}")),
    };
    for (fi, f) in functions.iter_mut().enumerate() {
        let n = r.count(4, "compensation cells")?;
        if n != 0 && n != f.adj_cell_offset.len() {
            return bad(format!(
                "function {fi}: {n} compensation entries for {} cells",
                f.adj_cell_offset.len()
            ));
        }
        for _ in 0..n {
            let c = r.u32("a compensation cell")?;
            if c != NONE && c as usize >= f.adj_cell_offset.len() {
                return bad(format!(
                    "function {fi}: compensation cell {c} does not exist"
                ));
            }
            f.comp_cell.push(c);
        }
    }
    // Optional trailing PLN1 section: precomputed 64-lane SIMD BlockLoopPlans.
    let mut block_plans: HashMap<(u32, u32), BlockSimdPlan> = HashMap::new();
    if buf.len() - r.at >= 4 && buf[r.at..r.at + 4] == BLOCK_PLAN_MAGIC.to_le_bytes() {
        r.at += 4;
        let n_plans = r.count(9, "block loop plans")?;
        for _ in 0..n_plans {
            let fn_idx = r.u32("block plan fn_idx")?;
            let op_idx = r.u32("block plan op_idx")?;
            if fn_idx as usize >= functions.len() {
                return bad(format!(
                    "block plan fn_idx {fn_idx} out of range ({})",
                    functions.len()
                ));
            }
            if op_idx as usize >= ops.len() {
                return bad(format!(
                    "block plan op_idx {op_idx} out of range ({})",
                    ops.len()
                ));
            }
            let loop_op = ops[op_idx as usize];
            if loop_op.kind != crate::slr1_gen::op::FOR
                || (loop_op.law & crate::slr1_gen::FOR_BLOCK) == 0
                || (loop_op.law & (crate::slr1_gen::FOR_REVERSE | crate::slr1_gen::LOOP_PUSH_TRIP))
                    != 0
                || loop_op.n_out != 0
                || loop_op.n_regions != 1
            {
                return bad(format!(
                    "block plan op_idx {op_idx} is not an eligible forward FOR_BLOCK op"
                ));
            }
            if block_plans.contains_key(&(fn_idx, op_idx)) {
                return bad(format!(
                    "duplicate block plan for (fn_idx={fn_idx}, op_idx={op_idx})"
                ));
            }
            let flags = r.u8("block plan flags")?;
            let check_val = |v: u32, what: &str| -> Result<(), Fail> {
                if v as usize >= types.len() {
                    return bad(format!("block plan {what} value {v} out of range"));
                }
                Ok(())
            };
            let check_op = |oi: u32, what: &str| -> Result<(), Fail> {
                if oi as usize >= ops.len() {
                    return bad(format!("block plan {what} op {oi} out of range"));
                }
                Ok(())
            };
            let n_adj = functions[fn_idx as usize].n_adj;
            let check_adj = |off: i64, what: &str| -> Result<(), Fail> {
                if off < 0 || off >= n_adj {
                    return bad(format!(
                        "block plan {what} adj offset {off} out of range (n_adj={n_adj})"
                    ));
                }
                Ok(())
            };
            let val_tiles = r.u32s("block plan val_tiles")?;
            for &v in &val_tiles {
                check_val(v, "val_tiles")?;
            }
            let body_vals_vec = r.u32s("block plan body_vals")?;
            let mut body_vals = HashSet::with_capacity(body_vals_vec.len());
            for v in body_vals_vec {
                check_val(v, "body_vals")?;
                body_vals.insert(v);
            }
            let n_cell_tiles = r.count(8, "block plan cell_tiles")?;
            let mut cell_tiles = Vec::with_capacity(n_cell_tiles);
            for _ in 0..n_cell_tiles {
                let off = r.i64("block plan cell_tile")?;
                check_adj(off, "cell_tiles")?;
                cell_tiles.push(off);
            }
            let n_const_vals = r.count(12, "block plan const_vals")?;
            let mut const_vals = HashMap::with_capacity(n_const_vals);
            for _ in 0..n_const_vals {
                let v = r.u32("block plan const val")?;
                let c = r.f64("block plan const value")?;
                check_val(v, "const_vals")?;
                if const_vals.insert(v, c).is_some() {
                    return bad(format!("duplicate block plan const_vals key {v}"));
                }
            }
            let n_affine = r.count(9, "block plan affine_iv")?;
            let mut affine_iv = HashMap::with_capacity(n_affine);
            for _ in 0..n_affine {
                let v = r.u32("block plan affine val")?;
                let off = r.i32("block plan affine off")?;
                let wrapped = r.u8("block plan affine wrapped")? != 0;
                check_val(v, "affine_iv")?;
                if affine_iv.insert(v, (off, wrapped)).is_some() {
                    return bad(format!("duplicate block plan affine_iv key {v}"));
                }
            }
            let n_contig = r.count(9, "block plan contig_checks")?;
            let mut contig_checks = Vec::with_capacity(n_contig);
            for _ in 0..n_contig {
                let base = r.u32("block plan contig base")?;
                let off = r.i32("block plan contig off")?;
                let wrapped = r.u8("block plan contig wrapped")? != 0;
                check_val(base, "contig_checks")?;
                contig_checks.push((base, off, wrapped));
            }
            let n_reject = r.count(5, "block plan reject_ifs")?;
            let mut reject_ifs = HashMap::with_capacity(n_reject);
            for _ in 0..n_reject {
                let roi = r.u32("block plan reject op")?;
                let on_true = r.u8("block plan reject dir")? != 0;
                check_op(roi, "reject_ifs")?;
                if reject_ifs.insert(roi, on_true).is_some() {
                    return bad(format!("duplicate block plan reject_ifs key {roi}"));
                }
            }
            let n_tadds = r.count(5, "block plan target_adds")?;
            let mut target_adds = Vec::with_capacity(n_tadds);
            for _ in 0..n_tadds {
                let v = r.u32("block plan target_add val")?;
                let comp = r.u8("block plan target_add comp")? != 0;
                check_val(v, "target_adds")?;
                target_adds.push((v, comp));
            }
            let n_shadows = r.count(18, "block plan shadow_writes")?;
            let mut shadow_writes = Vec::with_capacity(n_shadows);
            for _ in 0..n_shadows {
                let soi = r.u32("block plan shadow op")?;
                let occ = r.u8("block plan shadow occ")?;
                if occ >= 3 {
                    return bad(format!("block plan shadow occ {occ} out of range"));
                }
                let dst = r.u32("block plan shadow dst")?;
                let adj_off = r.i64("block plan shadow adj_off")?;
                let compensated = r.u8("block plan shadow comp")? != 0;
                check_op(soi, "shadow_writes")?;
                check_val(dst, "shadow_writes")?;
                check_adj(adj_off, "shadow_writes")?;
                shadow_writes.push(ShadowWrite {
                    op_idx: soi,
                    occ,
                    dst,
                    adj_off,
                    compensated,
                });
            }
            let proven_vec = r.u32s("block plan proven_indirect_adj_idx")?;
            let mut proven_indirect_adj_idx = HashSet::with_capacity(proven_vec.len());
            for poi in proven_vec {
                check_op(poi, "proven_indirect_adj_idx")?;
                proven_indirect_adj_idx.insert(poi);
            }
            let n_guards = r.count(9, "block plan arm_guards")?;
            if n_guards > 16 {
                return bad(format!("block plan has {n_guards} arm guards (max 16)"));
            }
            let mut arm_guards = Vec::with_capacity(n_guards);
            for _ in 0..n_guards {
                let cond = r.u32("block plan arm guard cond")?;
                let when_true = r.u8("block plan arm guard when_true")? != 0;
                let finite = r.u32s("block plan arm guard finite")?;
                check_val(cond, "arm_guards")?;
                for &fv in &finite {
                    check_val(fv, "arm_guards.finite")?;
                }
                arm_guards.push(ArmGuard {
                    cond,
                    when_true,
                    finite,
                });
            }
            let n_skips = r.count(33, "block plan arm_skips")?;
            let mut arm_skips = Vec::with_capacity(n_skips);
            for _ in 0..n_skips {
                let soi = r.u32("block plan arm skip op")?;
                let guard = r.u32("block plan arm skip guard")?;
                let fill_mask = r.u8("block plan arm skip fill_mask")?;
                let fill = [
                    r.f64("block plan arm skip fill0")?,
                    r.f64("block plan arm skip fill1")?,
                    r.f64("block plan arm skip fill2")?,
                ];
                check_op(soi, "arm_skips")?;
                if (guard as usize) >= arm_guards.len() {
                    return bad(format!("block plan arm skip guard {guard} out of range"));
                }
                arm_skips.push(ArmSkip {
                    op_idx: soi,
                    guard,
                    fill_mask,
                    fill,
                });
            }
            block_plans.insert(
                (fn_idx, op_idx),
                BlockSimdPlan {
                    val_tiles,
                    body_vals,
                    cell_tiles,
                    const_vals,
                    affine_iv,
                    contig_checks,
                    reject_ifs,
                    target_adds,
                    shadow_writes,
                    uses_adj: (flags & (1 << 0)) != 0,
                    has_block_callout: (flags & (1 << 1)) != 0,
                    has_indirect_extract: (flags & (1 << 2)) != 0,
                    has_check_index: (flags & (1 << 3)) != 0,
                    has_adj_index: (flags & (1 << 4)) != 0,
                    has_indirect_adj_index: (flags & (1 << 5)) != 0,
                    proven_indirect_adj_idx,
                    arm_guards,
                    arm_skips,
                    has_in_body_throw: (flags & (1 << 6)) != 0,
                    has_cast_to_i32: (flags & (1 << 7)) != 0,
                },
            );
        }
    }
    if r.at != buf.len() {
        return bad(format!(
            "{} trailing bytes after the SLR1 module",
            buf.len() - r.at
        ));
    }
    Ok(Module {
        entries,
        jacobian,
        off,
        types,
        n_vals,
        ops,
        operands,
        regions,
        functions,
        pool,
        sites,
        messages,
        block_plans,
    })
}
