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

use crate::header::define;
use crate::{ERR_BAD_ABI, ERR_BAD_IR, ERR_TOO_LARGE};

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
pub const MAX_IR_BYTES: usize = define("STANLI_JIT_MAX_IR_BYTES") as usize;
pub const NONE: u32 = u32::MAX;

/// Largest element count of one value, and largest `n_vals`. A value slot
/// is a double, so this is 16 GiB of values: far beyond any real model, and
/// small enough that byte offsets never overflow an i64.
const MAX_ELEMS: i64 = 1 << 31;

// OpKind, in the order of stanlir.hpp.
pub mod op {
    pub const CONST: u16 = 0;
    pub const ARG: u16 = 1;
    pub const UNARY: u16 = 2;
    pub const BINARY: u16 = 3;
    pub const TERNARY: u16 = 4;
    pub const CMP: u16 = 5;
    pub const SELECT: u16 = 6;
    pub const CAST: u16 = 7;
    pub const EXTRACT: u16 = 8;
    pub const INSERT: u16 = 9;
    pub const GATHER: u16 = 10;
    pub const SCATTER_ADD: u16 = 11;
    pub const BROADCAST: u16 = 12;
    pub const RESHAPE: u16 = 13;
    pub const CONCAT: u16 = 14;
    pub const REDUCE: u16 = 15;
    pub const CALL_KERNEL: u16 = 16;
    pub const FOR: u16 = 17;
    pub const WHILE: u16 = 18;
    pub const IF: u16 = 19;
    pub const YIELD: u16 = 20;
    pub const TARGET_ADD: u16 = 21;
    pub const REJECT: u16 = 22;
    pub const FATAL_ERROR: u16 = 23;
    pub const PRINT: u16 = 24;
    pub const RNG: u16 = 25;
    pub const TAPE_PUSH_F64: u16 = 26;
    pub const TAPE_POP_F64: u16 = 27;
    pub const TAPE_PUSH_BIT: u16 = 28;
    pub const TAPE_POP_BIT: u16 = 29;
    pub const TAPE_PUSH_TRIP: u16 = 30;
    pub const TAPE_POP_TRIP: u16 = 31;
    pub const TAPE_READ_F64: u16 = 32;
    pub const TAPE_READ_BIT: u16 = 33;
    pub const TAPE_READ_TRIP: u16 = 34;
    pub const ADJ_ACCUM: u16 = 35;
    pub const ADJ_ZERO: u16 = 36;
    pub const ADJ_READ: u16 = 37;
    pub const COPY: u16 = 38;
    pub const CHECK_INDEX: u16 = 39;
    pub const DOT_RUN: u16 = 40;
    pub const COUNT: u16 = 41;

    pub fn name(kind: u16) -> &'static str {
        const NAMES: [&str; COUNT as usize] = [
            "Const",
            "Arg",
            "Unary",
            "Binary",
            "Ternary",
            "Cmp",
            "Select",
            "Cast",
            "Extract",
            "Insert",
            "Gather",
            "ScatterAdd",
            "Broadcast",
            "Reshape",
            "Concat",
            "Reduce",
            "CallKernel",
            "For",
            "While",
            "If",
            "Yield",
            "TargetAdd",
            "Reject",
            "FatalError",
            "Print",
            "Rng",
            "TapePushF64",
            "TapePopF64",
            "TapePushBit",
            "TapePopBit",
            "TapePushTrip",
            "TapePopTrip",
            "TapeReadF64",
            "TapeReadBit",
            "TapeReadTrip",
            "AdjAccum",
            "AdjZero",
            "AdjRead",
            "Copy",
            "CheckIndex",
            "DotRun",
        ];
        NAMES.get(kind as usize).copied().unwrap_or("?")
    }
}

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

#[derive(Debug, Default)]
pub struct Func {
    pub body: u32,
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
        let _role = r.u8("a function")?;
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
        let _n_in = r.u8("a site")?;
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
        sites.push(Site {
            opcode,
            variant,
            unit_seed,
            stateful,
            adjoint_mask,
            dyn_lengths,
            dyn_extent_in,
            dyn_capacity,
            scratch_len,
        });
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
    })
}
