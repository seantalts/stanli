//! Lowering of post-AD StanLIR functions to Cranelift, and compilation to
//! one position-independent code buffer with no relocations.
//!
//! The semantics are those of `Exec` in runtime/src/stanlir_interp.cpp, op
//! by op. Every value lives in `IrFrame::vals` at its `val_offset`, as in
//! the interpreter: Bwd reads what Fwd wrote, kernels get pointers into the
//! slots, and an in-place Insert shares its input's storage. Generated code
//! rounds every operation as the interpreter does: no fused multiply-add
//! (except the explicit Fma op on aarch64, which std::fma computes
//! exactly), no reassociation, and libm functions through the frame's
//! callout table.
//!
//! Inside loops, scalar slots and adjoint cells live in Cranelift variables
//! (`Promo`), integer values keep native shadows that remove conversions
//! and bounds checks where a range proves them (`Lower::marks`), the f64
//! tape fields live in variables, and counted loops keep a single body
//! (`Lower::counted_loop`) that flushes dirty promoted slots once on the
//! `trip > 0` exit block and runs only the taken arm of a Select
//! (`Lower::lazy_plan`). On
//! success, `vals`, `adj`, `lp` and the tape hold exactly what the
//! interpreter leaves; a failing call leaves promoted slots stale.
//!
//! An interpreter `throw` becomes one of two things. One that depends only
//! on the module (an arity or size mismatch) rejects the compile with
//! STANLI_JIT_ERR_BAD_IR, so the runtime keeps the interpreter. One that
//! depends on values calls the callout that stores the same exception
//! (FN_REJECT for std::domain_error, FN_INDEX_ERR, FN_DIV_ZERO,
//! FN_CHECK_INDEX, FN_MESSAGE_SPEC) and returns STANLI_JIT_ERR_RUNTIME.
//!
//! Ops whose bits come from Stan Math or a graph table row (inv_logit,
//! log1m, log_sum_exp, the table unaries, and the pullbacks that M1 moved
//! to table rows) call the interpreter's own function through
//! FN_UNARY_VALUE, FN_BINARY_VALUE and their pullbacks, so the two paths
//! cannot drift apart; a value callout
//! that throws stores the exception and returns 1. Internal invariant failures that the interpreter
//! raises as std::logic_error at run time (tape underflow, no data bound)
//! use FN_REJECT with the same text, so their exception type differs; they
//! cannot happen for IR that build_reverse_ad produced.

use crate::slr1::{
    op, Fail, FrameOffsets, Module, Op, ENTRY_COUNT, ENTRY_JACOBIAN, NONE, SITE_DIRECT_COMP,
    SITE_LOOP_BOUNDS, SITE_NOEXCEPT, SITE_RANGED_DOT, SITE_TABLE_READ, SLR1_ENTRY_COUNT,
};
use crate::slr1_gen::{
    adj, bin, block_callout, call, cast, cmp, special, ternary, un, ADJ_ZERO_PREFIX,
    CTX_ADJ_OVERWRITE, CTX_UNIT_SEED, DESCENDING, DIV_SAFE_GROUPING, DYN_FORWARD, DYN_RANGE,
    FMA_CONTRACTED, FMA_NEG_ADDEND, FMA_NEG_PRODUCT, FOR_BLOCK, FOR_CHUNK_REDUCE, FOR_REVERSE,
    GATHER_RUN, IF_PUSH_BIT, INSERT_RUN, INSERT_SAVE_OLD, K_COMPENSATED, LOG1P_CHECKED,
    LOOP_PUSH_TRIP, OP_FLAG_ADJ_OVERWRITE, OP_FLAG_EFFECT, OP_FLAG_MAY_THROW, RULE_NEG_ADDEND,
    RULE_NEG_PRODUCT,
};
use crate::x86_simd::kernel::Abi;
use crate::{fns, Options, ERR_BAD_IR, ERR_INTERNAL, ERR_RELOC, ERR_TOO_LARGE, ERR_UNSUPPORTED};
use crate::{FLAG_VERIFY_IR, NO_ENTRY};
use cranelift_codegen::control::ControlPlane;
use cranelift_codegen::ir::condcodes::{FloatCC, IntCC};
use cranelift_codegen::ir::immediates::Ieee64;
use cranelift_codegen::ir::{
    types, AbiParam, Block, Function, Inst, InstBuilder, InstructionData, MemFlagsData, Opcode,
    SigRef, Signature, StackSlotData, StackSlotKind, Type, UserFuncName, Value, ValueDef,
};
use cranelift_codegen::isa::{CallConv, OwnedTargetIsa};
use cranelift_codegen::settings::{self, Configurable};
use cranelift_codegen::Context;
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext, Variable};
use std::cell::RefCell;

mod ad;
mod avx_block;
mod block_simd;
mod callouts;
mod ops;
/// rustc's Fx hash: one rotate, xor and multiply per word. The lowering's
/// maps are keyed by value, op and slot numbers of one module, so they need
/// neither SipHash's resistance to chosen keys nor its cost, which was the
/// largest part of compiling a big module. The seed is fixed, so iteration
/// orders no longer change from run to run.
#[derive(Default, Clone, Copy)]
struct FxHasher {
    hash: u64,
}

impl FxHasher {
    #[inline]
    fn add(&mut self, word: u64) {
        self.hash = (self.hash.rotate_left(5) ^ word).wrapping_mul(0x51_7c_c1_b7_27_22_0a_95);
    }
}

impl std::hash::Hasher for FxHasher {
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        // The keys are integers, which take the word methods below.
        for &b in bytes {
            self.add(b as u64);
        }
    }
    #[inline]
    fn write_u8(&mut self, i: u8) {
        self.add(i as u64);
    }
    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.add(i as u64);
    }
    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.add(i);
    }
    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.add(i as u64);
    }
    #[inline]
    fn finish(&self) -> u64 {
        self.hash
    }
}

type FxBuild = std::hash::BuildHasherDefault<FxHasher>;
type HashMap<K, V> = std::collections::HashMap<K, V, FxBuild>;
type HashSet<K> = std::collections::HashSet<K, FxBuild>;

const PTR: Type = types::I64;
const F64: Type = types::F64;
const F64X2: Type = types::F64X2;
const I64: Type = types::I64;
const I32: Type = types::I32;

/// Long copies move this many elements per loop iteration.
const COPY_CHUNK: i64 = 8;
/// Unpromoted moves of at least this many elements call the bulk callouts
/// (fns::BULK_*), whose compiled loops are faster than generated ones.
const BULK_MIN: i64 = 16;
/// Containers up to this many elements are unrolled; longer ones loop.
const UNROLL: i64 = 4;
/// A For loop with constant bounds is unrolled when it runs at most this
/// many times and the copies hold fewer than `UNROLL_OPS` ops.
const UNROLL_TRIPS: i128 = 8;
const UNROLL_OPS: usize = 64;
/// A function of more Cranelift instructions than this is split into
/// chunks (see `compile`). Compiling one takes roughly 1.5 KB per
/// instruction at its peak, and register allocation grows faster than the
/// function.
const CHUNK_INSTS: usize = 2048;
/// Estimated Cranelift instruction overhead for a chunk's prologue/epilogue.
const CHUNK_OVERHEAD: usize = 32;
/// Estimated Cranelift instructions emitted in a parent region per `call_chunk`.
const CHUNK_CALL_INSTS: usize = 8;
/// A loop or a function body of fewer weighted ops than this is never split
/// into chunks (`SlotFacts::whole_loop`, `whole_body`), so it calls no chunk
/// on any trip and its scalars stay in variables throughout. Larger
/// ones are split by Cranelift instruction count alone, and each chunk keeps
/// its own scalars in variables (see `Promo`). On the corpus, splitting
/// nothing gave 13 MB of code and a 3.7 s compile for one model.
const WHOLE_OPS: usize = 1024;
/// Joint `FwdBwd` functions hold both forward and reverse sweeps in one body,
/// including inlined stdlib density block loops.
const WHOLE_OPS_FWDBWD: usize = 3072;
/// Constants up to this many elements become immediates; longer ones are
/// copied from `IrFrame::pool`.
const CONST_IMMEDIATE: i64 = 16;
/// Entry points start on this alignment in the code buffer.
const ENTRY_ALIGN: usize = 16;
/// Deepest region nesting that the recursive lowering accepts.
const MAX_DEPTH: u32 = 200;
/// Most kernel calls (`CALL_KERNEL` and `RNG` ops) that the entry
/// functions may hold outside loops. A module past this is a long unrolled
/// sequence of kernel calls: compiling it costs seconds and tens of MB of
/// code, and each call site then runs once per evaluation, so the compiled
/// code saves little over the interpreter and can be slower once it misses
/// the instruction cache. On an Apple M2 Ultra, 4,169 and 6,225 such sites
/// compiled in 2.6 s and 1.2 s and ran gradients 4.5 and 2.0 times as fast
/// as the interpreter; 60,518 sites took 16 s, gave 33 MB of code and ran
/// 1.3 times slower. Loop bodies do not count, so modules with loops still
/// compile however many iterations they run.
pub(crate) const MAX_STRAIGHT_KERNEL_CALLS: usize = 16384;
/// Largest stack buffer (bytes) for a message text or a parallel assignment.
const MAX_STACK_BUF: i64 = 1 << 20;
/// Largest stack buffer (bytes) for `message_op` operand pointer/length/scalar
/// arrays per function or chunk (keeps native thread stack usage bounded).
const MAX_MSG_ARGS_STACK_BUF: i64 = 64 << 10;

/// Creates an explicit stack slot of at least `bytes` bytes. Every explicit
/// slot is a multiple of 16 bytes at a 16-byte boundary, so the explicit area
/// ends on 16 bytes. Cranelift 0.138 starts the spill area right after it,
/// rounded only to 8 bytes, and regalloc2 aligns each 16-byte float or vector
/// spill relative to the start of that area. When the explicit area ended at
/// 8 mod 16, every q-register spill sat at 8 mod 16: one in four crossed a
/// 64-byte line, and at one stack position per page a spill crossed the page
/// boundary. On Apple M-series (16 KB pages) a loop-carried spill across that
/// boundary made a whole gradient up to 7x slower, depending only on how many
/// bytes of environment and argv the process started with.
#[allow(clippy::disallowed_methods)]
fn stack_slot(b: &mut FunctionBuilder<'_>, bytes: u32) -> cranelift_codegen::ir::StackSlot {
    b.create_sized_stack_slot(StackSlotData::new(
        StackSlotKind::ExplicitSlot,
        bytes.next_multiple_of(16),
        4,
    ))
}
/// Largest code buffer that a compile may return.
const MAX_CODE: usize = 256 << 20;

const TERNARY_FMA: u16 = ternary::FMA;
const TERNARY_LOG_MIX: u16 = ternary::LOG_MIX;
const SPECIAL_LOG_MIX: i64 = special::LOG_MIX as i64;
const CAST_TO_F64: u16 = cast::TO_F64;
const CAST_TO_I32: u16 = cast::TO_I32;
const CAST_TO_I1: u16 = cast::TO_I1;
const CALL_FORWARD: u16 = call::FORWARD;
const CALL_FORWARD_SAVE_SCRATCH: u16 = call::FORWARD_SAVE_SCRATCH;
const CALL_BACKWARD_POP: u16 = call::BACKWARD_POP;
const CALL_BACKWARD_READ: u16 = call::BACKWARD_READ;
const CALL_DENSITY_BACKWARD_POP: u16 = call::DENSITY_BACKWARD_POP;
const CALL_DENSITY_BACKWARD_READ: u16 = call::DENSITY_BACKWARD_READ;

/// A density's summed pullback (KernelCall::DensityBackwardPop and
/// DensityBackwardRead), which `density_backward` computes inline: it
/// reads the scratch and the adjoint cells and calls nothing.
fn density_pullback(o: &Op) -> bool {
    o.kind == op::CALL_KERNEL
        && (o.sub == CALL_DENSITY_BACKWARD_POP || o.sub == CALL_DENSITY_BACKWARD_READ)
}

fn bad<T>(oi: u32, o: &Op, msg: impl std::fmt::Display) -> Result<T, Fail> {
    Err((ERR_BAD_IR, format!("op {oi} ({}): {msg}", op::name(o.kind))))
}

fn unsupported<T>(oi: u32, o: &Op, msg: impl std::fmt::Display) -> Result<T, Fail> {
    Err((
        ERR_UNSUPPORTED,
        format!("op {oi} ({}): {msg}", op::name(o.kind)),
    ))
}

pub struct Compiled {
    pub code: Vec<u8>,
    pub entry_offset: [u64; ENTRY_COUNT],
    /// Each placed function: offset, length and a name for profilers
    /// (`perf_map`).
    pub symbols: Vec<(u64, u64, String)>,
}

/// The role of an entry slot, in symbol names.
const ENTRY_NAMES: [&str; ENTRY_COUNT] = ["fwd", "bwd", "write_array", "jvp", "jacobian"];

// ---- ISA -------------------------------------------------------------------

struct Target {
    isa: OwnedTargetIsa,
    /// floor/ceil/trunc use the native instruction; otherwise the callout.
    native_round: bool,
    /// The Fma op has a native, exactly rounded instruction.
    native_fma: bool,
    /// Enable opt-level > 0 lowering optimizations (lazy Selects, block SIMD).
    opt: bool,
    /// Block lane code may call AVX kernels in this ABI (`avx_block.rs`):
    /// set when the CPU has AVX2 and FMA.
    avx: Option<Abi>,
}

/// The ISA for `opt`.
fn make_isa(opt: &Options) -> Result<Target, Fail> {
    let cg = |e: String| (ERR_INTERNAL, e);
    let mut fb = settings::builder();
    let level = match opt.opt_level {
        0 => "none",
        1 => "speed",
        _ => "speed_and_size",
    };
    let verify = if opt.flags & FLAG_VERIFY_IR != 0 {
        "true"
    } else {
        "false"
    };
    for (name, value) in [
        ("opt_level", level),
        ("is_pic", "true"),
        ("enable_verifier", verify),
        // Generated frames are never unwound: callouts catch exceptions.
        ("unwind_info", "false"),
        ("preserve_frame_pointers", "true"),
        // Probe large frames inline: an outline probe is a libcall, which
        // would be a relocation.
        ("enable_probestack", "true"),
        ("probestack_strategy", "inline"),
    ] {
        fb.set(name, value)
            .map_err(|e| cg(format!("setting {name}={value}: {e}")))?;
    }
    let flags = settings::Flags::new(fb);
    let triple = target_lexicon::Triple::host();
    #[allow(unused_mut)] // mutated only on x86_64
    let mut ib = cranelift_codegen::isa::lookup(triple.clone())
        .map_err(|e| cg(format!("no Cranelift backend for {triple}: {e}")))?;
    let (native_round, native_fma) = {
        #[cfg(target_arch = "x86_64")]
        {
            // The baseline is SSE2. Enable SSE3-4.2 only when this CPU has
            // them. FMA (with the AVX encoding it needs) is on when the CPU has
            // it, for contracted multiply-adds; other code never uses AVX.
            let has = [
                ("has_sse3", std::is_x86_feature_detected!("sse3")),
                ("has_ssse3", std::is_x86_feature_detected!("ssse3")),
                ("has_sse41", std::is_x86_feature_detected!("sse4.1")),
                ("has_sse42", std::is_x86_feature_detected!("sse4.2")),
            ];
            for (name, on) in has {
                ib.set(name, if on { "true" } else { "false" })
                    .map_err(|e| cg(format!("setting {name}: {e}")))?;
            }
            let fma = std::is_x86_feature_detected!("fma") && std::is_x86_feature_detected!("avx");
            for (name, on) in [("has_avx", fma), ("has_avx2", false), ("has_fma", fma)] {
                ib.set(name, if on { "true" } else { "false" })
                    .map_err(|e| cg(format!("setting {name}: {e}")))?;
            }
            // Without SSE4.1, Cranelift lowers rounding to a libcall.
            (has[2].1, fma)
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            (true, cfg!(target_arch = "aarch64"))
        }
    };
    let isa = ib
        .finish(flags)
        .map_err(|e| cg(format!("building the ISA: {e}")))?;
    let avx = crate::x86_simd::host_supports().then(|| match isa.default_call_conv() {
        CallConv::WindowsFastcall => Abi::Win64,
        _ => Abi::SysV,
    });
    Ok(Target {
        isa,
        native_round,
        native_fma,
        opt: opt.opt_level > 0,
        avx,
    })
}

// ---- driver ----------------------------------------------------------------

/// Ops `[start, end)` of a region, compiled as a function of their own at
/// `offset` in the code buffer.
#[derive(Clone, Copy)]
struct Chunk {
    start: usize,
    end: usize,
    offset: u64,
}
/// The chunks of the regions that `Planner` split (see `compile`).
#[derive(Default)]
struct Chunks {
    /// Each split region's chunks, in op order.
    at: HashMap<u32, Vec<Chunk>>,
    /// Regions whose lowering calls a chunk: the split ones, and those that
    /// nest one in a region that runs inline. Code that calls no chunk keeps
    /// its promoted scalars in variables (see `Promo`).
    calls: HashSet<u32>,
}

impl Chunks {
    /// Whether lowering op `o` calls a chunk.
    fn called_by(&self, m: &Module, o: &Op) -> bool {
        (0..o.n_regions as usize).any(|k| self.calls.contains(&m.region_of(o, k)))
    }
}

/// What a generated function runs: a whole Stan function, or ops
/// `[start, end)` of a region.
#[derive(Clone, Copy)]
enum FnBody {
    Whole,
    Range(u32, usize, usize),
}

/// Validates, lowers and compiles every present entry function.
///
/// Cranelift's memory and time grow faster than the size of a function
/// (register allocation keeps liveness per block and value), so a region
/// whose code exceeds `CHUNK_INSTS` Cranelift instructions (a function
/// body, a loop body or an If arm, with what it nests) is split at op
/// boundaries into chunks of at most that many where it can be, each
/// compiled as a function `(frame, code_base) -> status` of its own,
/// innermost regions first. The parent calls a chunk at `code_base +
/// offset`, so the code still needs no relocation. Promoted scalars live in
/// variables only in code that calls no chunk (see `Promo`), so a chunk
/// starts and ends with memory as the interpreter leaves it; around a call
/// the parent stores and reloads its tape variables and forgets its integer
/// shadow facts. A single op larger than the budget becomes a chunk alone.
pub fn compile(m: &Module, opt: &Options) -> Result<Compiled, Fail> {
    let target = make_isa(opt)?;
    compile_with_target(m, target)
}

#[cfg(test)]
pub(crate) fn compile_with_native_fma(
    m: &Module,
    opt: &Options,
    native_fma: bool,
) -> Result<Compiled, Fail> {
    let mut target = make_isa(opt)?;
    target.native_fma = native_fma;
    compile_with_target(m, target)
}

/// Compiles with AVX block kernels off, or on where the CPU has them.
#[cfg(test)]
pub(crate) fn compile_with_avx(m: &Module, opt: &Options, on: bool) -> Result<Compiled, Fail> {
    let mut target = make_isa(opt)?;
    if !on {
        target.avx = None;
    }
    compile_with_target(m, target)
}

fn compile_with_target(m: &Module, target: Target) -> Result<Compiled, Fail> {
    let code = RefCell::new(Pieces::default());
    let mut entry_offset = [NO_ENTRY; ENTRY_COUNT];
    let mut chunks = Chunks::default();
    let facts = slot_facts(m);
    let vals = multi_vals(m);
    let straight = straight_kernel_calls(m);
    if straight > MAX_STRAIGHT_KERNEL_CALLS {
        return Err((
            ERR_TOO_LARGE,
            format!("{straight} kernel calls outside loops exceed {MAX_STRAIGHT_KERNEL_CALLS}"),
        ));
    }
    for k in 0..SLR1_ENTRY_COUNT {
        let fi = m.entries[k];
        if fi == NONE {
            continue;
        }
        if let Some(j) = (0..k).find(|&j| m.entries[j] == fi) {
            entry_offset[k] = entry_offset[j];
            continue;
        }
        let ctx = |(rc, msg): Fail| (rc, format!("function {fi} (entry {k}): {msg}"));
        let Some(f) = m.functions.get(fi as usize) else {
            return Err((ERR_BAD_IR, format!("entry {k} names function {fi}")));
        };
        let promo = std::rc::Rc::new(plan(m, f, vals.clone()));
        plan_chunks(m, fi, &target, &code, &mut chunks, &facts, &promo).map_err(ctx)?;
        let bytes = compile_fn(
            m,
            fi,
            &target,
            FnBody::Whole,
            &chunks,
            &facts,
            &promo,
            &code,
        )
        .map_err(ctx)?;
        entry_offset[k] = code.borrow_mut().place(bytes, ENTRY_NAMES[k].into())?;
    }
    if let Some(zero) = &m.jacobian {
        let bytes = jacobian_driver(m, &target, zero, entry_offset[0], entry_offset[1])
            .map_err(|(rc, msg)| (rc, format!("the Jacobian entry: {msg}")))?;
        entry_offset[ENTRY_JACOBIAN] = code
            .borrow_mut()
            .place(bytes, ENTRY_NAMES[ENTRY_JACOBIAN].into())?;
    }
    let code = code.into_inner();
    let symbols = code.symbols();
    Ok(Compiled {
        code: code.join(),
        entry_offset,
        symbols,
    })
}

/// Elements up to this many are zeroed or copied by inline stores in the
/// Jacobian driver; longer runs call the bulk callouts. A callback's
/// adjoint array is often a few dozen cells, where a call to memset costs
/// more than the stores.
const DRIVER_INLINE: i64 = 64;

/// The Jacobian entry (`STANLI_JIT_ENTRY_JACOBIAN`, see stanli_jit_exec.h)
/// of the pair in entries 0 and 1, whose code starts at `fwd_at` and
/// `bwd_at`: `(frame, code_base, io) -> status`. It calls the two entries as
/// a parent calls a chunk, so their code, value placement and checks are
/// the entries' own; the driver adds the loads of the inputs, the loop over
/// the result elements, the zeroing of `zero` before each sweep and the
/// writes of the rows.
fn jacobian_driver(
    m: &Module,
    target: &Target,
    zero: &[(i64, i64)],
    fwd_at: u64,
    bwd_at: u64,
) -> Result<Vec<u8>, Fail> {
    let fwd = &m.functions[m.entries[0] as usize];
    let bwd = &m.functions[m.entries[1] as usize];
    let cell = |v: u32| cell_at(bwd, v);
    let cc: CallConv = target.isa.default_call_conv();
    let sig_of = |params: &[Type], ret: Option<Type>| {
        let mut s = Signature::new(cc);
        for &p in params {
            s.params.push(AbiParam::new(p));
        }
        if let Some(r) = ret {
            s.returns.push(AbiParam::new(r));
        }
        s
    };
    let mut func =
        Function::with_name_signature(UserFuncName::default(), sig_of(&[PTR, PTR, PTR], Some(I32)));
    let mut fctx = FunctionBuilderContext::new();
    {
        let mut b = FunctionBuilder::new(&mut func, &mut fctx);
        let entry_sig = b.import_signature(sig_of(&[PTR, PTR], Some(I32)));
        let zero_sig = b.import_signature(sig_of(&[PTR, I64], None));
        let copy_sig = b.import_signature(sig_of(&[PTR, PTR, I64], None));
        let start = b.create_block();
        b.append_block_params_for_function_params(start);
        let fail = b.create_block();
        let status = b.append_block_param(fail, I32);
        b.set_cold_block(fail);
        b.switch_to_block(start);
        let [frame, base, io] = [0, 1, 2].map(|k| b.block_params(start)[k]);
        let o = m.off;
        // Runs the entry at `at`; a nonzero status returns it.
        let call = |b: &mut FunctionBuilder, at: u64| {
            let f = b.ins().iadd_imm_s(base, at as i64);
            let c = b.ins().call_indirect(entry_sig, f, &[frame, base]);
            let st = b.inst_results(c)[0];
            let ok = b.create_block();
            b.ins().brif(st, fail, &[st.into()], ok, &[]);
            b.switch_to_block(ok);
        };
        // dst[0, n) = src[0, n), or +0.0 when `src` is None.
        let fns_at = o.fns;
        let fill = |b: &mut FunctionBuilder, dst: Value, src: Option<Value>, n: i64| {
            if n <= 0 {
                return;
            }
            if n > DRIVER_INLINE {
                let table = b.ins().load(PTR, fixed(), frame, fns_at as i32);
                let k = b.ins().iconst(I64, n);
                match src {
                    Some(src) => {
                        let f = b
                            .ins()
                            .load(PTR, fixed(), table, (fns::BULK_COPY * 8) as i32);
                        b.ins().call_indirect(copy_sig, f, &[dst, src, k]);
                    }
                    None => {
                        let f = b
                            .ins()
                            .load(PTR, fixed(), table, (fns::BULK_ZERO * 8) as i32);
                        b.ins().call_indirect(zero_sig, f, &[dst, k]);
                    }
                }
                return;
            }
            let z = b.ins().f64const(Ieee64::with_bits(0));
            for j in 0..n as i32 {
                let x = match src {
                    Some(src) => b.ins().load(F64, mem(), src, 8 * j),
                    None => z,
                };
                b.ins().store(mem(), x, dst, 8 * j);
            }
        };

        let vals = b.ins().load(PTR, fixed(), frame, o.vals as i32);
        let adj = b.ins().load(PTR, fixed(), frame, o.adj as i32);
        // The inputs, an empty tape, lp = lp_adj = 0 and mode 0, as the
        // runtime's forward sets them.
        let inputs = b.ins().load(PTR, mem(), io, 0);
        for (pi, &p) in fwd.params.iter().enumerate() {
            let t = m.ty(p);
            let src = b.ins().load(PTR, mem(), inputs, 8 * pi as i32);
            let dst = b.ins().iadd_imm_s(vals, 8 * t.off);
            fill(&mut b, dst, Some(src), t.len);
        }
        let zero_i = b.ins().iconst(I64, 0);
        for f in [
            o.tape_f64_top,
            o.tape_f64_cursor,
            o.tape_bit_top,
            o.tape_bit_cursor,
            o.tape_trip_top,
            o.tape_trip_cursor,
        ] {
            b.ins().store(mem(), zero_i, frame, f as i32);
        }
        let zero_f = b.ins().f64const(Ieee64::with_bits(0));
        b.ins().store(mem(), zero_f, frame, o.lp as i32);
        b.ins().store(mem(), zero_f, frame, o.lp_adj as i32);
        let zero_32 = b.ins().iconst(I32, 0);
        b.ins().store(mem(), zero_32, frame, o.mode as i32);
        call(&mut b, fwd_at);
        // The forward's results.
        let results = b.ins().load(PTR, mem(), io, 8);
        let copy_results = b.create_block();
        let sweeps = b.create_block();
        b.ins().brif(results, copy_results, &[], sweeps, &[]);
        b.switch_to_block(copy_results);
        let mut at = 0i64;
        for &r in &fwd.results {
            let t = m.ty(r);
            let src = b.ins().iadd_imm_s(vals, 8 * t.off);
            let dst = b.ins().iadd_imm_s(results, 8 * at);
            fill(&mut b, dst, Some(src), t.len);
            at += t.len;
        }
        b.ins().jump(sweeps, &[]);
        b.switch_to_block(sweeps);
        // Each parameter's row 0 and row stride in bytes (null: skipped).
        let cols = b.ins().load(PTR, mem(), io, 16);
        let strides = b.ins().load(PTR, mem(), io, 24);
        let mut sinks = Vec::with_capacity(fwd.params.len());
        for p in 0..fwd.params.len() as i32 {
            let dst = b.ins().load(PTR, mem(), cols, 8 * p);
            let stride = b.ins().load(I64, mem(), strides, 8 * p);
            let bytes = b.ins().ishl_imm_u(stride, 3);
            sinks.push((dst, bytes));
        }
        let one = b.ins().f64const(Ieee64::with_bits(1.0f64.to_bits()));
        let mut row_base = 0i64;
        for &r in &fwd.results {
            let len = m.ty(r).len;
            if len == 0 {
                continue;
            }
            let head = b.create_block();
            let k = b.append_block_param(head, I64);
            let k0 = b.ins().iconst(I64, 0);
            b.ins().jump(head, &[k0.into()]);
            b.switch_to_block(head);
            // A sweep from zero in every cell that it can touch.
            for &(lo, hi) in zero {
                let dst = b.ins().iadd_imm_s(adj, 8 * lo);
                fill(&mut b, dst, None, hi - lo);
            }
            for (top, cursor) in [
                (o.tape_f64_top, o.tape_f64_cursor),
                (o.tape_bit_top, o.tape_bit_cursor),
                (o.tape_trip_top, o.tape_trip_cursor),
            ] {
                let x = b.ins().load(I64, mem(), frame, top as i32);
                b.ins().store(mem(), x, frame, cursor as i32);
            }
            if let Some(c) = cell(r) {
                let at = b.ins().ishl_imm_u(k, 3);
                let at = b.ins().iadd(adj, at);
                b.ins().store(mem(), one, at, (8 * c) as i32);
            }
            call(&mut b, bwd_at);
            let row = b.ins().iadd_imm_s(k, row_base);
            for (pi, &p) in fwd.params.iter().enumerate() {
                let (dst, bytes) = sinks[pi];
                let write = b.create_block();
                let next = b.create_block();
                b.ins().brif(dst, write, &[], next, &[]);
                b.switch_to_block(write);
                let off = b.ins().imul(row, bytes);
                let dst = b.ins().iadd(dst, off);
                let src = cell(p).map(|c| b.ins().iadd_imm_s(adj, 8 * c));
                fill(&mut b, dst, src, m.ty(p).len);
                b.ins().jump(next, &[]);
                b.switch_to_block(next);
            }
            let k1 = b.ins().iadd_imm_s(k, 1);
            let more = b.ins().icmp_imm_s(IntCC::SignedLessThan, k1, len);
            let exit = b.create_block();
            b.ins().brif(more, head, &[k1.into()], exit, &[]);
            b.switch_to_block(exit);
            row_base += len;
        }
        let ok = b.ins().iconst(I32, 0);
        b.ins().return_(&[ok]);
        b.switch_to_block(fail);
        b.ins().return_(&[status]);
        b.seal_all_blocks();
        b.finalize(target.isa.frontend_config());
    }
    finish_fn(func, target)
}

/// The functions' code, in order. Joining the pieces once at the end
/// keeps a growing buffer's spare capacity out of the compile's peak.
#[derive(Default)]
struct Pieces {
    parts: Vec<(usize, Vec<u8>, String)>,
    len: usize,
    /// Offsets of the AVX kernels placed so far, by their code.
    kernels: HashMap<Vec<u8>, u64>,
}

impl Pieces {
    /// Places a function's code at the next entry alignment; returns its
    /// offset.
    fn place(&mut self, bytes: Vec<u8>, name: String) -> Result<u64, Fail> {
        let at = self.len.next_multiple_of(ENTRY_ALIGN);
        self.len = at + bytes.len();
        if self.len > MAX_CODE {
            return Err((
                ERR_TOO_LARGE,
                format!("generated code exceeds {MAX_CODE} bytes"),
            ));
        }
        self.parts.push((at, bytes, name));
        Ok(at as u64)
    }

    /// Places an AVX block kernel, once per distinct code; returns its
    /// offset.
    fn place_kernel(&mut self, bytes: Vec<u8>) -> Result<u64, Fail> {
        if let Some(&at) = self.kernels.get(&bytes) {
            return Ok(at);
        }
        let name = format!("avx_block_{}", self.kernels.len());
        let at = self.place(bytes.clone(), name)?;
        self.kernels.insert(bytes, at);
        Ok(at)
    }

    fn symbols(&self) -> Vec<(u64, u64, String)> {
        let at =
            |&(at, ref b, ref n): &(usize, Vec<u8>, String)| (at as u64, b.len() as u64, n.clone());
        self.parts.iter().map(at).collect()
    }

    /// The code, each piece at its offset and zeros between.
    fn join(self) -> Vec<u8> {
        let mut code = Vec::with_capacity(self.len);
        for (at, bytes, _) in self.parts {
            code.resize(at, 0);
            code.extend_from_slice(&bytes);
        }
        code
    }
}

/// Splits the regions of one function into chunks (see `compile`).
struct Planner<'p> {
    m: &'p Module,
    fi: u32,
    target: &'p Target,
    code: &'p RefCell<Pieces>,
    chunks: &'p mut Chunks,
    facts: &'p SlotFacts,
    promo: &'p std::rc::Rc<Promo>,
}

/// Splits the regions of function `fi` into chunks (see `compile`), placing
/// each chunk's code in `code`. A small body (`SlotFacts::whole_body`) runs
/// inline whole, as a small loop does, and never calls a chunk.
fn plan_chunks(
    m: &Module,
    fi: u32,
    target: &Target,
    code: &RefCell<Pieces>,
    chunks: &mut Chunks,
    facts: &SlotFacts,
    promo: &std::rc::Rc<Promo>,
) -> Result<(), Fail> {
    let f = &m.functions[fi as usize];
    if facts.whole_body(f) {
        return Ok(());
    }
    let mut plan = Planner {
        m,
        fi,
        target,
        code,
        chunks,
        facts,
        promo,
    };
    let mut on_stack = vec![false; m.regions.len()];
    plan.region(f.body, &mut on_stack, 0, false)?;
    Ok(())
}

impl Planner<'_> {
    /// Plans the regions nested in region `r`, innermost first, then `r`.
    /// Returns the estimated Cranelift instruction count that lowering `r`
    /// inside its parent will emit: the sum over its ops when it runs
    /// inline, or `n_chunks * CHUNK_CALL_INSTS` when it is split into
    /// chunks. With `inline` (inside a loop that is never split,
    /// `SlotFacts::whole_loop`) it is only estimated. Records in
    /// `Chunks::calls` whether lowering `r` calls a chunk. Each region is
    /// visited once, without building Cranelift IR to measure it.
    fn region(
        &mut self,
        r: u32,
        on_stack: &mut Vec<bool>,
        depth: u32,
        inline: bool,
    ) -> Result<usize, Fail> {
        let m = self.m;
        let ri = r as usize;
        // Lowering reports a malformed region; this only skips it.
        if ri >= m.regions.len() || on_stack[ri] || depth >= MAX_DEPTH {
            return Ok(0);
        }
        let ops = &m.regions[ri].ops;
        let end = ops
            .iter()
            .position(|&oi| m.ops.get(oi as usize).is_some_and(|o| o.kind == op::YIELD))
            .unwrap_or(ops.len());
        if end == 0 {
            return Ok(0);
        }
        on_stack[ri] = true;
        let mut cost = Vec::with_capacity(end);
        for &oi in &ops[..end] {
            let Some(&o) = m.ops.get(oi as usize) else {
                cost.push(0);
                continue;
            };
            let child_inline = inline || self.facts.whole_loop(m, &o);
            let mut child_costs = [0usize; 4];
            let mut child_sum = 0usize;
            for k in 0..o.n_regions as usize {
                let c = self.region(m.region_of(&o, k), on_stack, depth + 1, child_inline)?;
                if k < child_costs.len() {
                    child_costs[k] = c;
                }
                child_sum = child_sum.saturating_add(c);
            }
            cost.push(self.estimate_op(&o, &child_costs, child_sum));
        }
        on_stack[ri] = false;

        let total = cost.iter().copied().fold(0usize, usize::saturating_add);
        if inline || CHUNK_OVERHEAD.saturating_add(total) <= CHUNK_INSTS {
            let nested = ops[..end]
                .iter()
                .filter_map(|&oi| m.ops.get(oi as usize))
                .any(|o| self.chunks.called_by(m, o));
            if nested {
                self.chunks.calls.insert(r);
            }
            return Ok(total);
        }
        self.chunks.calls.insert(r);
        let budget = CHUNK_INSTS.saturating_sub(CHUNK_OVERHEAD);
        let mut cuts = Vec::new();
        let (mut start, mut sum) = (0, 0usize);
        for (k, &n) in cost.iter().enumerate() {
            if k > start && sum.saturating_add(n) > budget {
                cuts.push((start, k));
                start = k;
                sum = 0;
            }
            sum = sum.saturating_add(n);
        }
        cuts.push((start, end));
        let n_chunks = cuts.len();
        for (a, b) in cuts {
            let func = build(
                self.m,
                self.fi,
                self.target,
                FnBody::Range(r, a, b),
                self.chunks,
                self.facts,
                self.promo,
                self.code,
            )?;
            let bytes = finish_fn(func, self.target)?;
            let role = (0..SLR1_ENTRY_COUNT).find(|&k| m.entries[k] == self.fi);
            let role = role.map_or("fn", |k| ENTRY_NAMES[k]);
            let offset = self
                .code
                .borrow_mut()
                .place(bytes, format!("{role}_r{r}_ops{a}_{b}"))?;
            self.chunks.at.entry(r).or_default().push(Chunk {
                start: a,
                end: b,
                offset,
            });
        }
        Ok(n_chunks * CHUNK_CALL_INSTS)
    }

    /// Estimates the Cranelift instructions emitted by `Lower::op` for `o`,
    /// given the already-estimated costs of its nested regions.
    fn estimate_op(&self, o: &Op, child_costs: &[usize; 4], child_sum: usize) -> usize {
        let m = self.m;
        let vlen = |v: u32| -> i64 { m.types.get(v as usize).map_or(0, |t| t.len) };
        let out_len = || -> i64 {
            if o.n_out > 0 {
                vlen(m.output(o, 0))
            } else if o.n_in > 0 {
                vlen(m.input(o, 0))
            } else {
                1
            }
        };
        let each = |n: i64, per: usize| -> usize {
            if n <= 0 {
                0
            } else if n <= UNROLL {
                (n as usize).saturating_mul(per)
            } else {
                12 + per
            }
        };
        let copy = |n: i64| -> usize {
            if n <= 0 {
                0
            } else if n >= BULK_MIN {
                10
            } else {
                each(n, 3)
            }
        };
        let assign_outs = || -> usize {
            (0..o.n_out as usize)
                .map(|k| copy(vlen(m.output(o, k))))
                .fold(0usize, usize::saturating_add)
        };
        match o.kind {
            op::CONST => {
                if o.n_out == 0 {
                    return 0;
                }
                let y = m.output(o, 0);
                if self.facts.sources.contains_key(&y) {
                    return 0;
                }
                let n = vlen(y);
                if n <= CONST_IMMEDIATE {
                    (n.max(0) as usize).saturating_mul(2)
                } else {
                    10
                }
            }
            op::ARG => {
                if o.n_out == 0 {
                    return 0;
                }
                let y = m.output(o, 0);
                if self.facts.sources.contains_key(&y) {
                    return 0;
                }
                copy(vlen(y))
            }
            op::UNARY => {
                let per = match o.sub {
                    un::NEG
                    | un::FABS
                    | un::SQRT
                    | un::FLOOR
                    | un::CEIL
                    | un::TRUNC
                    | un::ROUND
                    | un::NOT
                    | un::IABS
                    | un::INEG => 4,
                    _ => 12,
                };
                each(out_len(), per)
            }
            op::BINARY => {
                let per = match o.sub {
                    bin::ADD | bin::SUB | bin::MUL => 5,
                    _ => 14,
                };
                each(out_len(), per)
            }
            op::TERNARY => each(out_len(), 12),
            op::CMP => each(out_len(), 6),
            op::SELECT => each(out_len(), 7),
            op::CAST => each(out_len(), 6),
            op::EXTRACT => {
                let n_idx = o.n_in.saturating_sub(1) as usize;
                6 + 18 * n_idx + copy(out_len())
            }
            op::INSERT => {
                // Operands: (container, idx_0, ..., idx_{k-1}, value).
                let val_len = if o.n_in >= 2 {
                    vlen(m.input(o, o.n_in as usize - 1))
                } else {
                    1
                };
                let n_idx = o.n_in.saturating_sub(2) as usize;
                let save = o.law & INSERT_SAVE_OLD != 0;
                let multi_len = if n_idx == 1
                    && m.types
                        .get(m.input(o, 1) as usize)
                        .is_some_and(|t| t.rank >= 1)
                {
                    vlen(m.input(o, 1))
                } else {
                    1
                };
                let idx_cost = if o.law & INSERT_RUN != 0 {
                    20
                } else if multi_len > 1 {
                    each(multi_len, 22 + if save { 26 } else { 0 })
                } else {
                    18 * n_idx.max(1)
                };
                let copy_whole = if o.n_in > 0 && o.n_out > 0 {
                    let x = m.input(o, 0);
                    let y = m.output(o, 0);
                    if m.types.get(x as usize).map(|t| t.off)
                        != m.types.get(y as usize).map(|t| t.off)
                    {
                        copy(vlen(y))
                    } else {
                        0
                    }
                } else {
                    0
                };
                let save_old = if save && multi_len <= 1 {
                    26 + copy(val_len)
                } else {
                    0
                };
                idx_cost + copy_whole + copy(val_len) + save_old
            }
            op::GATHER => {
                if o.law & GATHER_RUN != 0 {
                    22
                } else {
                    let n = out_len();
                    if n >= BULK_MIN {
                        16
                    } else {
                        each(n, 16)
                    }
                }
            }
            op::SCATTER_ADD => {
                let n = if o.n_in >= 2 { vlen(m.input(o, 1)) } else { 1 };
                if n >= BULK_MIN {
                    16
                } else {
                    each(n, 18)
                }
            }
            op::BROADCAST | op::RESHAPE => copy(out_len()),
            op::CONCAT => (0..o.n_in as usize)
                .map(|k| copy(vlen(m.input(o, k))))
                .fold(0usize, usize::saturating_add),
            op::CALL_KERNEL | op::RNG => {
                if density_pullback(o) {
                    32
                } else {
                    let dyn_fill = m
                        .sites
                        .get(o.aux as usize)
                        .is_some_and(|s| s.dyn_lengths != 0);
                    let base =
                        24 + (o.n_in as usize + o.n_out as usize) * if dyn_fill { 6 } else { 2 };
                    if o.flags & K_COMPENSATED != 0 {
                        base + 24
                    } else {
                        base
                    }
                }
            }
            op::FOR => {
                // Each branch below counts a single copy of the loop. The
                // outermost For of the reverse pass (`entries[1]`) at opt
                // level > 0 used to cost twice as much, because the removed
                // `foreign_consts` guard lowered a second, unoptimized copy
                // of it; lowering now emits one copy.
                let body_cost = child_costs[0];
                let carry_once = assign_outs();
                let push_trip = if o.law & LOOP_PUSH_TRIP != 0 { 22 } else { 0 };
                let unroll_trips = if o.law & FOR_REVERSE == 0 && o.n_in >= 2 && o.n_regions >= 1 {
                    let c_of = |v: u32| -> Option<i64> {
                        let &off = self.facts.consts.get(&v)?;
                        let c = *m.pool.get(off as usize)?;
                        (c == c.trunc() && c.abs() <= EXACT_F64_INT as f64).then_some(c as i64)
                    };
                    if let (Some(lo), Some(hi)) = (c_of(m.input(o, 0)), c_of(m.input(o, 1))) {
                        let n = (hi as i128 - lo as i128 + 1).max(0);
                        let body_ops = self.facts.ops(m.region_of(o, 0)) as i128;
                        (n <= UNROLL_TRIPS && n.saturating_mul(body_ops) < UNROLL_OPS as i128)
                            .then_some(n as usize)
                    } else {
                        None
                    }
                } else {
                    None
                };
                if let Some(n) = unroll_trips {
                    n.saturating_mul(body_cost.saturating_add(carry_once))
                        .saturating_add(carry_once)
                        .saturating_add(16)
                } else if (o.law & FOR_BLOCK) != 0
                    && (o.law & LOOP_PUSH_TRIP) == 0
                    && o.n_out == 0
                    && (self.target.opt || (o.law & FOR_CHUNK_REDUCE) != 0)
                {
                    // 4x unrolled F64X2 SIMD block loop + up to 2 cold scalar
                    // replays + scalar tail (`block_simd.rs`).
                    body_cost.saturating_mul(7).saturating_add(160)
                } else {
                    // `counted_loop` emits one body copy plus loop control and
                    // init/yield/exit carried assignments.
                    body_cost
                        .saturating_add(carry_once.saturating_mul(3))
                        .saturating_add(push_trip)
                        .saturating_add(35)
                }
            }
            op::WHILE => {
                let carry_once = assign_outs();
                let push_trip = if o.law & LOOP_PUSH_TRIP != 0 { 22 } else { 0 };
                // `lower_while` emits 4 parallel assignments (init, cond-in, body-in, exit).
                child_sum
                    .saturating_add(carry_once.saturating_mul(4))
                    .saturating_add(push_trip)
                    .saturating_add(35)
            }
            op::IF => {
                let push_bit = if o.law & IF_PUSH_BIT != 0 { 24 } else { 0 };
                child_sum
                    .saturating_add(assign_outs().saturating_mul(2))
                    .saturating_add(push_bit)
                    .saturating_add(16)
            }
            op::YIELD => 0,
            op::TARGET_ADD => {
                let per = if o.flags & K_COMPENSATED != 0 { 14 } else { 5 };
                each(out_len(), per) + 8
            }
            op::REJECT | op::FATAL_ERROR | op::PRINT => 16 + 7 * o.n_in as usize,
            op::CHECK_INDEX => 18,
            op::DOT_RUN => 28,
            op::TAPE_PUSH_F64 => {
                // `push_f64` emits a separate reserve + address calc + copy per operand.
                (0..o.n_in as usize)
                    .map(|k| 26 + copy(vlen(m.input(o, k))))
                    .fold(0usize, usize::saturating_add)
            }
            op::TAPE_POP_F64 | op::TAPE_READ_F64 => {
                // One `take` + base calc, then a separate copy per output.
                22 + (0..o.n_out as usize)
                    .map(|k| 2 + copy(vlen(m.output(o, k))))
                    .fold(0usize, usize::saturating_add)
            }
            op::TAPE_PUSH_BIT
            | op::TAPE_POP_BIT
            | op::TAPE_READ_BIT
            | op::TAPE_PUSH_TRIP
            | op::TAPE_POP_TRIP
            | op::TAPE_READ_TRIP => 22,
            op::ADJ_ACCUM => {
                let comp = o.flags & K_COMPENSATED != 0;
                // Broadcast pullbacks have scalar dst but vector value/seed inputs.
                let width = (0..o.n_in as usize)
                    .map(|k| vlen(m.input(o, k)))
                    .max()
                    .unwrap_or(1);
                match o.sub {
                    adj::DOT_RULE => 36,
                    adj::ASSIGN => copy(width),
                    adj::WHOLE => each(width, if comp { 14 } else { 5 }),
                    adj::UNARY_RULE => each(width, 16),
                    adj::BINARY_RULE => each(width, 22),
                    adj::TERNARY_RULE => each(width, 26),
                    _ => each(width, 18),
                }
            }
            op::ADJ_ZERO => 14,
            op::ADJ_READ => copy(out_len()),
            _ => child_sum.saturating_add(16),
        }
    }
}
struct Sigs {
    un: SigRef,
    bin: SigRef,
    kernel: SigRef,
    kernel_nothrow: SigRef,
    grow: SigRef,
    msg: SigRef,
    div0: SigRef,
    index: SigRef,
    // ABI 2.
    message: SigRef,
    value1: SigRef,
    value2: SigRef,
    value3: SigRef,
    check_index: SigRef,
    kernel_dyn: SigRef,
    unary_pb: SigRef,
    binary_pb: SigRef,
    special_pb: SigRef,
    dot_value: SigRef,
    dot_pb: SigRef,
    /// fns::BULK_ZERO: `(dst, n)`.
    bulk_zero: SigRef,
    /// fns::BULK_COPY and BULK_ADD_ADJ: `(dst, src, n)`.
    bulk2: SigRef,
    /// fns::BULK_FILL: `(dst, val, n)`.
    bulk_fill: SigRef,
    /// fns::BULK_GATHER and BULK_SCATTER_ADD: `(dst, src, size, idx, n) -> k`.
    bulk_index: SigRef,
    /// fns::BLOCK_LOG, BLOCK_EXP, BLOCK_LOG1P: `(in, out, nb)`.
    block_un: SigRef,
    /// fns::BLOCK_POW: `(a, b, out, nb)`.
    block_bin: SigRef,
    /// A chunk: `(frame, code_base) -> status`.
    chunk: SigRef,
}

/// Compiles `body` of function `fi` as `(frame, code_base) -> status`.
#[allow(clippy::too_many_arguments)]
fn compile_fn(
    m: &Module,
    fi: u32,
    target: &Target,
    body: FnBody,
    chunks: &Chunks,
    facts: &SlotFacts,
    promo: &std::rc::Rc<Promo>,
    code: &RefCell<Pieces>,
) -> Result<Vec<u8>, Fail> {
    finish_fn(
        build(m, fi, target, body, chunks, facts, promo, code)?,
        target,
    )
}

/// The Cranelift function for `body` of function `fi`, not yet compiled.
#[allow(clippy::too_many_arguments)]
fn build(
    m: &Module,
    fi: u32,
    target: &Target,
    body: FnBody,
    chunks: &Chunks,
    facts: &SlotFacts,
    promo: &std::rc::Rc<Promo>,
    code: &RefCell<Pieces>,
) -> Result<Function, Fail> {
    let isa = &*target.isa;
    let cc: CallConv = isa.default_call_conv();
    let mut sig = Signature::new(cc);
    sig.params.push(AbiParam::new(PTR));
    sig.params.push(AbiParam::new(PTR));
    sig.returns.push(AbiParam::new(I32));
    let mut func = Function::with_name_signature(UserFuncName::default(), sig);
    let mut fctx = FunctionBuilderContext::new();
    {
        let mut b = FunctionBuilder::new(&mut func, &mut fctx);
        let mk = |params: &[Type], ret: Type| {
            let mut s = Signature::new(cc);
            for &p in params {
                s.params.push(AbiParam::new(p));
            }
            s.returns.push(AbiParam::new(ret));
            s
        };
        let mk_void = |params: &[Type]| {
            let mut s = Signature::new(cc);
            for &p in params {
                s.params.push(AbiParam::new(p));
            }
            s
        };
        let sigs = Sigs {
            un: b.import_signature(mk(&[F64], F64)),
            bin: b.import_signature(mk(&[F64, F64], F64)),
            kernel: b.import_signature(mk(&[PTR, PTR, PTR], I32)),
            kernel_nothrow: b.import_signature(mk_void(&[PTR])),
            grow: b.import_signature(mk(&[PTR, I32, I64], I32)),
            msg: b.import_signature(mk(&[PTR, PTR, PTR], I32)),
            div0: b.import_signature(mk(&[PTR], I32)),
            index: b.import_signature(mk(&[PTR, I64, I64], I32)),
            message: b.import_signature(mk(&[PTR, I32, I32, I32, PTR, PTR], I32)),
            value1: b.import_signature(mk(&[PTR, I32, F64, PTR], I32)),
            value2: b.import_signature(mk(&[PTR, I32, F64, F64, PTR], I32)),
            value3: b.import_signature(mk(&[PTR, I32, F64, F64, F64, PTR], I32)),
            check_index: b.import_signature(mk(&[PTR, F64, I64, I32], I32)),
            kernel_dyn: b.import_signature(mk(&[PTR, PTR, PTR, I32, I64], I32)),
            unary_pb: b.import_signature(mk(&[I32, F64, F64, F64, F64], F64)),
            binary_pb: b.import_signature(mk_void(&[I32, I32, F64, F64, F64, F64, PTR])),
            special_pb: b.import_signature(mk_void(&[I32, F64, F64, F64, F64, F64, PTR])),
            dot_value: b.import_signature(mk(&[PTR, PTR, I64, I32], F64)),
            dot_pb: b.import_signature(mk_void(&[PTR, PTR, I64, F64])),
            bulk_zero: b.import_signature(mk_void(&[PTR, I64])),
            bulk2: b.import_signature(mk_void(&[PTR, PTR, I64])),
            bulk_fill: b.import_signature(mk_void(&[PTR, F64, I64])),
            bulk_index: b.import_signature(mk(&[PTR, PTR, I64, PTR, I64], I64)),
            block_un: b.import_signature(mk_void(&[PTR, PTR, I32])),
            block_bin: b.import_signature(mk_void(&[PTR, PTR, PTR, I32])),
            chunk: b.import_signature(mk(&[PTR, PTR], I32)),
        };
        let entry = b.create_block();
        b.append_block_params_for_function_params(entry);
        let frame = b.block_params(entry)[0];
        let code_base = b.block_params(entry)[1];
        // The entry block jumps to the frame checks, which are emitted last,
        // once the body says whether it touches adjoints. Emitting the jump
        // now lays the entry block out first.
        let checks = b.create_block();
        b.switch_to_block(entry);
        b.ins().jump(checks, &[]);
        let start = b.create_block();
        let fail = b.create_block();
        b.set_cold_block(fail);

        let f = &m.functions[fi as usize];
        let o = m.off;
        let tape = [
            o.tape_f64,
            o.tape_f64_top,
            o.tape_f64_cap,
            o.tape_f64_cursor,
        ]
        .map(|off| (off, b.declare_var(I64)));
        // A body or chunk that calls no chunk keeps its promoted scalars in
        // variables from the entry, which loads those that it touches (see
        // `Promo`), and every write outside a nested loop also stores at
        // once, so memory holds the interpreter's values at the return.
        let scoped = match body {
            FnBody::Whole => !chunks.calls.contains(&f.body),
            FnBody::Range(r, start, end) => m
                .regions
                .get(r as usize)
                .and_then(|reg| reg.ops.get(start..end))
                .is_some_and(|ops| {
                    !ops.iter()
                        .filter_map(|&oi| m.ops.get(oi as usize))
                        .any(|o| chunks.called_by(m, o))
                }),
        };
        let promo = promo.clone();
        let body_local = if scoped && matches!(body, FnBody::Whole) {
            body_local_slots(m, f, &promo, facts)
        } else {
            HashSet::default()
        };
        let mut l = Lower {
            b,
            m,
            f,
            fn_idx: fi,
            o: m.off,
            frame,
            sigs,
            native_round: target.native_round,
            native_fma: target.native_fma,
            avx: target.avx.filter(|_| target.opt),
            code,
            on_stack: vec![false; m.regions.len()],
            depth: 0,
            msg_slot: None,
            msg_args_slot: None,
            max_msg_in: max_msg_in_body(m, f, body, chunks),
            tmp: None,
            fail,
            uses_adj: false,
            folds: Vec::new(),
            bools: Default::default(),
            promo,
            body_local,
            pending: None,
            memory_slots: Default::default(),
            vars: Default::default(),
            shadows: Default::default(),
            marks: Default::default(),
            scopes: Vec::new(),
            written: Default::default(),
            tape,
            tape_used: false,
            ghost: false,
            opt: target.opt,
            reserved_ahead: false,
            uses: None,
            lazy_plans: Default::default(),
            promo_depth: 0,
            held: Vec::new(),
            fixed: HashMap::default(),
            skip_adj_index: false,
            promo_base: 0,
            chunks,
            facts,
            unchecked_gathers: Default::default(),
            local_slots: Default::default(),
            unrolled: Vec::new(),
            code_base,
        };
        l.b.switch_to_block(start);
        let scoped = scoped && !l.promo.slots.is_empty();
        if scoped {
            l.enter_scope(body);
        }
        match body {
            FnBody::Whole => {
                l.region(f.body)?;
            }
            FnBody::Range(r, start, end) => l.region_range(r, start, end)?,
        }
        if scoped {
            l.promo_depth -= 1;
        }
        debug_assert!(l.scopes.is_empty());
        if l.tape_used {
            l.sync_tape();
        }
        // A function's own target compensation (kCompensated TargetAdds) is
        // added to lp when it returns, and lp_comp gets back its caller's
        // value; a failure zeroes it, as the interpreter does.
        let whole = matches!(body, FnBody::Whole) && folds_target(m, f.body, 0);
        let outer_comp = l.b.declare_var(F64);
        if whole {
            let (lp_at, comp_at) = (l.o.lp as i32, l.o.lp_comp as i32);
            let lp = l.b.ins().load(F64, mem(), l.frame, lp_at);
            let comp = l.b.ins().load(F64, mem(), l.frame, comp_at);
            let sum = l.b.ins().fadd(lp, comp);
            l.b.ins().store(mem(), sum, l.frame, lp_at);
            let outer = l.b.use_var(outer_comp);
            l.b.ins().store(mem(), outer, l.frame, comp_at);
        }
        let ok = l.b.ins().iconst(I32, 0);
        l.b.ins().return_(&[ok]);

        l.b.switch_to_block(l.fail);
        if l.tape_used {
            l.sync_tape();
        }
        if whole {
            let zero = l.fconst(0.0);
            l.b.ins().store(mem(), zero, l.frame, l.o.lp_comp as i32);
        }
        let one = l.b.ins().iconst(I32, 1);
        l.b.ins().return_(&[one]);

        // The entry checks that the frame has room for what the module
        // addresses, loads the variables, then starts the body.
        l.b.switch_to_block(checks);
        if whole {
            let comp_at = l.o.lp_comp as i32;
            let outer = l.b.ins().load(F64, mem(), l.frame, comp_at);
            l.b.def_var(outer_comp, outer);
            let zero = l.fconst(0.0);
            l.b.ins().store(mem(), zero, l.frame, comp_at);
        }
        if l.tape_used {
            l.reload_tape();
        }
        l.check_frame(
            m.n_vals,
            l.o.n_vals,
            b"StanLIR: the frame has fewer value slots than the module",
        );
        if matches!(body, FnBody::Whole) {
            l.fill_ctxs(fi)?;
        }
        if l.uses_adj {
            l.check_frame(
                f.n_adj,
                l.o.n_adj,
                b"StanLIR: the frame has fewer adjoint slots than the function",
            );
        }
        l.b.ins().jump(start, &[]);
        l.b.seal_all_blocks();
        l.b.finalize(isa.frontend_config());
    }
    Ok(func)
}

/// Compiles a function that `build` made.
fn finish_fn(func: Function, target: &Target) -> Result<Vec<u8>, Fail> {
    let isa = &*target.isa;
    let mut ctx = Context::for_function(func);
    let compiled = ctx
        .compile(isa, &mut ControlPlane::default())
        .map_err(|e| (ERR_INTERNAL, format!("Cranelift: {:?}", e.inner)))?;
    let relocs = compiled.buffer.relocs();
    if !relocs.is_empty() {
        return Err((
            ERR_RELOC,
            format!(
                "generated code needs {} relocation(s), first: {:?}",
                relocs.len(),
                relocs[0]
            ),
        ));
    }
    Ok(compiled.code_buffer().to_vec())
}

// ---- lazy Selects ----------------------------------------------------------

/// Selects of a region whose arms run only when taken (see `lazy_plan`).
#[derive(Default)]
struct LazyPlan {
    /// Ops that run inside a Select's arm instead of in region order.
    deferred: HashSet<u32>,
    /// Select op -> the ops of its first and second arm, in region order.
    selects: HashMap<u32, (Vec<u32>, Vec<u32>)>,
}

/// Whether op `o` computes its scalar output from its inputs alone, cannot
/// fail, and whether lowering it emits a callout (`Some(true)` = callout,
/// `Some(false)` = inline instructions).
///
/// Checks `OP_FLAG_EFFECT` and `OP_FLAG_MAY_THROW` first, and also guards ops
/// whose lowering can throw (`LOG1P_CHECKED`, `IDIV`/`IMOD`, `CAST_TO_I32`,
/// and checked Stan Math runtime callouts) in case raw SLR1 omits the flag.
fn pure_op(o: &Op, native_round: bool) -> Option<bool> {
    if (o.flags & (OP_FLAG_EFFECT | OP_FLAG_MAY_THROW)) != 0 {
        return None;
    }
    match o.kind {
        op::UNARY => match o.sub {
            s if s >= un::COUNT => None,
            un::LOG1P if o.aux == LOG1P_CHECKED => None,
            // Inline log1m throws for x > 1.
            un::LOG1M => None,
            // Checked Stan Math / table runtime callouts that may throw.
            s if un::value_via_runtime(s) => None,
            // Inline native ops.
            un::NEG | un::SQRT | un::SQUARE | un::FABS | un::INV | un::NOT | un::INEG => {
                Some(false)
            }
            // Inline on targets with native rounding; indirect callout otherwise.
            un::FLOOR | un::CEIL | un::TRUNC => Some(!native_round),
            // Libm callouts (exp, log, unchecked log1p, expm1, trig, lgamma, erf, erfc, round).
            _ => Some(true),
        },
        op::BINARY => match o.sub {
            s if s >= bin::COUNT => None,
            // Throwing integer div/mod and checked Stan Math runtime callouts.
            bin::IDIV
            | bin::IMOD
            | bin::LOG_SUM_EXP
            | bin::LOG_DIFF_EXP
            | bin::MULTIPLY_LOG
            | bin::LBETA => None,
            // Libm / non-throwing runtime callouts.
            bin::POW | bin::FMAX | bin::FMIN | bin::ATAN2 | bin::HYPOT => Some(true),
            // Inline arithmetic / logic.
            _ => Some(false),
        },
        op::TERNARY => match o.sub {
            TERNARY_FMA => Some(false),
            _ => None,
        },
        op::CMP => (o.sub <= cmp::NE).then_some(false),
        op::SELECT => Some(false),
        op::CAST => match o.sub {
            CAST_TO_F64 | CAST_TO_I1 => Some(false),
            _ => None,
        },
        _ => None,
    }
}

/// Whether op `o` hands the runtime pointers to its operands' slots, so
/// that `plan` must keep scalar operands in memory. A message (Reject,
/// FatalError, Print) copies its scalar operands to the stack (`message_op`),
/// and multi-element values are never promoted, so messages need no pinning.
fn passes_pointers(o: &Op) -> bool {
    match o.kind {
        op::CALL_KERNEL => !density_pullback(o),
        op::RNG => true,
        op::ADJ_ACCUM => o.sub == adj::DOT_RULE,
        op::DOT_RUN => true,
        _ => false,
    }
}

/// Whether region `r` unconditionally aborts via `Reject` or `FatalError`.
fn region_aborts(m: &Module, r: u32) -> bool {
    m.regions.get(r as usize).is_some_and(|reg| {
        reg.ops.iter().any(|&oi| {
            let k = m.ops[oi as usize].kind;
            k == op::REJECT || k == op::FATAL_ERROR
        })
    })
}

// ---- promotion plan --------------------------------------------------------

/// `[start, end)` ranges of `vals` that values of two or more elements
/// cover, merged.
fn multi_vals(m: &Module) -> Vec<(i64, i64)> {
    merge_ranges(
        m.types
            .iter()
            .filter(|t| t.len >= 2)
            .map(|t| (t.off, t.off + t.len))
            .collect(),
    )
}

/// Module facts that every function's lowering shares: which promoted
/// slots a loop never needs to store (see `Lower::local_slots`), which
/// values are read where they come from, and how many weighted ops each
/// region holds, which decides the loops and bodies that are never split
/// into chunks (`whole_loop`, `whole_body`).
#[derive(Default)]
struct SlotFacts {
    /// Values that some function reads outside every scope where it
    /// defines them: another function's values (the Bwd reads the Fwd's
    /// slots) and any read that region scoping does not cover.
    escapes: HashSet<u32>,
    /// The number of scalar values in each `vals` slot.
    in_slot: HashMap<i64, u32>,
    /// Values that generated code reads where they come from, in the pool
    /// (`Sp::Pool`) or the data (`Sp::Data`) at the given offset, instead
    /// of from `vals` (see `sources`).
    sources: HashMap<u32, (Sp, i64)>,
    /// Const values of any length that hold their pool elements wherever
    /// they are read, by the same rules as `sources`: value -> pool offset.
    consts: HashMap<u32, i64>,
    /// Scalars that only Extracts from such Consts of integers write:
    /// value -> the least and greatest element of those tables. Whatever
    /// element an Extract reads, the value lies in that range, so an index
    /// that is in range for every element needs no check where it is used
    /// (see `table_reads`).
    table_reads: HashMap<u32, Range>,
    /// Per op, the index of its own KernelCtx among the frame's contexts
    /// after the per-site ones: CallKernel and Rng ops count from 0 in op
    /// order, as the runtime lays them out (`IrFrame::ctxs`).
    op_ctx: Vec<u32>,
    n_op_ctxs: u32,
    /// Weighted op count of each region with its nested regions
    /// (`region_sizes`).
    region_ops: Vec<usize>,
}

impl SlotFacts {
    /// Weighted ops of region `r` with its nested regions (`region_sizes`).
    fn ops(&self, r: u32) -> usize {
        self.region_ops
            .get(r as usize)
            .copied()
            .unwrap_or(usize::MAX)
    }

    /// Whether regions `rs` hold fewer than `limit` weighted ops together.
    fn small(&self, rs: impl Iterator<Item = u32>, limit: usize) -> bool {
        rs.fold(0usize, |n, r| n.saturating_add(self.ops(r))) < limit
    }

    /// Whether `o` is a loop that `Planner` never splits into chunks: a For
    /// or While whose regions hold fewer than `WHOLE_OPS` weighted ops.
    fn whole_loop(&self, m: &Module, o: &Op) -> bool {
        (o.kind == op::FOR || o.kind == op::WHILE)
            && self.small(
                (0..o.n_regions as usize).map(|k| m.region_of(o, k)),
                WHOLE_OPS,
            )
    }

    /// Whether `Planner` never splits the body of function `f` into chunks,
    /// as `whole_loop` decides for a loop, with the larger `WHOLE_OPS_FWDBWD`
    /// for a joint `FwdBwd` function. Such a body (a solver callback's
    /// right-hand side, or a joint model) keeps its promoted scalars in
    /// variables throughout (see `Promo`).
    fn whole_body(&self, f: &crate::slr1::Func) -> bool {
        let limit = if f.role == crate::slr1::ROLE_FWDBWD {
            WHOLE_OPS_FWDBWD
        } else {
            WHOLE_OPS
        };
        self.small(std::iter::once(f.body), limit)
    }
}

/// The outputs of Const and Arg ops whose `vals` slots hold a copy of the
/// pool or the data that never changes: any Const, whose reads become
/// constants (`ld_raw`) and integer shadows (`shadow`), and Args of two or
/// more elements (scalars stay with the promotion machinery), written by that op
/// alone in the whole module (no other op output and no region argument),
/// no other value of the module overlaps the slots, and no function has the
/// value as a parameter or result, which the caller writes or reads in
/// `vals`. A Const must lie inside the pool, or its op raises its error.
///
/// Every function reads such a value from its source and its op copies
/// nothing. No op can write the source: an op writes only its outputs,
/// and kernels only their outputs and adjoints. The runtime's InterpRunner
/// fills the same slots of its own `vals` once (stanlir_interp.cpp), for
/// readers outside generated code.
fn sources(m: &Module) -> HashMap<u32, (Sp, i64)> {
    let mut out = fixed_values(m);
    out.retain(|&v, &mut (sp, _)| m.ty(v).len >= 2 || sp == Sp::Pool);
    out
}

/// The Const and Arg outputs that `sources` describes, of any length.
fn fixed_values(m: &Module) -> HashMap<u32, (Sp, i64)> {
    let nv = m.types.len();
    let mut writers = vec![0u32; nv];
    let mut bump = |v: u32| {
        if let Some(w) = writers.get_mut(v as usize) {
            *w = w.saturating_add(1);
        }
    };
    for o in &m.ops {
        for k in 0..o.n_out as usize {
            bump(m.output(o, k));
        }
    }
    for r in &m.regions {
        for &a in &r.args {
            bump(a);
        }
    }
    for f in &m.functions {
        for &v in f.params.iter().chain(f.results.iter()) {
            bump(v);
            bump(v);
        }
    }
    // Values that share a slot with another value.
    let mut overlaps = vec![false; nv];
    let mut by_start: Vec<u32> = (0..nv as u32).filter(|&v| m.ty(v).len > 0).collect();
    by_start.sort_by_key(|&v| m.ty(v).off);
    let mut reach = i64::MIN;
    for (i, &v) in by_start.iter().enumerate() {
        let t = m.ty(v);
        let end = t.off.saturating_add(t.len);
        let next = by_start.get(i + 1).map(|&w| m.ty(w).off);
        if t.off < reach || next.is_some_and(|n| n < end) {
            overlaps[v as usize] = true;
        }
        reach = reach.max(end);
    }
    let mut out = HashMap::default();
    for o in &m.ops {
        if (o.kind != op::CONST && o.kind != op::ARG) || o.n_out < 1 {
            continue;
        }
        let y = m.output(o, 0);
        let (yi, t) = (y as usize, m.ty(y));
        if t.len < 1 || writers[yi] != 1 || overlaps[yi] {
            continue;
        }
        let at = o.aux as i64;
        if o.kind == op::CONST {
            if at + t.len > m.pool.len() as i64 {
                continue;
            }
            out.insert(y, (Sp::Pool, at));
        } else {
            out.insert(y, (Sp::Data, at));
        }
    }
    out
}

/// Function `fi` as built after `Planner` chunking, in Cranelift's text form,
/// for tests of parent-vs-child chunk lowering.
#[cfg(test)]
pub(crate) fn planned_function_clif(m: &Module, fi: u32, level: u32) -> Result<String, Fail> {
    let mut target = make_isa(&crate::Options {
        abi_version: crate::slr1::ABI_VERSION,
        flags: 0,
        opt_level: level,
        reserved: 0,
    })?;
    // The Cranelift text of the F64X2 block code, on any host.
    target.avx = None;
    let f = &m.functions[fi as usize];
    let facts = slot_facts(m);
    let promo = std::rc::Rc::new(plan(m, f, multi_vals(m)));
    let code = RefCell::new(Pieces::default());
    let mut chunks = Chunks::default();
    plan_chunks(m, fi, &target, &code, &mut chunks, &facts, &promo)?;
    let func = build(
        m,
        fi,
        &target,
        FnBody::Whole,
        &chunks,
        &facts,
        &promo,
        &code,
    )?;
    Ok(func.display().to_string())
}

/// The chunks of function `fi` as `Planner` splits them, in Cranelift's
/// text form, for tests of the chunks' code.
#[cfg(test)]
pub(crate) fn chunk_clifs(m: &Module, fi: u32, level: u32) -> Result<Vec<String>, Fail> {
    let mut target = make_isa(&crate::Options {
        abi_version: crate::slr1::ABI_VERSION,
        flags: 0,
        opt_level: level,
        reserved: 0,
    })?;
    // The Cranelift text of the F64X2 block code, on any host.
    target.avx = None;
    let f = &m.functions[fi as usize];
    let facts = slot_facts(m);
    let promo = std::rc::Rc::new(plan(m, f, multi_vals(m)));
    let code = RefCell::new(Pieces::default());
    let mut chunks = Chunks::default();
    plan_chunks(m, fi, &target, &code, &mut chunks, &facts, &promo)?;
    let mut out = Vec::new();
    for (&r, cs) in &chunks.at {
        for c in cs {
            let body = FnBody::Range(r, c.start, c.end);
            let func = build(m, fi, &target, body, &chunks, &facts, &promo, &code)?;
            out.push(func.display().to_string());
        }
    }
    Ok(out)
}

/// Function `fi` as built for a whole-function compile, in Cranelift's
/// text form, for tests of the code's shape.
#[cfg(test)]
pub(crate) fn function_clif(m: &Module, fi: u32, level: u32) -> Result<String, Fail> {
    // The Cranelift text of the F64X2 block code, on any host.
    function_clif_with_avx(m, fi, level, false)
}

/// `function_clif`, with block code that calls AVX kernels when `avx` is
/// set and the host has AVX2 and FMA.
#[cfg(test)]
pub(crate) fn function_clif_with_avx(
    m: &Module,
    fi: u32,
    level: u32,
    avx: bool,
) -> Result<String, Fail> {
    let mut target = make_isa(&crate::Options {
        abi_version: crate::slr1::ABI_VERSION,
        flags: 0,
        opt_level: level,
        reserved: 0,
    })?;
    if !avx {
        target.avx = None;
    }
    let f = &m.functions[fi as usize];
    let facts = slot_facts(m);
    let promo = std::rc::Rc::new(plan(m, f, multi_vals(m)));
    let func = build(
        m,
        fi,
        &target,
        FnBody::Whole,
        &Chunks::default(),
        &facts,
        &promo,
        &RefCell::new(Pieces::default()),
    )?;
    Ok(func.display().to_string())
}

/// `SlotFacts::table_reads`: the scalars whose every writer is an Extract
/// from a Const of `consts` whose elements are all integers that a double
/// holds exactly, with the least and greatest element over those writers.
/// A value that any other op, region argument, function parameter or result
/// writes is left out, so that every read of a value here sees an element of
/// one of its tables. (The Fwd and FwdBwd functions of a model each read the
/// same table into the same value.) Preparation stores a data index (`y[i]`,
/// `g[i]`) this way.
fn table_reads(m: &Module, consts: &HashMap<u32, i64>) -> HashMap<u32, Range> {
    let mut table_range: HashMap<u32, Option<Range>> = HashMap::default();
    // None marks a value with a writer of another kind.
    let mut found: HashMap<u32, Option<Range>> = HashMap::default();
    for r in &m.regions {
        for &a in &r.args {
            found.insert(a, None);
        }
    }
    for f in &m.functions {
        for &v in f.params.iter().chain(f.results.iter()) {
            found.insert(v, None);
        }
    }
    for o in &m.ops {
        let read = if o.kind == op::EXTRACT && o.n_in == 2 && o.n_out == 1 {
            let (base, y) = (m.input(o, 0), m.output(o, 0));
            let range = consts.get(&base).and_then(|&at| {
                *table_range.entry(base).or_insert_with(|| {
                    let n = m.ty(base).len;
                    let xs = m.pool.get(at as usize..(at + n) as usize)?;
                    let ok = |x: f64| x == x.trunc() && x.abs() <= EXACT_F64_INT as f64;
                    if n < 1 || !xs.iter().all(|&x| ok(x)) {
                        return None;
                    }
                    let lo = xs.iter().fold(f64::INFINITY, |a, &x| a.min(x));
                    let hi = xs.iter().fold(f64::NEG_INFINITY, |a, &x| a.max(x));
                    Some((lo as i64, hi as i64))
                })
            });
            (m.ty(y).len == 1)
                .then_some(range)
                .flatten()
                .map(|r| (y, r))
        } else {
            None
        };
        match read {
            Some((y, r)) => {
                let e = found.entry(y).or_insert(Some(r));
                *e = e.map(|(lo, hi)| (lo.min(r.0), hi.max(r.1)));
            }
            None => {
                for k in 0..o.n_out as usize {
                    found.insert(m.output(o, k), None);
                }
            }
        }
    }
    found
        .into_iter()
        .filter_map(|(v, r)| r.map(|r| (v, r)))
        .collect()
}

#[cfg(test)]
thread_local! {
    /// The SIMD block gathers lowered without index checks on this thread.
    static UNCHECKED_SIMD_GATHERS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// The gathers in the SIMD blocks of function `fi` of `m` that skip their
/// index checks, at opt level 2, for tests.
#[cfg(test)]
pub(crate) fn unchecked_simd_gathers(m: &Module, fi: u32) -> usize {
    UNCHECKED_SIMD_GATHERS.with(|n| n.set(0));
    function_clif(m, fi, 2).unwrap();
    UNCHECKED_SIMD_GATHERS.with(|n| n.get())
}

/// `SlotFacts::table_reads` of `m` by value, for tests.
#[cfg(test)]
pub(crate) fn table_read_ranges(m: &Module) -> Vec<(u32, Range)> {
    let mut v: Vec<(u32, Range)> = slot_facts(m).table_reads.into_iter().collect();
    v.sort();
    v
}

/// The values that `sources` reads in place, for tests.
#[cfg(test)]
pub(crate) fn sourced_values(m: &Module) -> Vec<u32> {
    sources(m).into_keys().collect()
}

/// The weighted op count of each region with its nested regions
/// (`region_sizes`), for tests.
#[cfg(test)]
pub(crate) fn region_ops(m: &Module) -> Vec<usize> {
    region_sizes(m)
}

fn slot_facts(m: &Module) -> SlotFacts {
    struct Walk<'a> {
        m: &'a Module,
        visible: HashSet<u32>,
        escapes: HashSet<u32>,
        on_stack: Vec<bool>,
    }
    impl Walk<'_> {
        /// Walks region `r`; the values that it defines are visible in it
        /// and in its nested regions, and nowhere else.
        fn region(&mut self, r: u32, depth: u32) {
            let m = self.m;
            let ri = r as usize;
            if ri >= m.regions.len() || self.on_stack[ri] || depth >= MAX_DEPTH {
                return;
            }
            self.on_stack[ri] = true;
            let mut defined = Vec::new();
            for &a in &m.regions[ri].args {
                if self.visible.insert(a) {
                    defined.push(a);
                }
            }
            for &oi in &m.regions[ri].ops {
                let o = m.ops[oi as usize];
                for k in 0..o.n_in as usize {
                    let v = m.input(&o, k);
                    if !self.visible.contains(&v) {
                        self.escapes.insert(v);
                    }
                }
                for k in 0..o.n_regions as usize {
                    self.region(m.region_of(&o, k), depth + 1);
                }
                for k in 0..o.n_out as usize {
                    let v = m.output(&o, k);
                    if self.visible.insert(v) {
                        defined.push(v);
                    }
                }
            }
            for v in defined {
                self.visible.remove(&v);
            }
            self.on_stack[ri] = false;
        }
    }
    let mut w = Walk {
        m,
        visible: HashSet::default(),
        escapes: HashSet::default(),
        on_stack: vec![false; m.regions.len()],
    };
    for f in &m.functions {
        w.region(f.body, 0);
    }
    let mut in_slot = HashMap::<i64, u32>::default();
    for t in &m.types {
        if t.len == 1 {
            *in_slot.entry(t.off).or_default() += 1;
        }
    }
    let mut op_ctx = vec![NONE; m.ops.len()];
    let mut n_op_ctxs = 0;
    for (k, o) in m.ops.iter().enumerate() {
        if o.kind == op::CALL_KERNEL || o.kind == op::RNG {
            op_ctx[k] = n_op_ctxs;
            n_op_ctxs += 1;
        }
    }
    let consts = fixed_values(m)
        .into_iter()
        .filter_map(|(v, (sp, at))| (sp == Sp::Pool).then_some((v, at)))
        .collect();
    let table_reads = table_reads(m, &consts);

    SlotFacts {
        escapes: w.escapes,
        in_slot,
        sources: sources(m),
        consts,
        table_reads,
        op_ctx,
        n_op_ctxs,
        region_ops: region_sizes(m),
    }
}

/// The scalar `vals` slots that only values defined inside region `body`
/// occupy (not its arguments), none of which escapes its scope
/// (`SlotFacts`). Nothing after `body` reads such a slot.
fn loop_local_slots(m: &Module, facts: &SlotFacts, body: u32) -> HashSet<i64> {
    fn defs(
        m: &Module,
        r: u32,
        args: bool,
        out: &mut HashSet<u32>,
        on_stack: &mut Vec<bool>,
        depth: u32,
    ) {
        let ri = r as usize;
        if ri >= m.regions.len() || on_stack[ri] || depth >= MAX_DEPTH {
            return;
        }
        on_stack[ri] = true;
        if args {
            out.extend(m.regions[ri].args.iter().copied());
        }
        for &oi in &m.regions[ri].ops {
            let o = m.ops[oi as usize];
            for k in 0..o.n_out as usize {
                out.insert(m.output(&o, k));
            }
            for k in 0..o.n_regions as usize {
                defs(m, m.region_of(&o, k), true, out, on_stack, depth + 1);
            }
        }
        on_stack[ri] = false;
    }
    let mut inside = HashSet::default();
    let mut on_stack = vec![false; m.regions.len()];
    defs(m, body, false, &mut inside, &mut on_stack, 0);
    // A slot qualifies when the values defined inside that do not escape
    // are all of its values.
    let mut found = HashMap::<i64, u32>::default();
    let mut spoiled = HashSet::<i64>::default();
    for &v in &inside {
        if (v as usize) >= m.types.len() || m.ty(v).len != 1 {
            continue;
        }
        let slot = m.ty(v).off;
        if facts.escapes.contains(&v) {
            spoiled.insert(slot);
        } else {
            *found.entry(slot).or_default() += 1;
        }
    }
    found
        .into_iter()
        .filter(|(slot, n)| !spoiled.contains(slot) && facts.in_slot.get(slot) == Some(n))
        .map(|(slot, _)| slot)
        .collect()
}

/// The adjoint cell offset of value `v` in function `f`, if it has one.
fn cell_at(f: &crate::slr1::Func, v: u32) -> Option<i64> {
    let c = *f.val_to_adj_cell.get(v as usize)?;
    if c == NONE {
        return None;
    }
    f.adj_cell_offset.get(c as usize).copied()
}

/// The kernel calls (`CALL_KERNEL` and `RNG` ops) in the distinct entry
/// functions outside For and While bodies (see `MAX_STRAIGHT_KERNEL_CALLS`).
/// If arms count, since each holds its own code.
pub(crate) fn straight_kernel_calls(m: &Module) -> usize {
    fn count(m: &Module, r: u32, depth: u32, n: &mut usize) {
        let ri = r as usize;
        if ri >= m.regions.len() || depth >= MAX_DEPTH {
            return;
        }
        for &oi in &m.regions[ri].ops {
            let Some(&o) = m.ops.get(oi as usize) else {
                continue;
            };
            match o.kind {
                op::CALL_KERNEL | op::RNG if !density_pullback(&o) => *n += 1,
                op::FOR | op::WHILE => {}
                _ => {
                    for k in 0..o.n_regions as usize {
                        count(m, m.region_of(&o, k), depth + 1, n);
                    }
                }
            }
        }
    }
    let mut n = 0;
    for (k, &fi) in m.entries.iter().enumerate() {
        if fi == NONE || m.entries[..k].contains(&fi) {
            continue;
        }
        if let Some(f) = m.functions.get(fi as usize) {
            count(m, f.body, 0, &mut n);
        }
    }
    n
}

/// Promoted scalar slots of a `ROLE_FWDBWD` function whose whole body is one
/// scope (see `Promo`) that never cross the function boundary (not
/// parameters, results, escaping values, or aliased slots). They live purely
/// in Cranelift SSA registers with zero loads/stores to `IrFrame::vals` or
/// `IrFrame::adj`.
fn body_local_slots(
    m: &Module,
    f: &crate::slr1::Func,
    promo: &Promo,
    facts: &SlotFacts,
) -> HashSet<(Sp, i64)> {
    if f.role != crate::slr1::ROLE_FWDBWD || promo.slots.is_empty() {
        return HashSet::default();
    }
    let mut io_vals = HashSet::default();
    let mut io_adjs = HashSet::default();
    for &v in f.params.iter().chain(f.results.iter()) {
        io_vals.insert(m.ty(v).off);
        if let Some(at) = cell_at(f, v) {
            io_adjs.insert(at);
        }
    }
    fn collect_defs(
        m: &Module,
        r: u32,
        out: &mut HashMap<i64, u32>,
        on_stack: &mut Vec<bool>,
        depth: u32,
    ) {
        let ri = r as usize;
        if ri >= m.regions.len() || on_stack[ri] || depth >= MAX_DEPTH {
            return;
        }
        on_stack[ri] = true;
        for &a in &m.regions[ri].args {
            let t = m.ty(a);
            if t.len == 1 {
                out.insert(t.off, a);
            }
        }
        for &oi in &m.regions[ri].ops {
            let o = m.ops[oi as usize];
            for k in 0..o.n_out as usize {
                let y = m.output(&o, k);
                let t = m.ty(y);
                if t.len == 1 {
                    out.insert(t.off, y);
                }
            }
            for k in 0..o.n_regions as usize {
                collect_defs(m, m.region_of(&o, k), out, on_stack, depth + 1);
            }
        }
        on_stack[ri] = false;
    }
    let mut def_in_slot = HashMap::<i64, u32>::default();
    let mut on_stack = vec![false; m.regions.len()];
    collect_defs(m, f.body, &mut def_in_slot, &mut on_stack, 0);

    let mut out = HashSet::default();
    for &key in &promo.slots {
        match key.0 {
            Sp::Vals
                if !io_vals.contains(&key.1)
                    && facts.in_slot.get(&key.1) == Some(&1)
                    && def_in_slot
                        .get(&key.1)
                        .is_some_and(|v| !facts.escapes.contains(v)) =>
            {
                out.insert(key);
            }
            Sp::Adj if !io_adjs.contains(&key.1) => {
                out.insert(key);
            }
            _ => {}
        }
    }
    out
}

/// Chooses the promoted slots of function `f` (see `Promo`): every scalar
/// slot that it touches, except those that a value of two or more elements
/// covers and those that an op passes to the runtime by pointer.
fn plan(m: &Module, f: &crate::slr1::Func, multi_vals: Vec<(i64, i64)>) -> Promo {
    struct Scan<'a> {
        m: &'a Module,
        f: &'a crate::slr1::Func,
        touched: HashSet<(Sp, i64)>,
        pinned: HashSet<(Sp, i64)>,
        on_stack: Vec<bool>,
    }
    impl Scan<'_> {
        fn touch(&mut self, v: u32, pin: bool) {
            let t = self.m.ty(v);
            // Longer values' slots are never promoted.
            if t.len != 1 {
                return;
            }
            let set = if pin {
                &mut self.pinned
            } else {
                &mut self.touched
            };
            set.insert((Sp::Vals, t.off));
            if let Some(at) = cell_at(self.f, v) {
                set.insert((Sp::Adj, at));
            }
        }
        fn region(&mut self, r: u32, depth: u32) {
            let ri = r as usize;
            if ri >= self.m.regions.len() || self.on_stack[ri] || depth >= MAX_DEPTH {
                return;
            }
            self.on_stack[ri] = true;
            for &a in &self.m.regions[ri].args {
                self.touch(a, false);
            }
            for &oi in &self.m.regions[ri].ops {
                let o = self.m.ops[oi as usize];
                let pin = passes_pointers(&o);
                for k in 0..o.n_in as usize {
                    self.touch(self.m.input(&o, k), pin);
                }
                for k in 0..o.n_out as usize {
                    self.touch(self.m.output(&o, k), pin);
                }
                // A scalar cell's compensation lives where the cell does.
                // SITE_DIRECT_COMP passes a raw pointer to the compensation
                // cell via ctx.scratch, so pin it instead of promoting it.
                let direct_comp = o.kind == op::CALL_KERNEL
                    && self
                        .m
                        .sites
                        .get(o.aux as usize)
                        .is_some_and(|s| s.opcode == SITE_DIRECT_COMP);
                for (_, len, comp) in fold_targets(self.m, self.f, &o) {
                    if len == 1 {
                        if direct_comp {
                            self.pinned.insert((Sp::Adj, comp));
                        } else {
                            self.touched.insert((Sp::Adj, comp));
                        }
                    }
                }
                for k in 0..o.n_regions as usize {
                    self.region(self.m.region_of(&o, k), depth + 1);
                }
            }
            self.on_stack[ri] = false;
        }
    }
    let mut s = Scan {
        m,
        f,
        touched: HashSet::default(),
        pinned: HashSet::default(),
        on_stack: vec![false; m.regions.len()],
    };
    s.region(f.body, 0);
    let multi_adj = merge_ranges(
        (0..f.val_to_adj_cell.len() as u32)
            .filter(|&v| (v as usize) < m.types.len() && m.ty(v).len >= 2)
            .filter_map(|v| cell_at(f, v).map(|at| (at, at + m.ty(v).len)))
            .collect(),
    );
    let slots = s
        .touched
        .into_iter()
        .filter(|k| !s.pinned.contains(k))
        .filter(|&(sp, slot)| match sp {
            Sp::Vals => !covered(&multi_vals, slot),
            Sp::Adj => slot >= 0 && slot < f.n_adj && !covered(&multi_adj, slot),
            _ => false,
        })
        .collect();
    Promo { slots, multi_vals }
}

/// The cells that kCompensated op `o` of function `f` adds to and that have
/// a compensation cell, as (start, length, compensation start) in `adj`.
fn fold_targets(m: &Module, f: &crate::slr1::Func, o: &Op) -> Vec<(i64, i64, i64)> {
    if o.flags & K_COMPENSATED == 0 || f.comp_cell.is_empty() {
        return Vec::new();
    }
    let dsts: Vec<usize> = match o.kind {
        op::ADJ_ACCUM => match o.sub {
            adj::ASSIGN => vec![],
            adj::BINARY_RULE => (0..2).filter(|k| (o.aux >> (16 + k)) & 1 != 0).collect(),
            adj::TERNARY_RULE => (0..3).filter(|k| (o.aux >> (16 + k)) & 1 != 0).collect(),
            adj::DOT_RULE => (0..2).filter(|k| (o.law >> k) & 1 != 0).collect(),
            _ => vec![0],
        },
        op::CALL_KERNEL => {
            let amask = m.sites.get(o.aux as usize).map_or(0x3F, |s| s.adjoint_mask);
            (0..o.law as usize)
                .filter(|k| (amask >> k) & 1 != 0)
                .collect()
        }
        _ => vec![],
    };
    let mut out = Vec::new();
    for k in dsts.into_iter().filter(|&k| k < o.n_in as usize) {
        let v = m.input(o, k);
        let cell = f.val_to_adj_cell.get(v as usize).copied().unwrap_or(NONE);
        let comp = f.comp_cell.get(cell as usize).copied().unwrap_or(NONE);
        if cell == NONE || comp == NONE {
            continue;
        }
        let (Some(&a), Some(&b)) = (
            f.adj_cell_offset.get(cell as usize),
            f.adj_cell_offset.get(comp as usize),
        ) else {
            continue;
        };
        let t = (a, m.ty(v).len, b);
        if !out.contains(&t) {
            out.push(t);
        }
    }
    out
}

/// Whether region `r` (or a nested one) has a kCompensated TargetAdd: only
/// then does the function keep its own lp_comp (see `build`); without one,
/// adding a zero lp_comp at the return would change nothing.
fn folds_target(m: &Module, r: u32, depth: u32) -> bool {
    if r as usize >= m.regions.len() || depth >= MAX_DEPTH {
        return false;
    }
    m.regions[r as usize].ops.iter().any(|&oi| {
        let o = m.ops[oi as usize];
        (o.kind == op::TARGET_ADD && o.flags & K_COMPENSATED != 0)
            || (0..o.n_regions as usize).any(|k| folds_target(m, m.region_of(&o, k), depth + 1))
    })
}

/// Scalar `vals` slots that region `r` writes: its arguments, its ops'
/// outputs and the same for nested regions.
fn written_scalars(m: &Module, r: u32, out: &mut Vec<i64>, on_stack: &mut Vec<bool>, depth: u32) {
    let ri = r as usize;
    if ri >= m.regions.len() || on_stack[ri] || depth >= MAX_DEPTH {
        return;
    }
    on_stack[ri] = true;
    let scalar = |v: u32| (m.ty(v).len == 1).then_some(m.ty(v).off);
    out.extend(m.regions[ri].args.iter().filter_map(|&a| scalar(a)));
    for &oi in &m.regions[ri].ops {
        let o = m.ops[oi as usize];
        out.extend((0..o.n_out as usize).filter_map(|k| scalar(m.output(&o, k))));
        for k in 0..o.n_regions as usize {
            written_scalars(m, m.region_of(&o, k), out, on_stack, depth + 1);
        }
    }
    on_stack[ri] = false;
}

/// The f64 tape elements that one run of region `r` pushes, when it pushes
/// them with TapePushF64 ops of its own (not of nested regions) and does
/// nothing else with the f64 tape, so that the room for all of them can be
/// reserved when the run starts.
fn f64_pushes(m: &Module, r: u32) -> Option<i64> {
    fn other_use(m: &Module, r: u32, top: bool, k: &mut i64, depth: u32) -> bool {
        if r as usize >= m.regions.len() || depth >= MAX_DEPTH {
            return true;
        }
        for &oi in &m.regions[r as usize].ops {
            let o = m.ops[oi as usize];
            match o.kind {
                op::TAPE_PUSH_F64 if top => {
                    *k += (0..o.n_in as usize)
                        .map(|j| m.ty(m.input(&o, j)).len)
                        .sum::<i64>();
                }
                op::TAPE_PUSH_F64
                | op::TAPE_POP_F64
                | op::TAPE_READ_F64
                | op::INSERT
                | op::CALL_KERNEL
                | op::RNG => return true,
                _ => {}
            }
            for j in 0..o.n_regions as usize {
                if other_use(m, m.region_of(&o, j), false, k, depth + 1) {
                    return true;
                }
            }
        }
        false
    }
    let mut k = 0;
    (!other_use(m, r, true, &mut k, 0) && k > 0).then_some(k)
}

/// Adds to `uses[v]` every time an op of region `r` (or a nested region)
/// reads value `v`.
fn count_uses(m: &Module, r: u32, uses: &mut [u32], on_stack: &mut Vec<bool>, depth: u32) {
    let ri = r as usize;
    if ri >= m.regions.len() || on_stack[ri] || depth >= MAX_DEPTH {
        return;
    }
    on_stack[ri] = true;
    for &oi in &m.regions[ri].ops {
        let o = m.ops[oi as usize];
        for k in 0..o.n_in as usize {
            let u = &mut uses[m.input(&o, k) as usize];
            *u = u.saturating_add(1);
        }
        for k in 0..o.n_regions as usize {
            count_uses(m, m.region_of(&o, k), uses, on_stack, depth + 1);
        }
    }
    on_stack[ri] = false;
}

/// Maximum `n_in` among `PRINT`/`REJECT`/`FATAL_ERROR` ops lowered directly in
/// `body` (skipping child regions that `Lower::region` dispatches via
/// `call_chunk`, since those chunks allocate their own frame).
fn max_msg_in_body(m: &Module, f: &crate::slr1::Func, body: FnBody, chunks: &Chunks) -> i64 {
    fn walk_op(
        m: &Module,
        oi: u32,
        chunks: &Chunks,
        on_stack: &mut [bool],
        depth: u32,
        best: &mut i64,
    ) {
        let Some(&o) = m.ops.get(oi as usize) else {
            return;
        };
        if matches!(o.kind, op::PRINT | op::REJECT | op::FATAL_ERROR) {
            *best = (*best).max(o.n_in as i64);
        }
        for k in 0..o.n_regions as usize {
            walk_region(m, m.region_of(&o, k), chunks, on_stack, depth + 1, best);
        }
    }
    fn walk_region(
        m: &Module,
        r: u32,
        chunks: &Chunks,
        on_stack: &mut [bool],
        depth: u32,
        best: &mut i64,
    ) {
        let ri = r as usize;
        if ri >= m.regions.len() || on_stack[ri] || depth >= MAX_DEPTH || chunks.at.contains_key(&r)
        {
            return;
        }
        on_stack[ri] = true;
        for &oi in &m.regions[ri].ops {
            walk_op(m, oi, chunks, on_stack, depth, best);
        }
        on_stack[ri] = false;
    }
    let mut on_stack = vec![false; m.regions.len()];
    let mut best = 0i64;
    match body {
        FnBody::Whole => walk_region(m, f.body, chunks, &mut on_stack, 0, &mut best),
        FnBody::Range(r, start, end) => {
            if let Some(reg) = m.regions.get(r as usize) {
                on_stack[r as usize] = true;
                for &oi in &reg.ops[start.min(reg.ops.len())..end.min(reg.ops.len())] {
                    walk_op(m, oi, chunks, &mut on_stack, 0, &mut best);
                }
            }
        }
    }
    best
}

/// Weighted op cost for `region_sizes`: wide variadic
/// ops (`PRINT`/`REJECT`/`FATAL_ERROR`, `TAPE_*_F64`, `CONCAT`, `CALL_KERNEL`,
/// `RNG`) scale with their emitted instruction cost per operand so a function
/// of many wide ops cannot bypass `Planner` chunking.
fn op_weight(o: &Op) -> usize {
    match o.kind {
        op::TAPE_PUSH_F64 => 1 + 4 * (o.n_in as usize),
        op::TAPE_POP_F64 | op::TAPE_READ_F64 => 1 + (o.n_out as usize),
        op::PRINT | op::REJECT | op::FATAL_ERROR => 1 + (o.n_in as usize),
        op::CONCAT | op::CALL_KERNEL | op::RNG => 1 + (o.n_in as usize + o.n_out as usize) / 4,
        _ => 1,
    }
}

/// The weighted op count (`op_weight`) of every region of `m` with its
/// nested regions, each region scanned once. A region that contains itself,
/// names a region that does not exist, or has regions nested `MAX_DEPTH` or
/// more levels below it (which lowering rejects) counts as `usize::MAX`, so
/// every loop and body around it may be split.
///
/// The walk keeps its own stack, and a region's result depends only on the
/// regions below it, never on the path that first reached it. So an
/// unreferenced chain of regions cannot make a shallow region that it leads
/// into look too deep.
fn region_sizes(m: &Module) -> Vec<usize> {
    #[derive(Clone, Copy)]
    enum State {
        New,
        Open,
        /// Weighted ops and the number of levels nested below the region;
        /// `u32::MAX` levels marks a cycle or a missing region.
        Done(usize, u32),
    }
    let n = m.regions.len();
    // Each region's own weight and the regions that its ops nest, in order.
    let mut own = vec![0usize; n];
    let mut kids: Vec<Vec<u32>> = vec![Vec::new(); n];
    for r in 0..n {
        for &oi in &m.regions[r].ops {
            let Some(o) = m.ops.get(oi as usize) else {
                continue;
            };
            own[r] = own[r].saturating_add(op_weight(o));
            for k in 0..o.n_regions as usize {
                kids[r].push(m.region_of(o, k));
            }
        }
    }
    let mut state = vec![State::New; n];
    // Open regions, each with the index of its next child to visit.
    let mut stack: Vec<(usize, usize)> = Vec::new();
    for root in 0..n {
        if !matches!(state[root], State::New) {
            continue;
        }
        state[root] = State::Open;
        stack.push((root, 0));
        while let Some(top) = stack.last_mut() {
            let (r, next) = *top;
            if let Some(&c) = kids[r].get(next) {
                top.1 += 1;
                if let Some(State::New) = state.get(c as usize) {
                    state[c as usize] = State::Open;
                    stack.push((c as usize, 0));
                }
                continue;
            }
            stack.pop();
            let (mut size, mut height) = (own[r], 0u32);
            for &c in &kids[r] {
                let (cs, ch) = match state.get(c as usize) {
                    Some(&State::Done(cs, ch)) => (cs, ch.saturating_add(1)),
                    // An open child is still on the stack, so it contains
                    // `r` (a cycle); a child past the end does not exist.
                    _ => (usize::MAX, u32::MAX),
                };
                size = size.saturating_add(cs);
                height = height.max(ch);
            }
            state[r] = State::Done(size, height);
        }
    }
    state
        .into_iter()
        .map(|s| match s {
            State::Done(size, height) if height < MAX_DEPTH => size,
            _ => usize::MAX,
        })
        .collect()
}

// ---- lowering --------------------------------------------------------------

/// Plain data access: aligned, never traps.
fn mem() -> MemFlagsData {
    MemFlagsData::trusted()
}
/// A frame field that does not change while generated code runs.
fn fixed() -> MemFlagsData {
    MemFlagsData::trusted()
        .with_readonly(true)
        .with_can_move(true)
}

/// Which array a `Mem` addresses. Slots of `IrFrame::vals` and
/// `IrFrame::adj` may live in Cranelift variables (see `Promo`); other
/// memory is always addressed directly. `Pool` and `Data` hold the values
/// that `SlotFacts::sources` reads in place; generated code never writes
/// them.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
enum Sp {
    Other,
    Vals,
    Adj,
    Pool,
    Data,
}

/// Doubles at `base + 8 * off`. `len` is the number of elements that the
/// access may reach from `off`; `sp` says which array `off` indexes.
#[derive(Clone, Copy)]
struct Mem {
    base: Value,
    off: i64,
    len: i64,
    sp: Sp,
}

impl Mem {
    /// Memory that is never promoted (pool, data, tape, stack).
    fn raw(base: Value, off: i64) -> Mem {
        Mem {
            base,
            off,
            len: i64::MAX,
            sp: Sp::Other,
        }
    }
    /// The elements from `k` on.
    fn shift(self, k: i64) -> Mem {
        Mem {
            off: self.off + k,
            len: self.len - k,
            ..self
        }
    }
}

/// An inclusive range that a native integer shadow is known to lie in.
type Range = (i64, i64);
const FULL_I64: Range = (i64::MIN, i64::MAX);
const FULL_I32: Range = (i32::MIN as i64, i32::MAX as i64);
/// Largest magnitude whose every integer a double holds exactly.
const EXACT_F64_INT: i64 = 1 << 53;

/// Per-function facts that decide which slots live in variables.
///
/// A scalar slot is promoted when no value of two or more elements covers it
/// (so every access names it at a constant index) and no kernel gets a
/// pointer to it. Its variable stands for the slot only inside a promotion
/// scope: code that one Cranelift function runs and that calls no chunk
/// (`Chunks::calls`), so no variable is live across a chunk call and a chunk
/// starts from memory as the interpreter leaves it. A function body or a
/// chunk that calls no chunk is one scope (`Lower::enter_scope`); elsewhere
/// each outermost loop that calls none is one (`Lower::lower_loop`), and the
/// rest reads and writes memory. Size decides only where chunks end: a loop
/// or body that `Planner` splits keeps its scalars in variables inside each
/// chunk, and its values cross a chunk boundary through memory, as they would
/// across the call anyway.
///
/// A loop scope's preheader loads the variables of the promoted slots that
/// it touches. A body or chunk scope loads each one just before the first op
/// of its own region that touches it, and leaves in memory the slots that a
/// single op without regions touches alone. Inside a scope, a write outside
/// every loop scope stores the slot at once; a write inside a loop marks the
/// slot dirty, and the loop stores its dirty slots once per iteration. So
/// at every loop iteration boundary, at the exit of a scope and at the
/// return, memory holds what the interpreter would have written, except in
/// slots that nothing after the loop reads (`Lower::local_slots`): their
/// values die with the loop body that defines them, and the loop never
/// stores them. Failing paths leave promoted slots stale: a failed call's
/// values are not used.
///
/// A scope may call kernels: a kernel reads and writes only its operands,
/// which are pinned to memory, so the variables of the other slots stay
/// valid across the call (register allocation spills the ones that a call
/// clobbers).
#[derive(Default)]
struct Promo {
    slots: HashSet<(Sp, i64)>,
    /// Sorted, disjoint `[start, end)` ranges of `vals` covered by a value
    /// of two or more elements.
    multi_vals: Vec<(i64, i64)>,
}

fn covered(ranges: &[(i64, i64)], slot: i64) -> bool {
    let k = ranges.partition_point(|r| r.1 <= slot);
    k < ranges.len() && ranges[k].0 <= slot
}

fn merge_ranges(mut r: Vec<(i64, i64)>) -> Vec<(i64, i64)> {
    r.sort_unstable();
    let mut out: Vec<(i64, i64)> = Vec::with_capacity(r.len());
    for (a, b) in r {
        match out.last_mut() {
            Some(last) if a <= last.1 => last.1 = last.1.max(b),
            _ => out.push((a, b)),
        }
    }
    out
}

/// The loads that a body or chunk scope (`Lower::enter_scope`) has yet to
/// make: per op of its region from `start` on, the promoted slots to load
/// just before it, so that no variable lives longer than it must.
struct Pending {
    region: u32,
    start: usize,
    loads: Vec<Vec<(Sp, i64)>>,
}

/// One level of region nesting during lowering.
struct Scope {
    /// A loop body defers storing its dirty slots until `flush_loop` (once
    /// on the post-loop exit block for counted loops, or per-iteration for
    /// `While`); a non-loop scope (`If` arm, etc.) stores its dirty slots
    /// when it ends so joins and loops do not carry arm-only slots.
    is_loop: bool,
    /// The loop body region of a `For` loop (or `NONE`).
    body: u32,
    /// Promoted slots written since the last store, in first-write order.
    dirty: Vec<(Sp, i64)>,
    dirty_set: HashSet<(Sp, i64)>,
    /// Promoted `Adj` keys live in SSA across a counted loop's backedge that
    /// may be written later in the body than a failing check/callout, so cold
    /// failure edges must flush them even before their first body write.
    fail_adj_keys: Vec<(Sp, i64)>,
    /// Slots given an integer shadow fact in this scope.
    marked: Vec<i64>,
}

/// What `ctx_fill` stored: the operand descriptors, and per input whether
/// it receives an adjoint.
#[derive(Default)]
struct CtxShape {
    ins: Vec<(Value, i64)>,
    in_adj: Vec<(Value, i64)>,
    adj_live: Vec<bool>,
}

/// A backward kernel call's input count n and output count k: its operands
/// are the original inputs (n), their primals (n), the original outputs (k)
/// and their primals (k), with n = law.
fn kernel_arity(oi: u32, o: &Op) -> Result<(usize, usize), Fail> {
    let n = o.law as usize;
    if n > 6 {
        return bad(oi, o, "a kernel takes at most 6 inputs");
    }
    let rest = (o.n_in as usize).checked_sub(2 * n).unwrap_or(1);
    if !rest.is_multiple_of(2) || rest < 2 {
        return bad(oi, o, "backward operands are not 2n + 2k");
    }
    Ok((n, rest / 2))
}

/// An element index, constant or computed.
#[derive(Clone, Copy)]
enum Ix {
    C(i64),
    D(Value),
}

struct Lower<'a, 'b> {
    b: FunctionBuilder<'b>,
    m: &'a Module,
    f: &'a crate::slr1::Func,
    fn_idx: u32,
    o: FrameOffsets,
    frame: Value,
    sigs: Sigs,
    native_round: bool,
    native_fma: bool,
    /// AVX block kernels' ABI, when they are on (`avx_block.rs`).
    avx: Option<Abi>,
    /// The code buffer, where AVX block kernels are placed.
    code: &'a RefCell<Pieces>,
    on_stack: Vec<bool>,
    depth: u32,
    /// Stack buffer for message text, and its size.
    msg_slot: Option<(cranelift_codegen::ir::StackSlot, u32)>,
    /// Reusable stack buffer for `message_op` operand arrays, and its size.
    msg_args_slot: Option<(cranelift_codegen::ir::StackSlot, u32)>,
    /// Maximum `n_in` among `PRINT`/`REJECT`/`FATAL_ERROR` ops in this `FnBody`.
    max_msg_in: i64,
    /// Scratch for callout results (`tmp_slot`).
    tmp: Option<cranelift_codegen::ir::StackSlot>,
    fail: Block,
    uses_adj: bool,
    /// While lowering a kCompensated op: the cells that it adds to and that
    /// have a compensation cell, as (start, length, compensation start).
    folds: Vec<(i64, i64, i64)>,
    /// The condition of each `bool_f64` result, so that `nonzero` of one
    /// tests the condition and not the double. A value's condition is
    /// defined before it, so it dominates every use of the value.
    bools: HashMap<Value, Value>,
    promo: std::rc::Rc<Promo>,
    /// Promoted scalar slots that never cross the function boundary (a
    /// `ROLE_FWDBWD` function whose whole body is one scope): initialized to
    /// 0.0 in registers and never loaded from or stored to `IrFrame::vals` /
    /// `IrFrame::adj`.
    body_local: HashSet<(Sp, i64)>,
    /// The loads of a body or chunk scope (`enter_scope`).
    pending: Option<Pending>,
    /// Promoted slots that the scope of `enter_scope` leaves in memory.
    memory_slots: HashSet<(Sp, i64)>,
    /// Variables of promoted slots.
    vars: HashMap<(Sp, i64), Variable>,
    /// Native i64 shadows of integer-valued `vals` slots. `marks[slot]`
    /// holds where the current value of a slot's shadow is exact: the slot's
    /// double equals the shadow rounded to a double, and the shadow lies in
    /// the range. A slot without a mark has no usable shadow here.
    shadows: HashMap<i64, Variable>,
    marks: HashMap<i64, Range>,
    scopes: Vec<Scope>,
    /// Scalar `vals` slots that a region (with its nested regions) writes.
    written: HashMap<u32, std::rc::Rc<Vec<i64>>>,
    /// The f64 tape's data, top, cap and cursor fields, held in variables.
    tape: [(u32, Variable); 4],
    tape_used: bool,
    /// Writes of a deferred Select arm (see `lazy_select`): they define the
    /// variables only (deferred chain values do not escape their scope).
    ghost: bool,
    /// Whether opt-level > 0 optimizations (lazy Selects, FOR_BLOCK loops
    /// as SIMD blocks) are on.
    opt: bool,
    /// Skip `AdjAccum::Index` during reg-fused overflow scalar replay (the
    /// 64-lane vector loop already applied indexed writes).
    skip_adj_index: bool,
    /// The f64 pushes of the current loop body have their room reserved at
    /// the start of the iteration (see `f64_pushes`).
    reserved_ahead: bool,
    /// Uses of each value in this function, and the number of scalar values
    /// in each slot, counted on first need.
    uses: Option<(Vec<u32>, HashMap<i64, u32>)>,
    lazy_plans: HashMap<u32, std::rc::Rc<LazyPlan>>,
    /// Promotion scopes around the current point (see `Promo`).
    promo_depth: u32,
    /// One-element cells that a loop of `each_held` keeps in variables,
    /// as a promotion scope keeps its promoted slots.
    held: Vec<(Sp, i64)>,
    /// One-element values that a loop of `each_held` only reads, by slot:
    /// read once before the loop, so that `ld_raw` gives this value.
    fixed: HashMap<(Sp, i64), Value>,
    /// The length of `scopes` when the outermost promotion scope was
    /// entered. Only the scopes above it defer the stores of promoted slots:
    /// code after a loop scope reads its slots from memory, even when a loop
    /// that calls a chunk encloses it.
    promo_base: usize,
    /// The chunks of this function's regions (see `compile`).
    chunks: &'a Chunks,
    facts: &'a SlotFacts,
    /// Within a SIMD block: the gathers that need no index checks (see
    /// `unchecked_table_gathers`).
    unchecked_gathers: HashSet<u32>,
    /// Loop bodies being unrolled (`lower_for_body`), outermost first, with
    /// the length of `scopes` at each.
    unrolled: Vec<(u32, usize)>,
    /// Per loop body, the slots that `local_slots` finds.
    local_slots: HashMap<u32, std::rc::Rc<HashSet<i64>>>,
    /// The address of the code buffer, the second argument.
    code_base: Value,
}

type Body<'c, 'a, 'b> = dyn FnMut(&mut Lower<'a, 'b>, Ix) -> Result<(), Fail> + 'c;

impl<'a, 'b> Lower<'a, 'b> {
    // ---- frame and memory ----

    fn field(&mut self, off: u32) -> Value {
        self.b.ins().load(PTR, fixed(), self.frame, off as i32)
    }
    /// The f64 tape fields that generated code keeps in variables, which
    /// `compile_fn` declares up front and loads on entry when any is used.
    /// Only TAPE_GROW and kernels read or change them behind its back, so
    /// the top and cursor (the fields that generated code writes) are
    /// stored before those callouts and all four are reloaded after them.
    /// The top and cursor are stored again on return and on failure.
    fn tape_var(&mut self, off: u32) -> Option<Variable> {
        let v = self.tape.iter().find(|t| t.0 == off)?.1;
        self.tape_used = true;
        Some(v)
    }
    fn load_i64(&mut self, off: u32) -> Value {
        match self.tape_var(off) {
            Some(v) => self.b.use_var(v),
            None => self.b.ins().load(I64, mem(), self.frame, off as i32),
        }
    }
    fn store_i64(&mut self, x: Value, off: u32) {
        match self.tape_var(off) {
            Some(v) => self.b.def_var(v, x),
            None => {
                self.b.ins().store(mem(), x, self.frame, off as i32);
            }
        }
    }
    /// Stores the tape top and cursor variables into the frame.
    fn sync_tape(&mut self) {
        self.tape_used = true;
        for (off, v) in [
            (self.o.tape_f64_top, self.tape[1].1),
            (self.o.tape_f64_cursor, self.tape[3].1),
        ] {
            let x = self.b.use_var(v);
            self.b.ins().store(mem(), x, self.frame, off as i32);
        }
    }
    /// Reloads the tape variables after a callout that may change them.
    fn reload_tape(&mut self) {
        for k in 0..self.tape.len() {
            let (off, v) = self.tape[k];
            let x = self.b.ins().load(I64, mem(), self.frame, off as i32);
            self.b.def_var(v, x);
        }
    }
    fn len(&self, v: u32) -> i64 {
        self.m.ty(v).len
    }
    fn vm(&mut self, v: u32) -> Mem {
        let t = *self.m.ty(v);
        if let Some(&(sp, off)) = self.facts.sources.get(&v) {
            let base = self.field(if sp == Sp::Pool {
                self.o.pool
            } else {
                self.o.data
            });
            return Mem {
                base,
                off,
                len: t.len,
                sp,
            };
        }
        let base = self.field(self.o.vals);
        Mem {
            base,
            off: t.off,
            len: t.len,
            sp: Sp::Vals,
        }
    }
    /// `vals` slots `[off, off + len)`.
    fn vals_at(&mut self, off: i64, len: i64) -> Mem {
        let base = self.field(self.o.vals);
        Mem {
            base,
            off,
            len,
            sp: Sp::Vals,
        }
    }
    /// `[off, off + len)` of `vals`, the pool or the data (`sp`).
    fn space_at(&mut self, sp: Sp, off: i64, len: i64) -> Mem {
        let field = match sp {
            Sp::Pool => self.o.pool,
            Sp::Data => self.o.data,
            _ => return self.vals_at(off, len),
        };
        let base = self.field(field);
        Mem { base, off, len, sp }
    }
    /// Pointer to the first slot of value `v`.
    fn vptr(&mut self, v: u32) -> Value {
        if self.facts.sources.contains_key(&v) {
            let m = self.vm(v);
            return self.mem_ptr(m);
        }
        let base = self.field(self.o.vals);
        self.b.ins().iadd_imm_s(base, self.m.ty(v).off * 8)
    }
    fn has_cell(&self, v: u32) -> bool {
        self.f
            .val_to_adj_cell
            .get(v as usize)
            .is_some_and(|&c| c != NONE)
    }
    /// The adjoint cell of `v` (the interpreter's `C`), whose extent must
    /// hold the value.
    fn cell(&mut self, oi: u32, o: &Op, v: u32) -> Result<Mem, Fail> {
        if !self.has_cell(v) {
            return bad(oi, o, format!("value {v} has no adjoint cell"));
        }
        let c = self.f.val_to_adj_cell[v as usize] as usize;
        let Some(&at) = self.f.adj_cell_offset.get(c) else {
            return bad(oi, o, format!("adjoint cell {c} does not exist"));
        };
        if at < 0 || at + self.len(v) > self.f.n_adj {
            return bad(oi, o, format!("adjoint cell {c} lies outside n_adj"));
        }
        self.uses_adj = true;
        let base = self.field(self.o.adj);
        Ok(Mem {
            base,
            off: at,
            len: self.len(v),
            sp: Sp::Adj,
        })
    }
    fn cell_ptr(&mut self, oi: u32, o: &Op, v: u32) -> Result<Value, Fail> {
        let c = self.cell(oi, o, v)?;
        Ok(self.b.ins().iadd_imm_s(c.base, c.off * 8))
    }
    fn addr(&mut self, m: Mem, i: Ix) -> (Value, i32) {
        let (base, bytes) = match i {
            Ix::C(c) => (m.base, (m.off + c) * 8),
            Ix::D(v) => {
                // `x + c` addresses as `x` with c in the offset, so the
                // elements near one index share its address arithmetic.
                let (x, c) = self.split_offset(v);
                let sh = self.b.ins().ishl_imm_s(x, 3);
                (self.b.ins().iadd(m.base, sh), (m.off + c) * 8)
            }
        };
        match i32::try_from(bytes) {
            Ok(b) => (base, b),
            Err(_) => (self.b.ins().iadd_imm_s(base, bytes), 0),
        }
    }
    /// `v` as `(x, c)` with `v = x + c`, when an iadd of a constant
    /// defines it; otherwise `(v, 0)`.
    fn split_offset(&self, v: Value) -> (Value, i64) {
        let dfg = &self.b.func.dfg;
        let def = |v: Value| match dfg.value_def(v) {
            ValueDef::Result(inst, 0) => Some(dfg.insts[inst]),
            _ => None,
        };
        if let Some(InstructionData::Binary {
            opcode: Opcode::Iadd,
            args: [x, k],
        }) = def(v)
        {
            if let Some(InstructionData::UnaryImm {
                opcode: Opcode::Iconst,
                imm,
            }) = def(k)
            {
                return (x, imm.bits());
            }
        }
        (v, 0)
    }
    /// The slot that element `i` of `m` names, when it is a promoted one.
    /// A dynamic index into a one-element extent can only be 0: every
    /// dynamic index is checked against its extent before use.
    fn slot_of(&self, m: Mem, i: Ix) -> Option<(Sp, i64)> {
        if !matches!(m.sp, Sp::Vals | Sp::Adj) || (self.promo_depth == 0 && self.held.is_empty()) {
            return None;
        }
        let slot = match i {
            Ix::C(c) => m.off + c,
            Ix::D(_) if m.len == 1 => m.off,
            Ix::D(_) => return None,
        };
        let key = (m.sp, slot);
        let promoted = self.promo_depth > 0
            && self.promo.slots.contains(&key)
            && !self.memory_slots.contains(&key);
        (promoted || self.held.contains(&key)).then_some(key)
    }
    fn var_of(&mut self, key: (Sp, i64)) -> Variable {
        if let Some(&v) = self.vars.get(&key) {
            return v;
        }
        let v = self.b.declare_var(F64);
        self.vars.insert(key, v);
        v
    }
    fn mem_has_promoted(&self, m: Mem, n: i64) -> bool {
        if !matches!(m.sp, Sp::Vals | Sp::Adj) {
            return false;
        }
        let lo = m.off;
        let hi = m.off + n;
        if self.promo_depth > 0 {
            let here = |&(sp, s): &(Sp, i64)| {
                sp == m.sp
                    && s >= lo
                    && s < hi
                    && self.promo.slots.contains(&(sp, s))
                    && !self.memory_slots.contains(&(sp, s))
            };
            let hit = if (n.max(0) as usize) < self.promo.slots.len() {
                (lo..hi).map(|s| (m.sp, s)).any(|k| here(&k))
            } else {
                self.promo.slots.iter().any(here)
            };
            if hit {
                return true;
            }
        }
        self.held
            .iter()
            .any(|&(sp, s)| sp == m.sp && s >= lo && s < hi)
    }

    /// The address of a promoted slot, for loading or storing it.
    fn slot_addr(&mut self, key: (Sp, i64)) -> (Value, i32) {
        let base = self.field(if key.0 == Sp::Adj {
            self.o.adj
        } else {
            self.o.vals
        });
        let m = Mem {
            base,
            off: key.1,
            len: 1,
            sp: Sp::Other,
        };
        self.addr(m, Ix::C(0))
    }
    /// Element `i` of `m`. Inside a kCompensated op, a cell that the op adds
    /// to and that has a compensation cell reads as -0.0: the op's rule
    /// then computes its term from -0.0, and `st` folds the term in.
    fn ld(&mut self, m: Mem, i: Ix) -> Value {
        if self.fold_comp(m).is_some() {
            return self.fconst(-0.0);
        }
        self.ld_raw(m, i)
    }
    fn ld_raw(&mut self, m: Mem, i: Ix) -> Value {
        // The pool is known when the module compiles.
        if let (Sp::Pool, Ix::C(c)) = (m.sp, i) {
            if let Some(&x) = self.m.pool.get((m.off + c) as usize) {
                return self.fconst(x);
            }
        }
        if !self.fixed.is_empty() {
            let slot = match i {
                Ix::C(c) => Some(m.off + c),
                Ix::D(_) if m.len == 1 => Some(m.off),
                Ix::D(_) => None,
            };
            if let Some(&x) = slot.and_then(|s| self.fixed.get(&(m.sp, s))) {
                return x;
            }
        }
        if let Some(key) = self.slot_of(m, i) {
            let v = self.var_of(key);
            return self.b.use_var(v);
        }
        let (p, k) = self.addr(m, i);
        self.b.ins().load(F64, mem(), p, k)
    }
    /// Stores `x` into element `i` of `m`; inside a kCompensated op, adds the
    /// term `x` to a cell that has a compensation cell (`fold_add`).
    fn st(&mut self, m: Mem, i: Ix, x: Value) {
        if let Some(comp) = self.fold_comp(m) {
            self.fold_add(m, comp, i, x);
            return;
        }
        self.st_raw(m, i, x)
    }
    fn st_raw(&mut self, m: Mem, i: Ix, x: Value) {
        debug_assert!(
            !matches!(m.sp, Sp::Pool | Sp::Data),
            "a store to a value read from its source"
        );
        debug_assert!(
            !matches!(i, Ix::C(c) if self.fixed.contains_key(&(m.sp, m.off + c))),
            "a store to a value that `each_held` reads once"
        );
        if m.sp == Sp::Vals && !self.marks.is_empty() {
            match i {
                Ix::C(c) => self.unmark(m.off + c),
                Ix::D(_) if m.len == 1 => self.unmark(m.off),
                // Slots that a longer value covers never have a mark.
                Ix::D(_) => {}
            }
        }
        if let Some(key) = self.slot_of(m, i) {
            let v = self.var_of(key);
            self.b.def_var(v, x);
            // A held cell is stored once, after its loop (`each_holding`); a
            // body-local slot lives purely in SSA registers.
            if self.ghost || self.held.contains(&key) || self.body_local.contains(&key) {
                return;
            }
            let base = self.promo_base;
            // Inside a loop, a write is stored when the innermost scope
            // around it ends: a trip, or an arm (`pop_scope`).
            let target = if self.scopes[base..].iter().any(|s| s.is_loop) {
                self.scopes[base..].last_mut()
            } else {
                None
            };
            match target {
                Some(s) => {
                    if s.dirty_set.insert(key) {
                        s.dirty.push(key);
                    }
                }
                None => {
                    if self.unrolled_local(key) {
                        return;
                    }
                    let (p, k) = self.addr(m, i);
                    self.b.ins().store(mem(), x, p, k);
                }
            }
            return;
        }
        let (p, k) = self.addr(m, i);
        self.b.ins().store(mem(), x, p, k);
    }
    /// The compensation of cell memory `m` while lowering a kCompensated op
    /// that adds to it (`Lower::folds`), or None.
    fn fold_comp(&self, m: Mem) -> Option<Mem> {
        if m.sp != Sp::Adj || self.folds.is_empty() {
            return None;
        }
        let &(start, len, comp) = self
            .folds
            .iter()
            .find(|&&(start, len, _)| m.off >= start && m.off < start + len)?;
        let _ = len;
        Some(Mem {
            off: comp + (m.off - start),
            ..m
        })
    }
    /// The interpreter's fold_add: c[i] += x with Knuth's two-sum, the
    /// rounding error added to e[i] while the sum stays finite.
    fn fold_add(&mut self, c: Mem, e: Mem, i: Ix, x: Value) {
        let cv = self.ld_raw(c, i);
        let ev = self.ld_raw(e, i);
        let (sum, ev) = self.two_sum(cv, x, ev);
        self.st_raw(e, i, ev);
        self.st_raw(c, i, sum);
    }
    /// (c + x, e + the rounding error of c + x), recovering the exact scaled
    /// error on a cold path when `sum - c` overflows near `DBL_MAX`, or leaving
    /// `e` unchanged when `c + x` is not finite.
    fn two_sum(&mut self, c: Value, x: Value, e: Value) -> (Value, Value) {
        let sum = self.b.ins().fadd(c, x);
        let x_part = self.b.ins().fsub(sum, c);
        let c_part = self.b.ins().fsub(sum, x_part);
        let dc = self.b.ins().fsub(c, c_part);
        let dx = self.b.ins().fsub(x, x_part);
        let err_fast = self.b.ins().fadd(dc, dx);
        let zz = self.b.ins().fsub(sum, sum);
        let fin_s = self.b.ins().fcmp(FloatCC::Equal, zz, zz);
        let ez = self.b.ins().fsub(err_fast, err_fast);
        let not_fin_e = self.b.ins().fcmp(FloatCC::NotEqual, ez, ez);
        let need_scale = self.b.ins().band(fin_s, not_fin_e);
        let err_var = self.b.declare_var(F64);
        self.b.def_var(err_var, err_fast);
        let cold = self.b.create_block();
        let join = self.b.create_block();
        self.b.set_cold_block(cold);
        self.b.ins().brif(need_scale, cold, &[], join, &[]);
        self.b.switch_to_block(cold);
        let half = self.fconst(0.5);
        let two = self.fconst(2.0);
        let c2 = self.b.ins().fmul(c, half);
        let x2 = self.b.ins().fmul(x, half);
        let s2 = self.b.ins().fmul(sum, half);
        let xp2 = self.b.ins().fsub(s2, c2);
        let cp2 = self.b.ins().fsub(s2, xp2);
        let dc2 = self.b.ins().fsub(c2, cp2);
        let dx2 = self.b.ins().fsub(x2, xp2);
        let err2 = self.b.ins().fadd(dc2, dx2);
        let err_scaled = self.b.ins().fmul(err2, two);
        self.b.def_var(err_var, err_scaled);
        self.b.ins().jump(join, &[]);
        self.b.switch_to_block(join);
        let err = self.b.use_var(err_var);
        let e2 = self.b.ins().fadd(e, err);
        let e2 = self.b.ins().select(fin_s, e2, e);
        (sum, e2)
    }
    /// `x` as a new SSA value: `x + -0.0`. Under round to nearest this keeps
    /// the bits of every finite value, of +0.0 and -0.0 and of both
    /// infinities; it quiets a signaling NaN, and the JIT comparisons accept
    /// any NaN for a NaN. A serial lane loop that starts from a promoted
    /// cell's variable and writes its result back to that variable shares
    /// one live range with it. When the variable is live across a call, as
    /// in a block loop that calls a block math function, that live range
    /// sits in a spill slot on x86-64, where no float register survives a
    /// call, and every lane then loads and stores the accumulator. Copying
    /// the value on the way into and out of the lane loop gives the loop's
    /// own values a live range without the call, and they stay in registers.
    fn split_live_range(&mut self, x: Value) -> Value {
        let nz = self.fconst(-0.0);
        self.b.ins().fadd(x, nz)
    }
    /// `x` as a new value that the optimizer can neither merge with another
    /// value nor move: a volatile store to the scratch slot and a volatile
    /// load back, which alias analysis never forwards or removes. Unlike
    /// `split_live_range`, two copies of one value stay two values.
    fn opaque_copy(&mut self, x: Value) -> Value {
        let slot = self.tmp_slot();
        let p = self.b.ins().stack_addr(PTR, slot, 0);
        let mut flags = MemFlagsData::new();
        flags.set_notrap();
        flags.set_volatile(true);
        self.b.ins().store(flags, x, p, 0);
        self.b.ins().load(F64, flags, p, 0)
    }
    /// Whether an instruction made since the function had `start`
    /// instructions is a call in a block that is not cold. Cold blocks run
    /// rarely, so a spill around their calls costs little.
    fn calls_since(&self, start: usize) -> bool {
        use cranelift_codegen::entity::EntityRef;
        let f = &self.b.func;
        (start..f.dfg.num_insts()).map(Inst::new).any(|i| {
            f.dfg.insts[i].opcode().is_call()
                && f.layout.inst_block(i).is_some_and(|b| !f.layout.is_cold(b))
        })
    }
    /// The scalar in cell `c`, for an accumulator that a loop carries in a
    /// variable of its own: a copy (`split_live_range`) when `split` is set
    /// (the block stages make calls) and a promoted variable holds the cell.
    fn ld_split(&mut self, c: Mem, split: bool) -> Value {
        let x = self.ld(c, Ix::C(0));
        if split && self.slot_of(c, Ix::C(0)).is_some() {
            self.split_live_range(x)
        } else {
            x
        }
    }
    /// Stores such an accumulator back into cell `c`, as `ld_split` read it.
    fn st_split(&mut self, c: Mem, x: Value, split: bool) {
        let x = if split && self.slot_of(c, Ix::C(0)).is_some() {
            self.split_live_range(x)
        } else {
            x
        };
        self.st(c, Ix::C(0), x);
    }
    /// A buffer of `n` doubles of -0.0 above the f64 tape's top, for a
    /// callout that adds into a cell which a kCompensated op folds into (the
    /// interpreter's fold_begin). Nothing is pushed: the top stays.
    fn fold_buffer(&mut self, n: i64) -> Result<Value, Fail> {
        let o_ = self.o;
        let start = self.load_i64(o_.tape_f64_top);
        let need = self.b.ins().iadd_imm_s(start, n);
        self.reserve(0, need)?;
        let data = self.field_mut(o_.tape_f64);
        let sh = self.b.ins().ishl_imm_s(start, 3);
        let base = self.b.ins().iadd(data, sh);
        let buf = Mem::raw(base, 0);
        self.each(n, &mut |l, i| {
            let z = l.fconst(-0.0);
            l.st(buf, i, z);
            Ok(())
        })?;
        Ok(base)
    }
    /// Folds buf[k] into c[at + k] for k in [0, n), in order (the
    /// interpreter's fold_end); `at` 0 when None.
    fn fold_from(&mut self, buf: Value, c: Mem, at: Option<Value>, n: i64) -> Result<(), Fail> {
        let src = Mem::raw(buf, 0);
        self.each(n, &mut |l, k| {
            let x = l.ld(src, k);
            let i = match at {
                None => k,
                Some(a) => {
                    let kv = match k {
                        Ix::C(c) => l.iconst(c),
                        Ix::D(v) => v,
                    };
                    Ix::D(l.b.ins().iadd(a, kv))
                }
            };
            l.st(c, i, x);
            Ok(())
        })
    }
    /// The cells that kCompensated op `o` adds to and that have a
    /// compensation cell (`fold_targets`).
    fn fold_targets(&self, o: &Op) -> Vec<(i64, i64, i64)> {
        fold_targets(self.m, self.f, o)
    }
    fn unmark(&mut self, slot: i64) {
        self.marks.remove(&slot);
    }
    /// The promoted `vals` slots that no code after the outermost For body
    /// inside the promotion scope around this point reads, so its iterations
    /// need not store them: every scalar value of the slot is defined inside
    /// that body (not as an argument of the body), and no read of it escapes
    /// its scope (`SlotFacts`). Code inside the body reads such a slot from
    /// its variable, and memory holds the value only for readers after the
    /// loop, of which there are none.
    fn local_slots(&mut self) -> std::rc::Rc<HashSet<i64>> {
        let base = self.promo_base.min(self.scopes.len());
        let Some(body) = self.scopes[base..]
            .iter()
            .find(|s| s.is_loop && s.body != NONE)
            .map(|s| s.body)
        else {
            return Default::default();
        };
        self.local_set(body)
    }
    /// `loop_local_slots` of `body`, cached.
    fn local_set(&mut self, body: u32) -> std::rc::Rc<HashSet<i64>> {
        if let Some(l) = self.local_slots.get(&body) {
            return l.clone();
        }
        let local = std::rc::Rc::new(loop_local_slots(self.m, self.facts, body));
        self.local_slots.insert(body, local.clone());
        local
    }
    /// Whether `key` is a `Sp::Vals` slot local (`local_slots`) to the body of
    /// a loop that is being unrolled inside the outermost promotion scope: a write
    /// there that no loop scope defers needs no store either.
    fn unrolled_local(&mut self, key: (Sp, i64)) -> bool {
        if key.0 != Sp::Vals {
            return false;
        }
        let base = self.promo_base;
        let Some(&(body, _)) = self.unrolled.iter().find(|u| u.1 >= base) else {
            return false;
        };
        self.local_set(body).contains(&key.1)
    }
    /// Stores the slots that the innermost loop body has left dirty.
    fn flush_loop(&mut self) {
        let Some(s) = self.scopes.iter_mut().rev().find(|s| s.is_loop) else {
            return;
        };
        let dirty = std::mem::take(&mut s.dirty);
        s.dirty_set.clear();
        let local = self.local_slots();
        for key in dirty {
            if key.0 == Sp::Vals && local.contains(&key.1) {
                continue;
            }
            let v = self.var_of(key);
            let x = self.b.use_var(v);
            let (p, k) = self.slot_addr(key);
            self.b.ins().store(mem(), x, p, k);
        }
    }
    /// Non-mutating flush of dirty loop-promoted `Adj`/`Frame` slots before a
    /// cold `Reject`/`FatalError` jump to `self.fail`, so partial prefixes on
    /// replay match the interpreter bit-for-bit without affecting the hot path.
    fn flush_dirty_for_fail(&mut self) {
        let mut keys: Vec<(Sp, i64)> = Vec::new();
        for s in &self.scopes {
            for &key in s.dirty.iter().chain(s.fail_adj_keys.iter()) {
                if key.0 != Sp::Vals && !keys.contains(&key) {
                    keys.push(key);
                }
            }
        }
        for key in keys {
            let v = self.var_of(key);
            let x = self.b.use_var(v);
            let (p, k) = self.slot_addr(key);
            self.b.ins().store(mem(), x, p, k);
        }
    }

    // ---- integer shadows ----

    /// The one slot of scalar `v`, when it can carry a shadow: no longer
    /// value covers it.
    fn shadow_slot(&self, v: u32) -> Option<i64> {
        let t = self.m.ty(v);
        (t.len == 1 && !covered(&self.promo.multi_vals, t.off)).then_some(t.off)
    }
    /// Records native integer shadow `s` (i64) and its range `r` for scalar
    /// `y` without rewriting `y`'s double slot.
    fn set_shadow(&mut self, y: u32, s: Value, r: Range) {
        let Some(slot) = self.shadow_slot(y) else {
            return;
        };
        let var = match self.shadows.get(&slot) {
            Some(&v) => v,
            None => {
                let v = self.b.declare_var(I64);
                self.shadows.insert(slot, v);
                v
            }
        };
        self.b.def_var(var, s);
        self.marks.insert(slot, r);
        if let Some(sc) = self.scopes.last_mut() {
            sc.marked.push(slot);
        }
    }
    /// Writes the double `f` to scalar `y`, together with its native
    /// integer `s` (i64), where `f` is `s` rounded to a double and `s` lies
    /// in `r`.
    fn st_int(&mut self, y: u32, s: Value, f: Value, r: Range) {
        let ym = self.vm(y);
        self.st(ym, Ix::C(0), f);
        self.set_shadow(y, s, r);
    }
    /// The shadow of scalar `v` and its range, where one is exact here.
    fn shadow(&mut self, v: u32) -> Option<(Value, Range)> {
        // A Const integer (`SlotFacts::consts`), as its op's shadow was.
        if let Some(&at) = self.facts.consts.get(&v) {
            let c = self.m.pool.get(at as usize).copied().unwrap_or(0.5);
            if self.len(v) == 1 && c == c.trunc() && c.abs() <= EXACT_F64_INT as f64 {
                return Some((self.iconst(c as i64), (c as i64, c as i64)));
            }
        }
        let slot = self.shadow_slot(v)?;
        let &r = self.marks.get(&slot)?;
        let s = if r.0 == r.1 {
            self.iconst(r.0)
        } else {
            let var = self.shadows[&slot];
            self.b.use_var(var)
        };
        Some((s, r))
    }
    /// static_cast<int64_t> of scalar `v` (saturating), and a range for it.
    fn int64_of(&mut self, v: u32) -> (Value, Range) {
        if let Some((s, r)) = self.shadow(v) {
            // Rounding to a double and back changes no integer this small.
            if r.0 >= -EXACT_F64_INT && r.1 <= EXACT_F64_INT {
                return (s, r);
            }
        }
        let vm = self.vm(v);
        let x = self.ld(vm, Ix::C(0));
        (self.as_i64(x), FULL_I64)
    }
    /// The interpreter's int32 conversion of scalar `v` (an i32 value,
    /// saturating), and a range for it.
    fn int32_of(&mut self, v: u32) -> (Value, Range) {
        if let Some((s, r)) = self.shadow(v) {
            if r.0 >= i32::MIN as i64 && r.1 <= i32::MAX as i64 {
                return (self.b.ins().ireduce(I32, s), r);
            }
        }
        let vm = self.vm(v);
        let x = self.ld(vm, Ix::C(0));
        (self.b.ins().fcvt_to_sint_sat(I32, x), FULL_I32)
    }
    /// The elements of Const `v` as indices into `size` elements, when each
    /// passes the interpreter's checked_index (`SlotFacts::consts`).
    fn const_indices(&self, v: u32, size: i64) -> Option<Vec<i64>> {
        let &at = self.facts.consts.get(&v)?;
        let xs = self.m.pool.get(at as usize..(at + self.len(v)) as usize)?;
        let ok = |x: f64| x == x.trunc() && x >= 0.0 && x < size as f64;
        xs.iter().map(|&x| ok(x).then_some(x as i64)).collect()
    }
    /// The first of `n` Const indices into `size` elements that run up by
    /// one from it; a gather or scatter by them is a run.
    fn const_run(&self, v: u32, n: i64, size: i64) -> Option<i64> {
        let ks = self.const_indices(v, size)?;
        let k0 = *ks.first()?;
        let run = ks.len() as i64 >= n && (0..n).all(|i| ks[i as usize] == k0 + i);
        run.then_some(k0)
    }
    /// The interpreter's checked_index of scalar `v` into `size` elements.
    fn index_of(&mut self, v: u32, size: i64) -> Result<Ix, Fail> {
        if let Some(&[k]) = self.const_indices(v, size).as_deref() {
            return Ok(Ix::C(k));
        }
        if let Some((s, r)) = self.shadow(v) {
            if r.0 >= 0 && r.1 < size {
                return Ok(if r.0 == r.1 { Ix::C(r.0) } else { Ix::D(s) });
            }
            // In range, the shadow is the index; otherwise the double takes
            // the interpreter's checks, which fail with its error.
            let oob = self
                .b
                .ins()
                .icmp_imm_s(IntCC::UnsignedGreaterThanOrEqual, s, size);
            let cold = self.b.create_block();
            let cont = self.b.create_block();
            let i = self.b.append_block_param(cont, I64);
            self.b.set_cold_block(cold);
            self.b.ins().brif(oob, cold, &[], cont, &[s.into()]);
            self.b.switch_to_block(cold);
            let vm = self.vm(v);
            let raw = self.ld(vm, Ix::C(0));
            let k = self.as_i64(raw);
            self.checked_index_slow(raw, k, size)?;
            self.b.ins().jump(cont, &[k.into()]);
            self.b.switch_to_block(cont);
            return Ok(Ix::D(i));
        }
        let vm = self.vm(v);
        let raw = self.ld(vm, Ix::C(0));
        Ok(Ix::D(self.checked_index(raw, size)?))
    }

    fn push_scope(&mut self, is_loop: bool) {
        self.scopes.push(Scope {
            is_loop,
            body: NONE,
            dirty: Vec::new(),
            dirty_set: Default::default(),
            fail_adj_keys: Vec::new(),
            marked: Vec::new(),
        });
    }
    /// Leaves a scope. A loop must have flushed its dirty slots (`flush_loop`);
    /// a non-loop scope (`If` arm, etc.) stores its non-local dirty slots now
    /// so joins and loops do not carry arm-only slots. Shadow facts made
    /// inside the scope end with it.
    fn pop_scope(&mut self) {
        let s = self.scopes.pop().expect("scope stack");
        for slot in s.marked {
            self.marks.remove(&slot);
        }
        debug_assert!(!s.is_loop || s.dirty.is_empty());
        if s.dirty.is_empty() || self.ghost {
            return;
        }
        let local = self.local_slots();
        for key in s.dirty {
            if key.0 == Sp::Vals && local.contains(&key.1) {
                continue;
            }
            let v = self.var_of(key);
            let x = self.b.use_var(v);
            let (p, k) = self.slot_addr(key);
            self.b.ins().store(mem(), x, p, k);
        }
    }
    /// `m[i] += x`, as one load, add and store.
    fn acc(&mut self, m: Mem, i: Ix, x: Value) {
        let c = self.ld(m, i);
        let s = self.b.ins().fadd(c, x);
        self.st(m, i, s);
    }
    /// `c[0, n) += s[0, n)` through fns::BULK_ADD_ADJ when `n` is long
    /// enough and neither side is promoted; `c` is an adjoint cell and `s`
    /// a value, so they do not overlap. Returns whether it emitted the call.
    fn bulk_add(&mut self, c: Mem, s: Mem, n: i64) -> bool {
        if n < BULK_MIN || c.sp == s.sp || !self.unpromoted(c, n) || !self.unpromoted(s, n) {
            return false;
        }
        let (d, p) = (self.mem_ptr(c), self.mem_ptr(s));
        let k = self.iconst(n);
        self.bulk2(fns::BULK_ADD_ADJ, d, p, k);
        true
    }
    /// `c[idx[n]] += s[n]` for every n of `n_idx`, in ascending order or
    /// (`desc`) descending, as `acc` adds them one at a time, with the sum
    /// of a run of equal indices kept in a register and stored when the
    /// index changes. Each cell receives the same additions in the same
    /// order as before, so the result is the same bit for bit; only the
    /// round trips through memory go, whose store-to-load latency bounds a
    /// scatter of sorted indices (a group's rows next to each other). `c`
    /// must not overlap `s` or `idx`, and none of them may be promoted.
    #[allow(clippy::too_many_arguments)]
    fn scatter_runs(
        &mut self,
        c: Mem,
        sm: Mem,
        im: Mem,
        ls: i64,
        n_idx: i64,
        size: i64,
        desc: bool,
    ) -> Result<(), Fail> {
        let first = if desc { n_idx - 1 } else { 0 };
        let raw = self.ld(im, Ix::C(first));
        let at0 = self.checked_index(raw, size)?;
        let x0 = self.ld(sm, bix(ls, Ix::C(first)));
        let c0 = self.ld(c, Ix::D(at0));
        let s0 = self.b.ins().fadd(c0, x0);
        let prev = self.b.declare_var(I64);
        let acc = self.b.declare_var(F64);
        self.b.def_var(prev, at0);
        self.b.def_var(acc, s0);
        let rest = self.iconst(n_idx - 1);
        self.count_loop(rest, &mut |l, k| {
            // Trips 1.. of the order: element k + 1, or n_idx - 2 - k.
            let n = if desc {
                l.rev(n_idx - 1, k)
            } else {
                match k {
                    Ix::D(v) => Ix::D(l.b.ins().iadd_imm_s(v, 1)),
                    Ix::C(v) => Ix::C(v + 1),
                }
            };
            let raw = l.ld(im, n);
            // A bad index raises after the run so far is stored, as adding
            // one element at a time leaves the cells.
            let at = l.as_i64(raw);
            let back = l.i_to_f(at);
            let whole = l.b.ins().fcmp(FloatCC::Equal, back, raw);
            let inside = l.b.ins().icmp_imm_s(IntCC::UnsignedLessThan, at, size);
            let ok = l.b.ins().band(whole, inside);
            let bad = l.b.ins().bxor_imm_u(ok, 1);
            l.cold_if(bad, false, |l| {
                let p = l.b.use_var(prev);
                let a = l.b.use_var(acc);
                l.st(c, Ix::D(p), a);
                l.checked_index_slow(raw, at, size)
            })?;
            let x = l.ld(sm, bix(ls, n));
            let p = l.b.use_var(prev);
            let same = l.b.ins().icmp(IntCC::Equal, at, p);
            let switch = l.b.create_block();
            let join = l.b.create_block();
            l.b.append_block_param(join, F64);
            let a = l.b.use_var(acc);
            l.b.ins().brif(same, join, &[a.into()], switch, &[]);
            l.b.switch_to_block(switch);
            l.st(c, Ix::D(p), a);
            let fresh = l.ld(c, Ix::D(at));
            l.b.ins().jump(join, &[fresh.into()]);
            l.b.switch_to_block(join);
            let base = l.b.block_params(join)[0];
            let s = l.b.ins().fadd(base, x);
            l.b.def_var(acc, s);
            l.b.def_var(prev, at);
            Ok(())
        })?;
        let p = self.b.use_var(prev);
        let a = self.b.use_var(acc);
        self.st(c, Ix::D(p), a);
        Ok(())
    }
    /// `m[i] -= x`.
    fn dec(&mut self, m: Mem, i: Ix, x: Value) {
        let c = self.ld(m, i);
        let s = self.b.ins().fsub(c, x);
        self.st(m, i, s);
    }
    fn fconst(&mut self, x: f64) -> Value {
        self.b.ins().f64const(Ieee64::with_bits(x.to_bits()))
    }
    fn iconst(&mut self, x: i64) -> Value {
        self.b.ins().iconst(I64, x)
    }
    /// 1.0 when the i8 condition holds, else 0.0.
    fn bool_f64(&mut self, c: Value) -> Value {
        let one = self.fconst(1.0);
        let zero = self.fconst(0.0);
        let r = self.b.ins().select(c, one, zero);
        self.bools.insert(r, c);
        r
    }
    /// x != 0.0 as an i8 condition.
    fn nonzero(&mut self, x: Value) -> Value {
        if let Some(&c) = self.bools.get(&x) {
            return c;
        }
        let z = self.fconst(0.0);
        self.b.ins().fcmp(FloatCC::NotEqual, x, z)
    }
    fn is_nan(&mut self, x: Value) -> Value {
        self.b.ins().fcmp(FloatCC::Unordered, x, x)
    }
    /// static_cast<int64_t>(x) for values in range; saturating otherwise.
    fn as_i64(&mut self, x: Value) -> Value {
        self.b.ins().fcvt_to_sint_sat(I64, x)
    }
    fn i_to_f(&mut self, x: Value) -> Value {
        self.b.ins().fcvt_from_sint(F64, x)
    }

    // ---- loops ----

    /// for i in 0..n (n an i64 value; nothing when n <= 0), tested at the
    /// bottom: one branch per trip.
    fn count_loop(&mut self, n: Value, body: &mut Body<'_, 'a, 'b>) -> Result<(), Fail> {
        self.step_loop(n, 1, body)
    }

    /// for (i = 0; i < n; i += step).
    fn step_loop(&mut self, n: Value, step: i64, body: &mut Body<'_, 'a, 'b>) -> Result<(), Fail> {
        let var: Variable = self.b.declare_var(I64);
        let zero = self.iconst(0);
        self.b.def_var(var, zero);
        let bodyb = self.b.create_block();
        let exit = self.b.create_block();
        let any = self.b.ins().icmp(IntCC::SignedLessThan, zero, n);
        self.b.ins().brif(any, bodyb, &[], exit, &[]);
        self.b.switch_to_block(bodyb);
        let i = self.b.use_var(var);
        body(self, Ix::D(i))?;
        let next = self.b.ins().iadd_imm_s(i, step);
        self.b.def_var(var, next);
        let more = self.b.ins().icmp(IntCC::SignedLessThan, next, n);
        self.b.ins().brif(more, bodyb, &[], exit, &[]);
        self.b.switch_to_block(exit);
        Ok(())
    }

    /// for i in 0..len, unrolled when short.
    fn each(&mut self, len: i64, body: &mut Body<'_, 'a, 'b>) -> Result<(), Fail> {
        if len <= UNROLL {
            for n in 0..len {
                body(self, Ix::C(n))?;
            }
            return Ok(());
        }
        let n = self.iconst(len);
        self.count_loop(n, body)
    }

    /// `each_held` for a loop that adds only into the one-element `cells`,
    /// without values that are only read.
    fn each_holding(
        &mut self,
        len: i64,
        cells: &[Mem],
        body: &mut Body<'_, 'a, 'b>,
    ) -> Result<(), Fail> {
        let cells: Vec<(Option<Mem>, i64)> = cells.iter().map(|&c| (Some(c), 1)).collect();
        let held = self.holdable(&cells);
        self.each_held(len, &held, &[], body)
    }

    /// The cells that a loop which adds into `cells` (`(cell, length of its
    /// operand)`) may hold: each cell of a one-element operand, with the
    /// compensation that a kCompensated op folds into, when no other memory
    /// that the loop writes overlaps either. The loop writes each cell and
    /// its compensation over the operand's length; a write of another
    /// one-element operand to the same slot goes through the same variable.
    fn holdable(&self, cells: &[(Option<Mem>, i64)]) -> Vec<Mem> {
        let with_comp = |c: Mem| [Some(c), self.fold_comp(c)].into_iter().flatten();
        let writes: Vec<(Mem, i64)> = cells
            .iter()
            .filter_map(|&(c, l)| c.map(|c| (c, l)))
            .flat_map(|(c, l)| with_comp(c).map(move |m| (m, l)))
            .collect();
        let clear = |h: Mem| {
            writes.iter().all(|&(w, l)| {
                (l == 1 && (w.sp, w.off) == (h.sp, h.off)) || Self::apart(h, 1, w, l)
            })
        };
        cells
            .iter()
            .filter_map(|&(c, l)| c.filter(|_| l == 1))
            .filter(|&c| with_comp(c).all(clear))
            .flat_map(with_comp)
            .collect()
    }

    /// `each`, with the one-element `cells` (read and written on every
    /// trip) and `reads` (only read) held for the loop.
    ///
    /// A cell that every trip adds into otherwise carries each sum through
    /// memory to the next trip: a store and a load of it, or of the spill
    /// slot of a promoted slot's variable, which lives across the calls
    /// around the loop (`split_live_range`). A loop of a few instructions
    /// then spends most of its time on that round trip. A held cell lives
    /// in a variable of the loop's own instead, defined from the slot's
    /// value before the loop and copied back after it. The copy back of a
    /// promoted slot is made by `split_live_range` and also stored to the
    /// slot's memory, which is then current or, for a body-local slot, never
    /// read. The store keeps the copy where the loop ends: a copy that
    /// nothing uses before the next call may move past that call, and the
    /// loop's variable would then cross the call again. The additions keep
    /// their order, so the result is the same bit for bit. `holdable` picks
    /// the cells, with the compensation of a cell that a kCompensated op
    /// folds into (`fold_add` goes through `ld_raw`/`st_raw`, which use the
    /// variables of held slots).
    ///
    /// A read is a value made before the loop (`fixed`), not a variable,
    /// which would become an argument of the loop's header block. For a
    /// promoted slot it is an `opaque_copy`: the slot's variable lives
    /// across calls, and the register allocator reloads it and stores it
    /// back to its spill slot on every trip of a loop that reads it. A
    /// `split_live_range` copy does not help, because two loops that read
    /// one slot that nothing writes between them would share it.
    ///
    /// No other `Mem` may reach a held slot inside the loop, and the body
    /// must not write `reads`.
    fn each_held(
        &mut self,
        len: i64,
        cells: &[Mem],
        reads: &[Mem],
        body: &mut Body<'_, 'a, 'b>,
    ) -> Result<(), Fail> {
        struct Held {
            m: Mem,
            key: (Sp, i64),
            // The promoted slot's own variable, restored after the loop.
            promoted: Option<Variable>,
        }
        let mut held: Vec<Held> = Vec::new();
        let mut fixed = Vec::new();
        if len > UNROLL {
            let wanted = cells.iter().map(|&m| (m, true));
            let wanted = wanted.chain(reads.iter().map(|&m| (m, false)));
            for (m, write) in wanted.collect::<Vec<_>>() {
                let key = (m.sp, m.off);
                if m.len != 1
                    || !matches!(m.sp, Sp::Vals | Sp::Adj)
                    || self.held.contains(&key)
                    || self.fixed.contains_key(&key)
                    || held.iter().any(|h| h.key == key)
                {
                    continue;
                }
                let promoted = self.slot_of(m, Ix::C(0)).map(|_| self.var_of(key));
                let x = self.ld_raw(m, Ix::C(0));
                if !write {
                    let x = if promoted.is_some() {
                        self.opaque_copy(x)
                    } else {
                        x
                    };
                    self.fixed.insert(key, x);
                    fixed.push(key);
                    continue;
                }
                if promoted.is_some() {
                    let v = self.b.declare_var(F64);
                    self.vars.insert(key, v);
                }
                self.held.push(key);
                let v = self.var_of(key);
                self.b.def_var(v, x);
                held.push(Held { m, key, promoted });
            }
        }
        let r = self.each(len, body);
        for key in fixed {
            self.fixed.remove(&key);
        }
        let mut out = Vec::with_capacity(held.len());
        for h in &held {
            let v = self.var_of(h.key);
            out.push(self.b.use_var(v));
            self.held.retain(|&k| k != h.key);
            match h.promoted {
                Some(old) => self.vars.insert(h.key, old),
                None => self.vars.remove(&h.key),
            };
        }
        for (h, x) in held.into_iter().zip(out) {
            if h.promoted.is_some() {
                let x = self.split_live_range(x);
                let (p, at) = self.slot_addr(h.key);
                self.b.ins().store(mem(), x, p, at);
                self.st_raw(h.m, Ix::C(0), x);
            } else {
                self.st_raw(h.m, Ix::C(0), x);
            }
        }
        r
    }

    /// Whether no element of `m[0..n]` lives in a promoted slot, so that
    /// vector loads and stores may address its memory directly.
    fn unpromoted(&self, m: Mem, n: i64) -> bool {
        // A cell that a kCompensated op folds into takes its additions one
        // at a time (`fold_add`), never through a bulk or paired path.
        if self.fold_comp(m).is_some() {
            return false;
        }
        m.sp == Sp::Other
            || self.promo_depth == 0
            || (0..n).all(|c| self.slot_of(m, Ix::C(c)).is_none())
    }
    /// The two elements of unpromoted `m` at `i` and `i + 1`.
    fn ld2(&mut self, m: Mem, i: Ix) -> Value {
        let (p, k) = self.addr(m, i);
        self.b.ins().load(F64X2, mem().with_aligned(false), p, k)
    }
    fn st2(&mut self, m: Mem, i: Ix, x: Value) {
        let (p, k) = self.addr(m, i);
        self.b.ins().store(mem().with_aligned(false), x, p, k);
    }
    /// for i in 0..len over lanes of two: `two` at each even i (four
    /// elements per trip of a loop), then `one` at the last element of an
    /// odd `len`. The lanes are independent, so the results are those of
    /// `each`; only memory that `unpromoted` admits may be addressed.
    fn each_x2(
        &mut self,
        len: i64,
        two: &mut Body<'_, 'a, 'b>,
        one: &mut Body<'_, 'a, 'b>,
    ) -> Result<(), Fail> {
        let quads = len / 4;
        if quads > 0 {
            // The loop counts elements, so that `addr` takes both pairs
            // from one scaled index.
            let n = self.iconst(quads * 4);
            self.step_loop(n, 4, &mut |l, i| {
                let Ix::D(i) = i else { unreachable!() };
                two(l, Ix::D(i))?;
                let j = l.b.ins().iadd_imm_s(i, 2);
                two(l, Ix::D(j))
            })?;
        }
        if len % 4 >= 2 {
            two(self, Ix::C(quads * 4))?;
        }
        if len % 2 == 1 {
            one(self, Ix::C(len - 1))?;
        }
        Ok(())
    }

    /// `len - 1 - i`.
    fn rev(&mut self, len: i64, i: Ix) -> Ix {
        match i {
            Ix::C(c) => Ix::C(len - 1 - c),
            Ix::D(v) => {
                let top = self.iconst(len - 1);
                Ix::D(self.b.ins().isub(top, v))
            }
        }
    }

    fn copy(&mut self, dst: Mem, src: Mem, len: i64) -> Result<(), Fail> {
        // Overlapping ranges copy element by element, in order, as the
        // interpreter does.
        let overlap = dst.sp == src.sp
            && dst.sp != Sp::Other
            && dst.off < src.off + len
            && src.off < dst.off + len;
        if len >= BULK_MIN && !overlap && self.unpromoted(dst, len) && self.unpromoted(src, len) {
            let (d, s) = (self.mem_ptr(dst), self.mem_ptr(src));
            let n = self.iconst(len);
            self.bulk2(fns::BULK_COPY, d, s, n);
            return Ok(());
        }
        if len < 2 * COPY_CHUNK || overlap {
            return self.each(len, &mut |l, i| {
                let x = l.ld(src, i);
                l.st(dst, i, x);
                Ok(())
            });
        }
        // Long copies move COPY_CHUNK elements per iteration. Every element
        // lies in a value of `len` elements, so none is promoted. Raw memory
        // (pool, data, tape, stack) never overlaps the value slots.
        let chunks = len / COPY_CHUNK;
        let n = self.iconst(chunks);
        self.count_loop(n, &mut |l, i| {
            let Ix::D(i) = i else { unreachable!() };
            let at = Ix::D(l.b.ins().imul_imm_s(i, COPY_CHUNK));
            let xs: Vec<Value> = (0..COPY_CHUNK).map(|k| l.ld(src.shift(k), at)).collect();
            for (k, x) in xs.into_iter().enumerate() {
                l.st(dst.shift(k as i64), at, x);
            }
            Ok(())
        })?;
        for k in chunks * COPY_CHUNK..len {
            let x = self.ld(src, Ix::C(k));
            self.st(dst, Ix::C(k), x);
        }
        Ok(())
    }

    /// Pointer to element 0 of `m`.
    fn mem_ptr(&mut self, m: Mem) -> Value {
        let (p, k) = self.addr(m, Ix::C(0));
        if k == 0 {
            p
        } else {
            self.b.ins().iadd_imm_s(p, k as i64)
        }
    }
    /// fns::BULK_COPY or BULK_ADD_ADJ over `n` elements at `dst` and `src`,
    /// which must not overlap or be promoted.
    fn bulk2(&mut self, id: u32, dst: Value, src: Value, n: Value) {
        let f = self.fn_ptr(id);
        self.b
            .ins()
            .call_indirect(self.sigs.bulk2, f, &[dst, src, n]);
    }
    /// Stores `x` (or +0.0 when `x` is None) into `m[0, n)`, which must not
    /// be promoted.
    fn bulk_fill(&mut self, m: Mem, n: i64, x: Option<Value>) {
        let d = self.mem_ptr(m);
        let k = self.iconst(n);
        match x {
            None => {
                let f = self.fn_ptr(fns::BULK_ZERO);
                self.b.ins().call_indirect(self.sigs.bulk_zero, f, &[d, k]);
            }
            Some(x) => {
                let f = self.fn_ptr(fns::BULK_FILL);
                self.b
                    .ins()
                    .call_indirect(self.sigs.bulk_fill, f, &[d, x, k]);
            }
        }
    }

    /// The broadcast operands among `ops` (`(memory, length)`) of an
    /// elementwise loop that writes `out` (`(memory, length)`): one element
    /// that every trip reads, apart from what the loop writes, so that
    /// `each_held` may read it once.
    fn bcast_reads(ops: &[(Mem, i64)], out: (Mem, i64)) -> Vec<Mem> {
        ops.iter()
            .filter(|&&(m, l)| l == 1 && Self::apart(m, 1, out.0, out.1))
            .map(|&(m, _)| m)
            .collect()
    }

    /// Whether `a[0, an)` and `b[0, bn)` are distinct memory.
    fn apart(a: Mem, an: i64, b: Mem, bn: i64) -> bool {
        (a.sp != b.sp && a.sp != Sp::Other && b.sp != Sp::Other)
            || (a.sp == b.sp && a.sp != Sp::Other && (a.off + an <= b.off || b.off + bn <= a.off))
    }
    /// fns::BULK_GATHER or BULK_SCATTER_ADD (`id`) over the `n` indices of
    /// `im` into `size` elements. On a bad index the callout stops, and the
    /// interpreter's checks of that index raise its error.
    fn bulk_index(
        &mut self,
        id: u32,
        dst: Value,
        src: Value,
        size: i64,
        im: Mem,
        n: i64,
    ) -> Result<(), Fail> {
        let f = self.fn_ptr(id);
        let sz = self.iconst(size);
        let ip = self.mem_ptr(im);
        let nn = self.iconst(n);
        let c = self
            .b
            .ins()
            .call_indirect(self.sigs.bulk_index, f, &[dst, src, sz, ip, nn]);
        let k = self.b.inst_results(c)[0];
        let stopped = self.b.ins().icmp_imm_s(IntCC::SignedLessThan, k, n);
        self.cold_if(stopped, true, |l| {
            let raw = l.ld(im, Ix::D(k));
            let i = l.as_i64(raw);
            l.checked_index_slow(raw, i, size)?;
            l.flush_dirty_for_fail();
            l.b.ins().jump(l.fail, &[]);
            Ok(())
        })
    }

    /// Branches to a cold block when `cond` (i8) holds. `f` emits the
    /// block's body; unless `ends` says that it ends in a jump of its own,
    /// control continues after the branch.
    fn cold_if(
        &mut self,
        cond: Value,
        ends: bool,
        f: impl FnOnce(&mut Self) -> Result<(), Fail>,
    ) -> Result<(), Fail> {
        let cold = self.b.create_block();
        let cont = self.b.create_block();
        self.b.set_cold_block(cold);
        self.b.ins().brif(cond, cold, &[], cont, &[]);
        self.b.switch_to_block(cold);
        f(self)?;
        if !ends {
            self.b.ins().jump(cont, &[]);
        }
        self.b.switch_to_block(cont);
        Ok(())
    }

    // ---- tape ----

    /// Makes room for `need` items on tape stack `which` (0 f64, 1 bits,
    /// 2 trips).
    fn reserve(&mut self, which: i32, need: Value) -> Result<(), Fail> {
        let cap_off = [
            self.o.tape_f64_cap,
            self.o.tape_bit_cap,
            self.o.tape_trip_cap,
        ][which as usize];
        let cap = self.load_i64(cap_off);
        let full = self.b.ins().icmp(IntCC::SignedGreaterThan, need, cap);
        self.cold_if(full, false, |l| {
            l.sync_tape();
            let f = l.fn_ptr(fns::TAPE_GROW);
            let w = l.b.ins().iconst(I32, which as i64);
            let frame = l.frame;
            let c = l.b.ins().call_indirect(l.sigs.grow, f, &[frame, w, need]);
            let st = l.b.inst_results(c)[0];
            l.check(st);
            l.reload_tape();
            Ok(())
        })
    }

    /// TapeArena::push_f64 of `len` doubles at `src`.
    fn push_f64(&mut self, src: Mem, len: i64) -> Result<(), Fail> {
        let top = self.load_i64(self.o.tape_f64_top);
        let need = self.b.ins().iadd_imm_s(top, len);
        if !self.reserved_ahead {
            self.reserve(0, need)?;
        }
        let data = self.field_mut(self.o.tape_f64);
        let sh = self.b.ins().ishl_imm_s(top, 3);
        let base = self.b.ins().iadd(data, sh);
        self.copy(Mem::raw(base, 0), src, len)?;
        self.store_i64(need, self.o.tape_f64_top);
        Ok(())
    }
    /// A frame pointer field that callouts may change (the tape storage).
    fn field_mut(&mut self, off: u32) -> Value {
        match self.tape_var(off) {
            Some(v) => self.b.use_var(v),
            None => self.b.ins().load(PTR, mem(), self.frame, off as i32),
        }
    }
    fn push_bit(&mut self, bit: Value) -> Result<(), Fail> {
        let top = self.load_i64(self.o.tape_bit_top);
        let need = self.b.ins().iadd_imm_s(top, 1);
        self.reserve(1, need)?;
        let bits = self.field_mut(self.o.tape_bits);
        let word_ix = self.b.ins().ushr_imm_s(top, 6);
        let sh = self.b.ins().ishl_imm_s(word_ix, 3);
        let at = self.b.ins().iadd(bits, sh);
        let word = self.b.ins().load(I64, mem(), at, 0);
        let one = self.iconst(1);
        let pos = self.b.ins().band_imm_s(top, 63);
        let mask = self.b.ins().ishl(one, pos);
        let set = self.b.ins().bor(word, mask);
        let clear = self.b.ins().band_not(word, mask);
        let new = self.b.ins().select(bit, set, clear);
        self.b.ins().store(mem(), new, at, 0);
        self.store_i64(need, self.o.tape_bit_top);
        Ok(())
    }
    fn push_trip(&mut self, trip: Value) -> Result<(), Fail> {
        let top = self.load_i64(self.o.tape_trip_top);
        let need = self.b.ins().iadd_imm_s(top, 1);
        self.reserve(2, need)?;
        let trips = self.field_mut(self.o.tape_trips);
        let sh = self.b.ins().ishl_imm_s(top, 3);
        let at = self.b.ins().iadd(trips, sh);
        self.b.ins().store(mem(), trip, at, 0);
        self.store_i64(need, self.o.tape_trip_top);
        Ok(())
    }
    /// Moves `pos_off` (a top or cursor) down by `n`, failing below zero;
    /// returns the new position.
    fn take(&mut self, pos_off: u32, n: i64, text: &'static [u8]) -> Result<Value, Fail> {
        let pos = self.load_i64(pos_off);
        let short = self.b.ins().icmp_imm_s(IntCC::SignedLessThan, pos, n);
        self.raise_if(short, text)?;
        let p = self.b.ins().iadd_imm_s(pos, -n);
        self.store_i64(p, pos_off);
        Ok(p)
    }

    // ---- assignment ----

    /// Parallel assignment of the values `src` to the values `dst` (the
    /// interpreter's assign_values and assign_from): every source element is
    /// read before any destination element is written.
    fn assign(&mut self, oi: u32, o: &Op, src: &[u32], dst: &[u32]) -> Result<(), Fail> {
        // (space, offset, length); a source may be read from the pool or
        // the data (`SlotFacts::sources`), a destination is always `vals`.
        let ranges = |vs: &[u32]| -> Vec<(Sp, i64, i64)> {
            vs.iter()
                .map(|&v| {
                    let t = self.m.ty(v);
                    let (sp, off) = self
                        .facts
                        .sources
                        .get(&v)
                        .copied()
                        .unwrap_or((Sp::Vals, t.off));
                    (sp, off, t.len)
                })
                .filter(|r| r.2 > 0)
                .collect()
        };
        let s = ranges(src);
        let d = ranges(dst);
        let total = |r: &[(Sp, i64, i64)]| r.iter().map(|x| x.2).sum::<i64>();
        if total(&s) != total(&d) {
            return bad(
                oi,
                o,
                format!("assigns {} elements to {} elements", total(&s), total(&d)),
            );
        }
        // Split both lists at every boundary: (src space, src, dst, len)
        // segments.
        let mut segs = Vec::new();
        let (mut i, mut j, mut si, mut dj) = (0usize, 0usize, 0i64, 0i64);
        while i < s.len() && j < d.len() {
            let n = (s[i].2 - si).min(d[j].2 - dj);
            segs.push((s[i].0, s[i].1 + si, d[j].1 + dj, n));
            si += n;
            dj += n;
            if si == s[i].2 {
                i += 1;
                si = 0;
            }
            if dj == d[j].2 {
                j += 1;
                dj = 0;
            }
        }
        // Copying a slot onto itself changes nothing, even in parallel.
        segs.retain(|&(sp, a, b, _)| sp != Sp::Vals || a != b);
        let overlaps = |a: (i64, i64), b: (i64, i64)| a.0 < b.0 + b.1 && b.0 < a.0 + a.1;
        let hazard = segs.iter().any(|&(_, _, dst0, n)| {
            segs.iter()
                .any(|&(sp, src0, _, k)| sp == Sp::Vals && overlaps((dst0, n), (src0, k)))
        });
        if !hazard {
            for (sp, a, b, n) in segs {
                let (dm, sm) = (self.vals_at(b, n), self.space_at(sp, a, n));
                self.copy(dm, sm, n)?;
            }
            return Ok(());
        }
        let n_tmp: i64 = segs.iter().map(|x| x.3).sum();
        if n_tmp * 8 > MAX_STACK_BUF {
            return unsupported(
                oi,
                o,
                "a parallel assignment of overlapping values is too large",
            );
        }
        let slot = stack_slot(&mut self.b, (n_tmp * 8) as u32);
        let tmp = self.b.ins().stack_addr(PTR, slot, 0);
        let mut at = 0;
        for &(sp, a, _, n) in &segs {
            let sm = self.space_at(sp, a, n);
            self.copy(Mem::raw(tmp, at), sm, n)?;
            at += n;
        }
        at = 0;
        for &(_, _, b, n) in &segs {
            let dm = self.vals_at(b, n);
            self.copy(dm, Mem::raw(tmp, at), n)?;
            at += n;
        }
        Ok(())
    }

    fn ins(&self, o: &Op, first: usize, count: usize) -> Vec<u32> {
        (first..first + count).map(|k| self.m.input(o, k)).collect()
    }
    fn outs(&self, o: &Op) -> Vec<u32> {
        (0..o.n_out as usize).map(|k| self.m.output(o, k)).collect()
    }

    // ---- regions ----

    /// Lowers a region up to its Yield; returns that op's index.
    fn region(&mut self, r: u32) -> Result<Option<u32>, Fail> {
        let ri = r as usize;
        if self.on_stack[ri] {
            return Err((ERR_BAD_IR, format!("region {r} contains itself")));
        }
        if self.depth >= MAX_DEPTH {
            return Err((
                ERR_UNSUPPORTED,
                format!("regions nest deeper than {MAX_DEPTH}"),
            ));
        }
        self.on_stack[ri] = true;
        self.depth += 1;
        let lazy = if self.lazy_on(r) {
            Some(self.lazy_plan(r))
        } else {
            None
        };
        let mut y = None;
        // Chunks run where no promoted variable is live (see `Promo`): no
        // promotion scope holds a region that calls one.
        let all: &'a Chunks = self.chunks;
        debug_assert!(self.promo_depth == 0 || !all.calls.contains(&r));
        let chunks = match &lazy {
            None if self.promo_depth == 0 && !self.ghost => all.at.get(&r),
            _ => None,
        };
        let ops = &self.m.regions[ri].ops;
        let (mut k, mut next) = (0, 0);
        while k < ops.len() {
            self.load_pending(r, k);
            if let Some(c) = chunks.and_then(|cs| cs.get(next)) {
                if c.start == k {
                    self.call_chunk(c.offset);
                    k = c.end;
                    next += 1;
                    continue;
                }
            }
            let oi = ops[k];
            k += 1;
            let o = self.m.ops[oi as usize];
            if o.kind == op::YIELD {
                y = Some(oi);
                break;
            }
            if let Some(p) = &lazy {
                if p.deferred.contains(&oi) {
                    continue;
                }
                if let Some(arms) = p.selects.get(&oi) {
                    self.lazy_select(&o, arms)?;
                    continue;
                }
            }
            self.op(oi, &o)?;
        }
        self.depth -= 1;
        self.on_stack[ri] = false;
        Ok(y)
    }

    /// Ops `[start, end)` of region `r`, as the body of a chunk.
    fn region_range(&mut self, r: u32, start: usize, end: usize) -> Result<(), Fail> {
        let ri = r as usize;
        if ri >= self.m.regions.len() || end > self.m.regions[ri].ops.len() {
            return Err((ERR_BAD_IR, format!("chunk of region {r} out of range")));
        }
        self.on_stack[ri] = true;
        self.depth += 1;
        for (k, &oi) in self.m.regions[ri].ops[start..end].iter().enumerate() {
            self.load_pending(r, start + k);
            let o = self.m.ops[oi as usize];
            self.op(oi, &o)?;
        }
        self.depth -= 1;
        self.on_stack[ri] = false;
        Ok(())
    }

    /// Loads the promoted slots that op `k` of region `r` touches first in
    /// the scope of `enter_scope`.
    fn load_pending(&mut self, r: u32, k: usize) {
        let Some(p) = &mut self.pending else {
            return;
        };
        if p.region != r || k < p.start {
            return;
        }
        if let Some(keys) = p.loads.get_mut(k - p.start) {
            let keys = std::mem::take(keys);
            self.load_promoted(keys);
        }
    }

    /// Runs the chunk at `offset` (see `compile`). It reads and writes the
    /// frame's tape fields, and it may write any slot.
    fn call_chunk(&mut self, offset: u64) {
        self.sync_tape();
        let at = self.b.ins().iadd_imm_s(self.code_base, offset as i64);
        let call = self
            .b
            .ins()
            .call_indirect(self.sigs.chunk, at, &[self.frame, self.code_base]);
        let status = self.b.inst_results(call)[0];
        self.reload_tape();
        self.marks.clear();
        self.check(status);
    }

    /// Lazy Selects apply in loop bodies inside a promotion scope: every deferred chain value
    /// does not escape its scope (`SlotFacts::escapes`) and has a single use
    /// inside the Select's arm, so skipping the untaken arm is unobservable.
    fn lazy_on(&self, r: u32) -> bool {
        self.opt
            && !self.ghost
            && self.promo_depth > 0
            && self
                .scopes
                .iter()
                .rev()
                .find(|s| s.is_loop)
                .is_some_and(|s| s.body == r)
    }

    /// Finds the Selects of region `r` whose arms can run only when taken.
    ///
    /// An arm qualifies with the chain of ops of this region that computes
    /// it, where each op is pure (`pure_op`), has one scalar output that one
    /// op reads (the next op of the chain or the Select), does not escape
    /// its scope (`SlotFacts::escapes`), and lives in a promoted slot of its
    /// own. No other op between the chain and the Select may write a slot
    /// that the chain reads. Then skipping the untaken arm is completely
    /// unobservable both within and after the loop.
    fn lazy_plan(&mut self, r: u32) -> std::rc::Rc<LazyPlan> {
        if let Some(p) = self.lazy_plans.get(&r) {
            return p.clone();
        }
        let m = self.m;
        if self.uses.is_none() {
            let mut uses = vec![0u32; m.types.len()];
            let mut on_stack = vec![false; m.regions.len()];
            count_uses(m, self.f.body, &mut uses, &mut on_stack, 0);
            let mut owners = HashMap::<i64, u32>::default();
            for t in m.types.iter().filter(|t| t.len == 1) {
                *owners.entry(t.off).or_default() += 1;
            }
            self.uses = Some((uses, owners));
        }
        let (uses, owners) = self.uses.as_ref().unwrap();
        let ops = &m.regions[r as usize].ops;
        // Position of the op that defines each value of this region.
        let mut def = HashMap::default();
        for (k, &oi) in ops.iter().enumerate() {
            let o = &m.ops[oi as usize];
            if o.n_out == 1 {
                def.insert(m.output(o, 0), k);
            }
        }
        let scalar_own = |v: u32| {
            let t = m.ty(v);
            t.len == 1
                && owners.get(&t.off) == Some(&1)
                && !covered(&self.promo.multi_vals, t.off)
                && self.promo.slots.contains(&(Sp::Vals, t.off))
                && !self.facts.escapes.contains(&v)
                && !self.f.results.contains(&v)
        };
        let mut plan = LazyPlan::default();
        for (p, &si) in ops.iter().enumerate() {
            let so = &m.ops[si as usize];
            if so.kind != op::SELECT || so.n_in < 3 || so.n_out < 1 {
                continue;
            }
            if (0..3).any(|k| m.ty(m.input(so, k)).len != 1) || m.ty(m.output(so, 0)).len != 1 {
                continue;
            }
            let mut arms: [Vec<usize>; 2] = [Vec::new(), Vec::new()];
            let mut costly = false;
            for (arm, k) in arms.iter_mut().zip([1, 2]) {
                let mut stack = vec![m.input(so, k)];
                while let Some(v) = stack.pop() {
                    let Some(&q) = def.get(&v) else { continue };
                    let oi = ops[q];
                    let o = &m.ops[oi as usize];
                    let Some(cost) = pure_op(o, self.native_round) else {
                        continue;
                    };
                    let n_in = match o.kind {
                        op::UNARY | op::CAST => 1,
                        op::BINARY | op::CMP => 2,
                        op::TERNARY | op::SELECT => 3,
                        _ => continue,
                    };
                    if q >= p
                        || plan.deferred.contains(&oi)
                        || plan.selects.contains_key(&oi)
                        || o.n_in < n_in
                        || uses[v as usize] != 1
                        || !scalar_own(v)
                        || (0..n_in as usize).any(|j| m.ty(m.input(o, j)).len != 1)
                    {
                        continue;
                    }
                    costly |= cost;
                    arm.push(q);
                    stack.extend((0..n_in as usize).map(|j| m.input(o, j)));
                }
                arm.sort_unstable();
                arm.dedup();
            }
            if !costly {
                continue;
            }
            let chain: HashSet<usize> = arms.iter().flatten().copied().collect();
            let first = *chain.iter().min().unwrap();
            // Slots that the chains read from outside them.
            let mut leaves = Vec::new();
            for &q in &chain {
                let o = &m.ops[ops[q] as usize];
                for j in 0..o.n_in as usize {
                    let v = m.input(o, j);
                    if def.get(&v).is_none_or(|d| !chain.contains(d)) {
                        leaves.push(m.ty(v).off);
                    }
                }
            }
            if leaves.iter().any(|&l| covered(&self.promo.multi_vals, l)) {
                continue;
            }
            let mut clobbered = false;
            for (q, &oi) in ops.iter().enumerate().take(p).skip(first) {
                if chain.contains(&q) {
                    continue;
                }
                let o = &m.ops[oi as usize];
                let mut w = Vec::new();
                for k in 0..o.n_out as usize {
                    let t = m.ty(m.output(o, k));
                    w.extend(leaves.iter().filter(|&&l| t.off <= l && l < t.off + t.len));
                }
                let mut on_stack = vec![false; m.regions.len()];
                for k in 0..o.n_regions as usize {
                    written_scalars(m, m.region_of(o, k), &mut w, &mut on_stack, 0);
                }
                if w.iter().any(|x| leaves.contains(x)) {
                    clobbered = true;
                    break;
                }
            }
            if clobbered {
                continue;
            }
            for q in &chain {
                plan.deferred.insert(ops[*q]);
            }
            let [a, b] = arms;
            plan.selects.insert(
                si,
                (
                    a.into_iter().map(|q| ops[q]).collect(),
                    b.into_iter().map(|q| ops[q]).collect(),
                ),
            );
        }
        let plan = std::rc::Rc::new(plan);
        self.lazy_plans.insert(r, plan.clone());
        plan
    }

    /// A planned Select: branches on the condition and runs only the taken
    /// arm's chain. The chains' writes define variables only.
    fn lazy_select(&mut self, o: &Op, arms: &(Vec<u32>, Vec<u32>)) -> Result<(), Fail> {
        let (c, y) = (self.m.input(o, 0), self.m.output(o, 0));
        let cm = self.vm(c);
        let cv = self.ld(cm, Ix::C(0));
        let take_a = self.nonzero(cv);
        let ba = self.b.create_block();
        let bb = self.b.create_block();
        let merge = self.b.create_block();
        let r = self.b.append_block_param(merge, F64);
        self.b.ins().brif(take_a, ba, &[], bb, &[]);
        for (blk, chain, k) in [(ba, &arms.0, 1), (bb, &arms.1, 2)] {
            self.b.switch_to_block(blk);
            self.ghost = true;
            for &oi in chain {
                let co = self.m.ops[oi as usize];
                self.op(oi, &co)?;
            }
            self.ghost = false;
            let xm = self.vm(self.m.input(o, k));
            let x = self.ld(xm, Ix::C(0));
            self.b.ins().jump(merge, &[x.into()]);
        }
        self.b.switch_to_block(merge);
        let ym = self.vm(y);
        self.st(ym, Ix::C(0), r);
        Ok(())
    }

    fn yield_of(
        &self,
        oi: u32,
        o: &Op,
        y: Option<u32>,
        first: usize,
        n: usize,
    ) -> Result<Vec<u32>, Fail> {
        let Some(yi) = y else {
            return bad(oi, o, "a region ends without a Yield");
        };
        let yo = self.m.ops[yi as usize];
        if (yo.n_in as usize) < first || yo.n_in as usize - first != n {
            return bad(
                oi,
                o,
                format!(
                    "a Yield of {} values where {n} are expected",
                    yo.n_in as usize - first.min(yo.n_in as usize)
                ),
            );
        }
        Ok(self.ins(&yo, first, n))
    }
}

/// The element of an operand of `l` elements that lane `i` reads.
fn bix(l: i64, i: Ix) -> Ix {
    if l == 1 {
        Ix::C(0)
    } else {
        i
    }
}
