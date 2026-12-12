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
//! tape fields live in variables, and counted loops get a separate last
//! iteration (`Lower::counted_loop`) so that earlier iterations store no
//! slots and run only the taken arm of a Select (`Lower::lazy_plan`). On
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
    SITE_LOOP_BOUNDS, SITE_NOEXCEPT, SITE_TABLE_READ, SLR1_ENTRY_COUNT,
};
use crate::slr1_gen::{
    adj, bin, call, cast, cmp, special, ternary, un, ADJ_ZERO_PREFIX, CTX_ADJ_OVERWRITE,
    CTX_UNIT_SEED, DESCENDING, DIV_SAFE_GROUPING, DYN_FORWARD, DYN_RANGE, FMA_CONTRACTED,
    FMA_NEG_ADDEND, FMA_NEG_PRODUCT, FOR_BLOCK, FOR_CHUNK_REDUCE, FOR_REVERSE, GATHER_RUN,
    IF_PUSH_BIT, INSERT_RUN, INSERT_SAVE_OLD, K_COMPENSATED, LOG1P_CHECKED, LOOP_PUSH_TRIP,
    OP_FLAG_ADJ_OVERWRITE, OP_FLAG_MAY_THROW, RULE_NEG_ADDEND, RULE_NEG_PRODUCT,
};
use crate::{fns, Options, ERR_BAD_IR, ERR_INTERNAL, ERR_RELOC, ERR_TOO_LARGE, ERR_UNSUPPORTED};
use crate::{FLAG_VERIFY_IR, NO_ENTRY};
use cranelift_codegen::control::ControlPlane;
use cranelift_codegen::ir::condcodes::{FloatCC, IntCC};
use cranelift_codegen::ir::immediates::Ieee64;
use cranelift_codegen::ir::{
    types, AbiParam, Block, Function, InstBuilder, InstructionData, MemFlagsData, Opcode, SigRef,
    Signature, StackSlotData, StackSlotKind, Type, UserFuncName, Value, ValueDef,
};
use cranelift_codegen::isa::{CallConv, OwnedTargetIsa};
use cranelift_codegen::settings::{self, Configurable};
use cranelift_codegen::Context;
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext, Variable};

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

/// Most constants that one loop's check compares (see `foreign_consts`).
const MAX_GUARDS: usize = 16;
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
/// A counted loop whose body has fewer than `PEEL_OPS` ops and nests no
/// loop gets a separate last iteration (see `counted_loop`). Peeling an
/// outer loop would copy the loops it nests as well.
const PEEL_OPS: usize = 256;
// The body sizes (ops) of the loops that compiles on this thread peeled,
// for the tests.
#[cfg(test)]
thread_local! {
    pub(crate) static PEELED: std::cell::RefCell<Vec<usize>> =
        const { std::cell::RefCell::new(Vec::new()) };
}
/// A function of more Cranelift instructions than this is split into
/// chunks (see `compile`). Compiling one takes roughly 1.5 KB per
/// instruction at its peak, and register allocation grows faster than the
/// function.
const CHUNK_INSTS: usize = 2048;
/// The ops of one measuring build (see `Planner::region`).
const MEASURE_OPS: usize = 64;
/// Light loops (see `Promo`) are smaller than this.
const LIGHT_OPS: usize = 1024;
/// Joint `FwdBwd` functions hold both forward and reverse sweeps in one body.
const LIGHT_OPS_FWDBWD: usize = 2048;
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
/// Largest stack buffer (bytes) for a message or a parallel assignment.
const MAX_STACK_BUF: i64 = 1 << 20;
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
    /// Peel loops and defer Select arms (opt levels above 0).
    peel: bool,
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
    Ok(Target {
        isa,
        native_round,
        native_fma,
        peel: opt.opt_level > 0,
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
type Chunks = HashMap<u32, Vec<Chunk>>;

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
/// offset`, so the code still needs no relocation. Outside light loops
/// (see `Promo`) every value lives in memory between ops, so a chunk starts
/// and ends with memory as the interpreter leaves it; around a call the
/// parent stores and reloads its tape variables and forgets its integer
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

fn compile_with_target(m: &Module, target: Target) -> Result<Compiled, Fail> {
    let mut code = Pieces::default();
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
        let plans = Plans::of(m, f, &vals);
        let mut on_stack = vec![false; m.regions.len()];
        let mut plan = Planner {
            m,
            fi,
            target: &target,
            code: &mut code,
            chunks: &mut chunks,
            facts: &facts,
            plans: &plans,
        };
        // A light body runs inline whole, as a light loop does, and never
        // calls a chunk.
        if !light_body(m, f) {
            plan.region(f.body, &mut on_stack, 0).map_err(ctx)?;
        }
        let bytes =
            compile_fn(m, fi, &target, FnBody::Whole, &chunks, &facts, &plans).map_err(ctx)?;
        entry_offset[k] = code.place(bytes, ENTRY_NAMES[k].into())?;
    }
    if let Some(zero) = &m.jacobian {
        let bytes = jacobian_driver(m, &target, zero, entry_offset[0], entry_offset[1])
            .map_err(|(rc, msg)| (rc, format!("the Jacobian entry: {msg}")))?;
        entry_offset[ENTRY_JACOBIAN] = code.place(bytes, ENTRY_NAMES[ENTRY_JACOBIAN].into())?;
    }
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
    code: &'p mut Pieces,
    chunks: &'p mut Chunks,
    facts: &'p SlotFacts,
    plans: &'p Plans,
}

/// The promotion plans of one function (see `plan`): one for a range of a
/// region and for a whole body that is not light, and one for a light
/// whole body. Every `build` of the function shares them, so the planner's
/// many measuring builds do not each scan the whole function again.
struct Plans {
    range: std::rc::Rc<Promo>,
    whole: std::rc::Rc<Promo>,
}

impl Plans {
    fn of(m: &Module, f: &crate::slr1::Func, vals: &[(i64, i64)]) -> Plans {
        let range = std::rc::Rc::new(plan(m, f, vals.to_vec(), false));
        let whole = if light_body(m, f) {
            std::rc::Rc::new(plan(m, f, vals.to_vec(), true))
        } else {
            range.clone()
        };
        Plans { range, whole }
    }
}

impl Planner<'_> {
    /// Plans the regions nested in region `r`, innermost first, then `r`.
    fn region(&mut self, r: u32, on_stack: &mut Vec<bool>, depth: u32) -> Result<(), Fail> {
        let m = self.m;
        let ri = r as usize;
        // Lowering reports a malformed region; this only skips it.
        if ri >= m.regions.len() || on_stack[ri] || depth >= MAX_DEPTH {
            return Ok(());
        }
        on_stack[ri] = true;
        for &oi in &m.regions[ri].ops {
            let o = m.ops[oi as usize];
            // A light loop keeps its scalars in variables, so its body
            // runs inline and never calls a chunk (`Lower::region`).
            if (o.kind == op::FOR || o.kind == op::WHILE) && light_loop(m, &o) {
                continue;
            }
            for k in 0..o.n_regions as usize {
                self.region(m.region_of(&o, k), on_stack, depth + 1)?;
            }
        }
        on_stack[ri] = false;
        let ops = &m.regions[ri].ops;
        let end = ops
            .iter()
            .position(|&oi| m.ops[oi as usize].kind == op::YIELD)
            .unwrap_or(ops.len());
        if end == 0 {
            return Ok(());
        }
        // Builds of windows of `MEASURE_OPS` ops give each op's instruction
        // count without holding the whole region's IR; ops then fill chunks
        // greedily up to the budget, and each chunk is built once more.
        let mut cost = Vec::with_capacity(end);
        let mut a = 0;
        while a < end {
            let b = (a + MEASURE_OPS).min(end);
            let (_, after) = build(
                self.m,
                self.fi,
                self.target,
                FnBody::Range(r, a, b),
                self.chunks,
                self.facts,
                self.plans,
                true,
            )?;
            let mut prev = None;
            for n in after {
                // The first op also carries the function's fixed setup.
                cost.push(n - prev.unwrap_or(0));
                prev = Some(n);
            }
            a = b;
        }
        if cost.iter().sum::<usize>() <= CHUNK_INSTS {
            return Ok(());
        }
        let mut cuts = Vec::new();
        let (mut start, mut sum) = (0, 0);
        for (k, &n) in cost.iter().enumerate() {
            if k > start && sum + n > CHUNK_INSTS {
                cuts.push((start, k));
                start = k;
                sum = 0;
            }
            sum += n;
        }
        cuts.push((start, end));
        for (a, b) in cuts {
            let (func, _) = build(
                self.m,
                self.fi,
                self.target,
                FnBody::Range(r, a, b),
                self.chunks,
                self.facts,
                self.plans,
                false,
            )?;
            let bytes = finish_fn(func, self.target)?;
            let role = (0..SLR1_ENTRY_COUNT).find(|&k| m.entries[k] == self.fi);
            let role = role.map_or("fn", |k| ENTRY_NAMES[k]);
            let offset = self.code.place(bytes, format!("{role}_r{r}_ops{a}_{b}"))?;
            self.chunks.entry(r).or_default().push(Chunk {
                start: a,
                end: b,
                offset,
            });
        }
        Ok(())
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
fn compile_fn(
    m: &Module,
    fi: u32,
    target: &Target,
    body: FnBody,
    chunks: &Chunks,
    facts: &SlotFacts,
    plans: &Plans,
) -> Result<Vec<u8>, Fail> {
    finish_fn(
        build(m, fi, target, body, chunks, facts, plans, false)?.0,
        target,
    )
}

/// The Cranelift function for `body` of function `fi`, not yet compiled.
/// With `measure`, also the function's instruction count after each op
/// of a `FnBody::Range`.
#[allow(clippy::too_many_arguments)]
fn build(
    m: &Module,
    fi: u32,
    target: &Target,
    body: FnBody,
    chunks: &Chunks,
    facts: &SlotFacts,
    plans: &Plans,
    measure: bool,
) -> Result<(Function, Vec<usize>), Fail> {
    let isa = &*target.isa;
    let cc: CallConv = isa.default_call_conv();
    let mut sig = Signature::new(cc);
    sig.params.push(AbiParam::new(PTR));
    sig.params.push(AbiParam::new(PTR));
    sig.returns.push(AbiParam::new(I32));
    let mut func = Function::with_name_signature(UserFuncName::default(), sig);
    let after;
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
        // A light body is lowered as a light loop's body is: its promoted
        // scalars live in variables from the entry, which loads those that
        // it touches, and every write outside a nested loop also stores at
        // once, so memory holds the interpreter's values at the return.
        let light = matches!(body, FnBody::Whole) && light_body(m, f);
        let promo = if light {
            plans.whole.clone()
        } else {
            plans.range.clone()
        };
        let body_local = if light {
            body_local_slots(m, f, &promo, facts)
        } else {
            HashSet::default()
        };
        let mut l = Lower {
            b,
            m,
            f,
            o: m.off,
            frame,
            sigs,
            native_round: target.native_round,
            native_fma: target.native_fma,
            on_stack: vec![false; m.regions.len()],
            depth: 0,
            msg_slot: None,
            tmp: None,
            fail,
            uses_adj: false,
            folds: Vec::new(),
            promo,
            body_local,
            deferred_adj: None,
            vars: Default::default(),
            shadows: Default::default(),
            marks: Default::default(),
            scopes: Vec::new(),
            written: Default::default(),
            tape,
            tape_used: false,
            ghost: false,
            peel: target.peel,
            block_simd: target.peel,
            reserved_ahead: false,
            foreign: None,
            guarded: false,
            uses: None,
            lazy_plans: Default::default(),
            light_depth: 0,
            held: Vec::new(),
            peeled_last: false,
            skip_adj_index: false,
            light_base: 0,
            chunks,
            facts,
            local_slots: Default::default(),
            unrolled: Vec::new(),
            code_base,
            op_insts: measure.then(Vec::new),
        };
        l.b.switch_to_block(start);
        let light = light && !l.promo.slots.is_empty();
        if light {
            l.enter_light_body();
        }
        match body {
            FnBody::Whole => {
                l.region(f.body)?;
            }
            FnBody::Range(r, start, end) => l.region_range(r, start, end)?,
        }
        if light {
            l.light_depth -= 1;
        }
        debug_assert!(l.scopes.is_empty());
        after = l.op_insts.take().unwrap_or_default();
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
    Ok((func, after))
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

/// Whether op `o` computes its output from its inputs alone, cannot fail,
/// and costs a callout (the second item) or not.
fn pure_op(o: &Op) -> Option<bool> {
    match o.kind {
        op::UNARY => match o.sub {
            // Callouts that may throw (or saturating integer ops).
            un::INV_LOGIT
            | un::LOGIT
            | un::INEG
            | un::LOG1M
            | un::IABS
            | un::TABLE
            | un::DIGAMMA
            | un::LOG1P_EXP => None,
            s if s >= un::COUNT => None,
            un::NEG | un::SQRT | un::SQUARE | un::FABS | un::INV | un::NOT => Some(false),
            un::FLOOR | un::CEIL | un::TRUNC => Some(false),
            _ => Some(true),
        },
        op::BINARY => match o.sub {
            bin::ADD | bin::SUB | bin::MUL | bin::DIV => Some(false),
            bin::POW => Some(true),
            _ => None,
        },
        _ => None,
    }
}

/// Whether op `o` hands the runtime pointers to its operands' slots, so
/// that `plan` must keep them in memory. A message (Reject, FatalError,
/// Print) copies its scalar operands to the stack (`message_op`), so only
/// a longer operand, whose slots are never promoted, is passed in place.
fn passes_pointers(m: &Module, o: &Op) -> bool {
    match o.kind {
        op::CALL_KERNEL => !density_pullback(o),
        op::REJECT | op::FATAL_ERROR | op::PRINT => {
            (0..o.n_in as usize).any(|k| m.ty(m.input(o, k)).len != 1)
        }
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

/// Module facts that decide which promoted slots a loop never needs to
/// store (see `Lower::local_slots`).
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
    /// Per op, the index of its own KernelCtx among the frame's contexts
    /// after the per-site ones: CallKernel and Rng ops count from 0 in op
    /// order, as the runtime lays them out (`IrFrame::ctxs`).
    op_ctx: Vec<u32>,
    n_op_ctxs: u32,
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

/// Function `fi` as built for a whole-function compile, in Cranelift's
/// text form, for tests of the code's shape.
#[cfg(test)]
pub(crate) fn function_clif(m: &Module, fi: u32, level: u32) -> Result<String, Fail> {
    let target = make_isa(&crate::Options {
        abi_version: crate::slr1::ABI_VERSION,
        flags: 0,
        opt_level: level,
        reserved: 0,
    })?;
    let f = &m.functions[fi as usize];
    let plans = Plans::of(m, f, &multi_vals(m));
    let facts = slot_facts(m);
    let (func, _) = build(
        m,
        fi,
        &target,
        FnBody::Whole,
        &Chunks::default(),
        &facts,
        &plans,
        false,
    )?;
    Ok(func.display().to_string())
}

/// The values that `sources` reads in place, for tests.
#[cfg(test)]
pub(crate) fn sourced_values(m: &Module) -> Vec<u32> {
    sources(m).into_keys().collect()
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
    SlotFacts {
        escapes: w.escapes,
        in_slot,
        sources: sources(m),
        consts,
        op_ctx,
        n_op_ctxs,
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

/// Whether For or While `o` is a light loop (see `Promo`): its regions
/// pass no pointer to a callout other than a kernel and hold fewer than
/// `LIGHT_OPS` ops.
fn light_loop(m: &Module, o: &Op) -> bool {
    light_regions(m, (0..o.n_regions as usize).map(|k| m.region_of(o, k)))
}

/// Whether the whole body of function `f` is light, as a light loop's
/// regions are (`light_regions`).
/// Such a body (a solver callback's right-hand side, or a joint `FwdBwd`
/// model) keeps its promoted scalars in variables from its entry (see `Promo`).
fn light_body(m: &Module, f: &crate::slr1::Func) -> bool {
    let limit = if f.role == crate::slr1::ROLE_FWDBWD {
        LIGHT_OPS_FWDBWD
    } else {
        LIGHT_OPS
    };
    light_regions_limit(m, std::iter::once(f.body), limit)
}

/// Whether regions `rs` pass no pointer to a callout other than a kernel
/// and hold fewer than `LIGHT_OPS` ops together.
fn light_regions(m: &Module, rs: impl Iterator<Item = u32>) -> bool {
    light_regions_limit(m, rs, LIGHT_OPS)
}

fn light_regions_limit(m: &Module, rs: impl Iterator<Item = u32>, limit: usize) -> bool {
    fn calls(m: &Module, r: u32, depth: u32) -> bool {
        let ri = r as usize;
        if ri >= m.regions.len() || depth >= MAX_DEPTH {
            return true;
        }
        m.regions[ri].ops.iter().any(|&oi| {
            let io = m.ops[oi as usize];
            (passes_pointers(m, &io) && io.kind != op::CALL_KERNEL)
                || (0..io.n_regions as usize).any(|k| calls(m, m.region_of(&io, k), depth + 1))
        })
    }
    let mut n = 0;
    for r in rs {
        if calls(m, r, 0) {
            return false;
        }
        n += region_size(m, r, limit, 0);
    }
    n < limit
}

/// Promoted scalar slots of a light `ROLE_FWDBWD` function that never cross
/// the function boundary (not parameters, results, escaping values, or aliased
/// slots). They live purely in Cranelift SSA registers with zero loads/stores
/// to `IrFrame::vals` or `IrFrame::adj`.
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

/// Whether op `o` or any nested region touches any adjoint cell (`Sp::Adj`).
fn touches_adj(m: &Module, o: &Op, depth: u32) -> bool {
    if depth >= MAX_DEPTH {
        return true;
    }
    match o.kind {
        op::ADJ_ZERO | op::ADJ_READ | op::ADJ_ACCUM => true,
        op::CALL_KERNEL => o.sub != CALL_FORWARD && o.sub != CALL_FORWARD_SAVE_SCRATCH,
        _ => (0..o.n_regions as usize).any(|k| {
            let ri = m.region_of(o, k) as usize;
            ri < m.regions.len()
                && m.regions[ri]
                    .ops
                    .iter()
                    .any(|&qi| touches_adj(m, &m.ops[qi as usize], depth + 1))
        }),
    }
}

/// Chooses the promoted slots of function `f` (see `Promo`). With
/// `light`, the whole body is light (`light_body`) and is lowered whole, so
/// its scalars are promoted as a light loop's are.
fn plan(m: &Module, f: &crate::slr1::Func, multi_vals: Vec<(i64, i64)>, light: bool) -> Promo {
    struct Scan<'a> {
        m: &'a Module,
        f: &'a crate::slr1::Func,
        loop_slots: HashSet<(Sp, i64)>,
        pinned: HashSet<(Sp, i64)>,
        on_stack: Vec<bool>,
    }
    impl Scan<'_> {
        fn touch(&mut self, v: u32, in_loop: bool, pin: bool) {
            let t = self.m.ty(v);
            let cell = cell_at(self.f, v);
            // Longer values' slots are never promoted.
            if pin && t.len == 1 {
                self.pinned.insert((Sp::Vals, t.off));
                if let Some(at) = cell {
                    self.pinned.insert((Sp::Adj, at));
                }
            }
            if in_loop && t.len == 1 {
                self.loop_slots.insert((Sp::Vals, t.off));
                if let Some(at) = cell {
                    self.loop_slots.insert((Sp::Adj, at));
                }
            }
        }
        fn region(&mut self, r: u32, in_loop: bool, depth: u32) {
            let ri = r as usize;
            if ri >= self.m.regions.len() || self.on_stack[ri] || depth >= MAX_DEPTH {
                return;
            }
            self.on_stack[ri] = true;
            for &a in &self.m.regions[ri].args {
                self.touch(a, in_loop, false);
            }
            for &oi in &self.m.regions[ri].ops {
                let o = self.m.ops[oi as usize];
                let pin = passes_pointers(self.m, &o);
                for k in 0..o.n_in as usize {
                    self.touch(self.m.input(&o, k), in_loop, pin);
                }
                for k in 0..o.n_out as usize {
                    self.touch(self.m.output(&o, k), in_loop, pin);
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
                        } else if in_loop {
                            self.loop_slots.insert((Sp::Adj, comp));
                        }
                    }
                }
                let looping = in_loop
                    || ((o.kind == op::FOR || o.kind == op::WHILE) && light_loop(self.m, &o));
                for k in 0..o.n_regions as usize {
                    self.region(self.m.region_of(&o, k), looping, depth + 1);
                }
            }
            self.on_stack[ri] = false;
        }
    }
    let mut s = Scan {
        m,
        f,
        loop_slots: HashSet::default(),
        pinned: HashSet::default(),
        on_stack: vec![false; m.regions.len()],
    };
    s.region(f.body, light, 0);
    let multi_adj = merge_ranges(
        (0..f.val_to_adj_cell.len() as u32)
            .filter(|&v| (v as usize) < m.types.len() && m.ty(v).len >= 2)
            .filter_map(|v| cell_at(f, v).map(|at| (at, at + m.ty(v).len)))
            .collect(),
    );
    let slots = s
        .loop_slots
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

/// Whether region `r` or a region nested in it holds a For or While.
fn nests_loop(m: &Module, r: u32, depth: u32) -> bool {
    m.regions.get(r as usize).is_none_or(|reg| {
        depth >= MAX_DEPTH
            || reg.ops.iter().any(|&oi| {
                let o = m.ops[oi as usize];
                o.kind == op::FOR
                    || o.kind == op::WHILE
                    || (0..o.n_regions as usize)
                        .any(|k| nests_loop(m, m.region_of(&o, k), depth + 1))
            })
    })
}

/// Ops in region `r` and its nested regions, up to `cap`.
fn region_size(m: &Module, r: u32, cap: usize, depth: u32) -> usize {
    let ri = r as usize;
    if ri >= m.regions.len() || depth >= MAX_DEPTH {
        return cap;
    }
    let mut n = 0;
    for &oi in &m.regions[ri].ops {
        n += 1;
        let o = m.ops[oi as usize];
        for k in 0..o.n_regions as usize {
            n += region_size(m, m.region_of(&o, k), cap, depth + 1);
            if n >= cap {
                return cap;
            }
        }
    }
    n.min(cap)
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
/// A slot is promoted when a light loop (`light_loop`) of the function reads
/// or writes it, no value of two or more elements covers it (so every access
/// names it at a constant index), and no kernel gets a pointer to it. The
/// variable stands for the slot only inside the outermost light loop around
/// an access: that loop's preheader loads the variables of the promoted
/// slots that it touches, and code outside every light loop reads and writes
/// memory. Inside, a write outside every loop scope of that light loop also
/// stores the slot at once (an enclosing loop that is not light does not
/// count); a write inside a loop marks the slot dirty, and the loop stores
/// its dirty slots once per iteration. So at every loop iteration boundary, at
/// the exit of a light loop and at the return, memory holds what the
/// interpreter would have written, except in slots that nothing after the
/// light loop reads (`Lower::local_slots`): their values die with the loop
/// body that defines them, and the loop never stores them. Failing paths
/// leave promoted slots stale: a failed call's values are not used.
///
/// A light loop may call kernels: a kernel reads and writes only its
/// operands, which are pinned to memory, so the variables of the other
/// slots stay valid across the call (register allocation spills the ones
/// that a call clobbers).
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

/// One level of region nesting during lowering.
struct Scope {
    /// A loop body stores its dirty slots at the end of every iteration;
    /// an `If` arm in a loop stores them when it ends, unless the loop is
    /// `peeled`: then it passes them to the enclosing scope.
    is_loop: bool,
    /// An iteration of a loop whose last iteration is a separate copy (see
    /// `counted_loop`): the fast iterations store nothing, and the last
    /// one stores every slot that any arm of the body may write.
    peeled: bool,
    /// A loop iteration that a final iteration follows (see
    /// `counted_loop`). It stores nothing: the final iteration's code
    /// writes every slot that the body may write, so its stores leave each
    /// slot with its latest value.
    fast: bool,
    /// The loop body region of a fast iteration.
    body: u32,
    /// Promoted slots written since the last store, in first-write order.
    dirty: Vec<(Sp, i64)>,
    dirty_set: HashSet<(Sp, i64)>,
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
    o: FrameOffsets,
    frame: Value,
    sigs: Sigs,
    native_round: bool,
    native_fma: bool,
    on_stack: Vec<bool>,
    depth: u32,
    /// Stack buffer for message text, and its size.
    msg_slot: Option<(cranelift_codegen::ir::StackSlot, u32)>,
    /// Scratch for callout results (`tmp_slot`).
    tmp: Option<cranelift_codegen::ir::StackSlot>,
    fail: Block,
    uses_adj: bool,
    /// While lowering a kCompensated op: the cells that it adds to and that
    /// have a compensation cell, as (start, length, compensation start).
    folds: Vec<(i64, i64, i64)>,
    promo: std::rc::Rc<Promo>,
    /// Promoted scalar slots that never cross the function boundary (light
    /// `ROLE_FWDBWD` functions): initialized to 0.0 in registers and never
    /// loaded from or stored to `IrFrame::vals` / `IrFrame::adj`.
    body_local: HashSet<(Sp, i64)>,
    /// Deferred `Sp::Adj` promoted slots for a light `ROLE_FWDBWD` body,
    /// initialized at `(first_adj_op_index, keys)` in `f.body` so their live
    /// ranges do not span preceding forward-only loops.
    deferred_adj: Option<(usize, Vec<(Sp, i64)>)>,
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
    /// variables only. The final iteration computes and stores both arms.
    ghost: bool,
    /// Whether peeling and lazy Selects are on (see `Target::peel`).
    peel: bool,
    /// Whether FOR_BLOCK loops may run as SIMD blocks (opt levels above 0).
    /// Unlike `peel` it stays on inside a guarded loop copy, so the choice
    /// matches the interpreter's on every path.
    block_simd: bool,
    /// Skip `AdjAccum::Index` during reg-fused overflow scalar replay (the
    /// 64-lane vector loop already applied indexed writes).
    skip_adj_index: bool,
    /// Integer constants in slots that this function never writes, found
    /// on first need (see `foreign_consts`).
    foreign: Option<HashMap<i64, i64>>,
    /// Inside a loop copy chosen by a check of such constants.
    guarded: bool,
    /// The f64 pushes of the current loop body have their room reserved at
    /// the start of the iteration (see `f64_pushes`).
    reserved_ahead: bool,
    /// Uses of each value in this function, and the number of scalar values
    /// in each slot, counted on first need.
    uses: Option<(Vec<u32>, HashMap<i64, u32>)>,
    lazy_plans: HashMap<u32, std::rc::Rc<LazyPlan>>,
    /// Light loops around the current point (see `Promo`).
    light_depth: u32,
    /// One-element cells that a loop of `each_holding` keeps in variables,
    /// as a light loop keeps its promoted slots.
    held: Vec<(Sp, i64)>,
    /// The next `iteration` is the last one of a peeled loop.
    peeled_last: bool,
    /// The length of `scopes` when the outermost light loop was entered.
    /// Only the scopes above it defer the stores of promoted slots: code
    /// after that loop reads its slots from memory, even when a loop that
    /// is not light encloses it.
    light_base: usize,
    /// The chunks of this function's regions (see `compile`).
    chunks: &'a Chunks,
    facts: &'a SlotFacts,
    /// Loop bodies being unrolled (`lower_for_body`), outermost first, with
    /// the length of `scopes` at each.
    unrolled: Vec<(u32, usize)>,
    /// Per loop body, the slots that `local_slots` finds.
    local_slots: HashMap<u32, std::rc::Rc<HashSet<i64>>>,
    /// With `Some`, `region_range` records the instruction count after
    /// each op.
    op_insts: Option<Vec<usize>>,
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
        if !matches!(m.sp, Sp::Vals | Sp::Adj) || (self.light_depth == 0 && self.held.is_empty()) {
            return None;
        }
        let slot = match i {
            Ix::C(c) => m.off + c,
            Ix::D(_) if m.len == 1 => m.off,
            Ix::D(_) => return None,
        };
        let key = (m.sp, slot);
        let promoted = self.light_depth > 0 && self.promo.slots.contains(&key);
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
        if self.light_depth > 0
            && self
                .promo
                .slots
                .iter()
                .any(|&(sp, s)| sp == m.sp && s >= lo && s < hi)
        {
            return true;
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
            let base = self.light_base;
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
                    if key.0 == Sp::Vals && self.unrolled_local(key.1) {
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
    /// The promoted `vals` slots that no code outside the outermost light
    /// loop around this point reads, so its iterations need not store
    /// them: every scalar value of the slot is defined inside a loop body
    /// of that light loop (not as an argument of the body), and no read of
    /// it escapes its scope (`SlotFacts`). Code inside the light loop reads
    /// such a slot from its variable, and memory holds the value only for
    /// readers after the loop, of which there are none. The body is the
    /// outermost For body around this point inside the light loop.
    fn local_slots(&mut self) -> std::rc::Rc<HashSet<i64>> {
        let base = self.light_base.min(self.scopes.len());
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
    /// Whether `slot` is local (`local_slots`) to the body of a loop that
    /// is being unrolled inside the outermost light loop: a write there
    /// that no loop scope defers needs no store either.
    fn unrolled_local(&mut self, slot: i64) -> bool {
        let base = self.light_base;
        let Some(&(body, _)) = self.unrolled.iter().find(|u| u.1 >= base) else {
            return false;
        };
        self.local_set(body).contains(&slot)
    }
    /// Stores the slots that the innermost loop body has left dirty.
    fn flush_loop(&mut self) {
        let Some(s) = self.scopes.iter_mut().rev().find(|s| s.is_loop) else {
            return;
        };
        let dirty = std::mem::take(&mut s.dirty);
        s.dirty_set.clear();
        if s.fast {
            return;
        }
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
            for &key in &s.dirty {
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

    fn push_scope(&mut self, is_loop: bool, fast: bool) {
        self.scopes.push(Scope {
            is_loop,
            fast,
            peeled: fast,
            body: NONE,
            dirty: Vec::new(),
            dirty_set: Default::default(),
            marked: Vec::new(),
        });
    }
    /// Leaves a scope. A loop must have stored its dirty slots; an arm's
    /// dirty slots pass to the enclosing loop scope inside the outermost
    /// light loop, or are stored now when there is none. Shadow facts made
    /// inside the scope end with it.
    fn pop_scope(&mut self) {
        let s = self.scopes.pop().expect("scope stack");
        for slot in s.marked {
            self.marks.remove(&slot);
        }
        debug_assert!(!s.is_loop || s.dirty.is_empty());
        if s.dirty.is_empty() {
            return;
        }
        let base = self.light_base.min(self.scopes.len());
        // An arm stores what it wrote when it ends. Deferring the stores to
        // the trip's end would make every join after the arm merge the
        // variables of those slots, and the loop carry them, even when
        // nothing after the arm reads them (the arms of a recorded loop,
        // one per shape, each write their own slots).
        let peeled = self.scopes[base..]
            .iter()
            .rev()
            .find(|p| p.is_loop)
            .is_some_and(|p| p.peeled);
        let (now, defer): (Vec<_>, Vec<_>) = if s.is_loop || peeled {
            (Vec::new(), s.dirty)
        } else {
            (s.dirty, Vec::new())
        };
        let local = if now.is_empty() {
            Default::default()
        } else {
            self.local_slots()
        };
        for key in now {
            if self.ghost || local.contains(&key.1) {
                continue;
            }
            let v = self.var_of(key);
            let x = self.b.use_var(v);
            let (p, k) = self.slot_addr(key);
            self.b.ins().store(mem(), x, p, k);
        }
        if defer.is_empty() {
            return;
        }
        match self.scopes[base..].iter_mut().rev().find(|p| p.is_loop) {
            Some(p) => {
                for key in defer {
                    if p.dirty_set.insert(key) {
                        p.dirty.push(key);
                    }
                }
            }
            None => {
                for key in defer {
                    let v = self.var_of(key);
                    let x = self.b.use_var(v);
                    let (p, k) = self.slot_addr(key);
                    self.b.ins().store(mem(), x, p, k);
                }
            }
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
        self.b.ins().select(c, one, zero)
    }
    fn nonzero(&mut self, x: Value) -> Value {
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

    /// `each`, with the one-element cells of `cells` in variables for the
    /// loop: a cell that every trip adds into otherwise carries each sum
    /// through memory to the next trip (a store, then a load of it). The
    /// additions keep their order, so the sum is the same bit for bit. A
    /// cell must not be reached through another `Mem` of a different
    /// length in the loop; promoted and folded cells stay as they are.
    fn each_holding(
        &mut self,
        len: i64,
        cells: &[Mem],
        body: &mut Body<'_, 'a, 'b>,
    ) -> Result<(), Fail> {
        let mut held = Vec::new();
        if len > UNROLL {
            for &c in cells {
                let key = (c.sp, c.off);
                let ok = c.len == 1 && matches!(c.sp, Sp::Vals | Sp::Adj);
                if ok
                    && !held.iter().any(|h: &(Mem, (Sp, i64))| h.1 == key)
                    && self.slot_of(c, Ix::C(0)).is_none()
                    && self.fold_comp(c).is_none()
                {
                    let x = self.ld(c, Ix::C(0));
                    self.held.push(key);
                    let v = self.var_of(key);
                    self.b.def_var(v, x);
                    held.push((c, key));
                }
            }
        }
        let r = self.each(len, body);
        for (c, key) in held {
            let v = self.var_of(key);
            let x = self.b.use_var(v);
            self.held.retain(|&h| h != key);
            self.vars.remove(&key);
            self.st(c, Ix::C(0), x);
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
            || self.light_depth == 0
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

    // ---- callouts ----

    fn fn_ptr(&mut self, id: u32) -> Value {
        let table = self.field(self.o.fns);
        self.b.ins().load(PTR, fixed(), table, (id * 8) as i32)
    }
    fn call_un(&mut self, id: u32, x: Value) -> Value {
        let p = self.fn_ptr(id);
        let c = self.b.ins().call_indirect(self.sigs.un, p, &[x]);
        self.b.inst_results(c)[0]
    }
    fn call_bin(&mut self, id: u32, x: Value, y: Value) -> Value {
        let p = self.fn_ptr(id);
        let c = self.b.ins().call_indirect(self.sigs.bin, p, &[x, y]);
        self.b.inst_results(c)[0]
    }
    /// Returns 1 from the entry when the i32 status is nonzero.
    fn check(&mut self, status: Value) {
        let has_dirty = self
            .scopes
            .iter()
            .any(|s| s.dirty.iter().any(|key| key.0 != Sp::Vals));
        let cont = self.b.create_block();
        if !has_dirty {
            self.b.ins().brif(status, self.fail, &[], cont, &[]);
        } else {
            let fail_flush = self.b.create_block();
            self.b.set_cold_block(fail_flush);
            self.b.ins().brif(status, fail_flush, &[], cont, &[]);
            self.b.switch_to_block(fail_flush);
            self.flush_dirty_for_fail();
            self.b.ins().jump(self.fail, &[]);
        }
        self.b.switch_to_block(cont);
    }
    /// Writes `text` into the message buffer; returns its address and length.
    fn message(&mut self, text: &[u8]) -> Result<(Value, Value), Fail> {
        let need = (text.len() as i64 + 7) & !7;
        if need > MAX_STACK_BUF {
            return Err((
                ERR_UNSUPPORTED,
                format!("a message of {} bytes is too long", text.len()),
            ));
        }
        let slot = match self.msg_slot {
            Some((s, size)) if size as i64 >= need => s,
            _ => {
                // One buffer, sized for the longest message of the module.
                let longest = self.m.messages.iter().map(|s| s.len()).max().unwrap_or(0);
                let size = ((longest.max(text.len()).max(64) + 7) & !7) as u32;
                let s = self.b.create_sized_stack_slot(StackSlotData::new(
                    StackSlotKind::ExplicitSlot,
                    size,
                    3,
                ));
                self.msg_slot = Some((s, size));
                s
            }
        };
        for (k, chunk) in text.chunks(8).enumerate() {
            let mut w = [0u8; 8];
            w[..chunk.len()].copy_from_slice(chunk);
            let x = self.iconst(i64::from_le_bytes(w));
            self.b.ins().stack_store(PTR, x, slot, (k * 8) as i32);
        }
        let p = self.b.ins().stack_addr(PTR, slot, 0);
        let n = self.iconst(text.len() as i64);
        Ok((p, n))
    }
    /// Calls FN_REJECT with `text` and returns 1. Ends the current block.
    fn raise(&mut self, text: &[u8]) -> Result<(), Fail> {
        self.flush_dirty_for_fail();
        let (p, n) = self.message(text)?;
        let f = self.fn_ptr(fns::REJECT);
        let frame = self.frame;
        self.b.ins().call_indirect(self.sigs.msg, f, &[frame, p, n]);
        self.b.ins().jump(self.fail, &[]);
        Ok(())
    }
    fn raise_if(&mut self, cond: Value, text: &'static [u8]) -> Result<(), Fail> {
        self.cold_if(cond, true, |l| l.raise(text))
    }
    fn check_frame(&mut self, need: i64, field: u32, text: &'static [u8]) {
        let have = self.load_i64(field);
        let short = self.b.ins().icmp_imm_s(IntCC::SignedLessThan, have, need);
        // Fails only for a malformed message buffer, which a static text
        // never is.
        let _ = self.raise_if(short, text);
    }

    /// The interpreter's checked_index: `raw` (an f64 holding an integer)
    /// as an index into `size` elements.
    ///
    /// The fast test (the truncation lies in [0, size) and converts back to
    /// `raw`) holds exactly when the interpreter's checks pass with that
    /// index; otherwise a cold block runs those checks, which then fail.
    fn checked_index(&mut self, raw: Value, size: i64) -> Result<Value, Fail> {
        let i = self.as_i64(raw);
        let back = self.i_to_f(i);
        let whole = self.b.ins().fcmp(FloatCC::Equal, back, raw);
        let inside = self.b.ins().icmp_imm_s(IntCC::UnsignedLessThan, i, size);
        let ok = self.b.ins().band(whole, inside);
        let cold = self.b.create_block();
        let cont = self.b.create_block();
        self.b.set_cold_block(cold);
        self.b.ins().brif(ok, cont, &[], cold, &[]);
        self.b.switch_to_block(cold);
        self.checked_index_slow(raw, i, size)?;
        self.b.ins().jump(cont, &[]);
        self.b.switch_to_block(cont);
        Ok(i)
    }

    /// `run_start` of the start held by `idx`, a constant when it is a
    /// Const whose run fits.
    fn run_start_of(&mut self, idx: u32, im: Mem, n: i64, size: i64) -> Result<Value, Fail> {
        match self.const_indices(idx, size).as_deref() {
            Some(&[k]) if k + n <= size => Ok(self.iconst(k)),
            _ => self.run_start(im, n, size),
        }
    }

    /// The start of a run of `n` elements of a value of `size` (kGatherRun),
    /// checked as the interpreter checks it: the start, then the end.
    fn run_start(&mut self, im: Mem, n: i64, size: i64) -> Result<Value, Fail> {
        let raw = self.ld(im, Ix::C(0));
        let start = self.checked_index(raw, size)?;
        let last = self.b.ins().iadd_imm_s(start, n - 1);
        let past = self
            .b
            .ins()
            .icmp_imm_s(IntCC::SignedGreaterThanOrEqual, last, size);
        self.cold_if(past, false, |l| {
            let at = l.fconst(size as f64);
            let i = l.iconst(size);
            l.checked_index_slow(at, i, size)
        })?;
        Ok(start)
    }

    /// Pointer to element `start` of value `v`.
    fn run_ptr(&mut self, v: u32, start: Value) -> Value {
        let p = self.vptr(v);
        let sh = self.b.ins().ishl_imm_s(start, 3);
        self.b.ins().iadd(p, sh)
    }

    /// `start + i`, element `i` of a run.
    fn run_index(&mut self, start: Value, i: Ix) -> Value {
        match i {
            Ix::C(c) => self.b.ins().iadd_imm_s(start, c),
            Ix::D(v) => self.b.ins().iadd(start, v),
        }
    }

    /// The interpreter's checks of an index, in its order and with its
    /// errors; `i` is `raw` truncated.
    fn checked_index_slow(&mut self, raw: Value, i: Value, size: i64) -> Result<(), Fail> {
        let lo = self.fconst(-9.0e15);
        let hi = self.fconst(9.0e15);
        let a = self.b.ins().fcmp(FloatCC::GreaterThanOrEqual, raw, lo);
        let c = self.b.ins().fcmp(FloatCC::LessThanOrEqual, raw, hi);
        let back = self.i_to_f(i);
        let whole = self.b.ins().fcmp(FloatCC::Equal, back, raw);
        let ok = self.b.ins().band(a, c);
        let ok = self.b.ins().band(ok, whole);
        let not_ok = self.b.ins().bxor_imm_u(ok, 1);
        self.raise_if(not_ok, b"StanLIR: index is not an integer")?;
        let oob = self
            .b
            .ins()
            .icmp_imm_s(IntCC::UnsignedGreaterThanOrEqual, i, size);
        self.cold_if(oob, true, |l| {
            l.flush_dirty_for_fail();
            let f = l.fn_ptr(fns::INDEX_ERR);
            let n = l.iconst(size);
            let frame = l.frame;
            l.b.ins().call_indirect(l.sigs.index, f, &[frame, i, n]);
            l.b.ins().jump(l.fail, &[]);
            Ok(())
        })
    }

    /// The element of `ty_of` that inputs [first, first + count) of the op
    /// select (the interpreter's flat_index).
    fn flat_index(
        &mut self,
        oi: u32,
        o: &Op,
        first: usize,
        count: usize,
        ty_of: u32,
    ) -> Result<Ix, Fail> {
        let t = *self.m.ty(ty_of);
        if count == 1 && t.rank != 1 && self.len(self.m.input(o, first)) == 1 {
            let v = self.m.input(o, first);
            return self.index_of(v, t.len);
        }
        if count != t.rank as usize {
            return bad(
                oi,
                o,
                format!("{count} indices into a rank-{} value", t.rank),
            );
        }
        // The constant part of the flat index, and the computed part.
        let mut fixed: i64 = 0;
        let mut flat: Option<Value> = None;
        let mut stride: i64 = 1;
        for j in 0..count {
            let d = if t.layout == 0 { j } else { count - 1 - j };
            let v = self.m.input(o, first + d);
            if self.len(v) < 1 {
                return bad(oi, o, "an empty index");
            }
            match self.index_of(v, t.dims[d] as i64)? {
                Ix::C(c) => fixed += c * stride,
                Ix::D(i) => {
                    let term = if stride == 1 {
                        i
                    } else {
                        self.b.ins().imul_imm_s(i, stride)
                    };
                    flat = Some(match flat {
                        None => term,
                        Some(f) => self.b.ins().iadd(f, term),
                    });
                }
            }
            stride *= t.dims[d] as i64;
        }
        Ok(match flat {
            None => Ix::C(fixed),
            Some(f) if fixed == 0 => Ix::D(f),
            Some(f) => Ix::D(self.b.ins().iadd_imm_s(f, fixed)),
        })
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
        let slot = self.b.create_sized_stack_slot(StackSlotData::new(
            StackSlotKind::ExplicitSlot,
            (n_tmp * 8) as u32,
            3,
        ));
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
        // Chunks run where no promoted variable is live (see `compile`).
        let all: &'a Chunks = self.chunks;
        let chunks = match &lazy {
            None if self.light_depth == 0 && !self.ghost => all.get(&r),
            _ => None,
        };
        let ops = &self.m.regions[ri].ops;
        let (mut k, mut next) = (0, 0);
        let is_body = r == self.f.body;
        while k < ops.len() {
            if is_body {
                if let Some((at, _)) = self.deferred_adj {
                    if k == at {
                        let (_, keys) = self.deferred_adj.take().unwrap();
                        self.load_promoted(keys);
                    }
                }
            }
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
        for &oi in &self.m.regions[ri].ops[start..end] {
            let o = self.m.ops[oi as usize];
            self.op(oi, &o)?;
            if let Some(v) = &mut self.op_insts {
                v.push(self.b.func.dfg.num_insts());
            }
        }
        self.depth -= 1;
        self.on_stack[ri] = false;
        Ok(())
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

    /// Lazy Selects apply in iterations that a final iteration follows, to
    /// the Selects of the loop body itself: the final iteration runs each of
    /// those, so it computes both arms' chains again. (A Select in an If arm
    /// might not run then, and its chains would keep deferred values.)
    fn lazy_on(&self, r: u32) -> bool {
        self.peel
            && !self.ghost
            && self
                .scopes
                .iter()
                .rev()
                .find(|s| s.is_loop)
                .is_some_and(|s| s.fast && s.body == r)
    }

    /// Finds the Selects of region `r` whose arms can run only when taken.
    ///
    /// An arm qualifies with the chain of ops of this region that computes
    /// it, where each op is pure (`pure_op`), has one scalar output that one
    /// op reads (the next op of the chain or the Select) and that lives in a
    /// promoted slot of its own. No other op between the chain and the
    /// Select may write a slot that the chain reads. Then skipping the
    /// untaken arm changes nothing that this iteration observes; the final
    /// iteration of the loop computes both arms, so memory ends as the
    /// interpreter leaves it.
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
                    let Some(cost) = pure_op(o) else { continue };
                    let n_in = if o.kind == op::UNARY { 1 } else { 2 };
                    if q >= p
                        || plan.deferred.contains(&oi)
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

    // ---- ops ----

    fn op(&mut self, oi: u32, o: &Op) -> Result<(), Fail> {
        let need = |n_in: u16, n_out: u16| -> Result<(), Fail> {
            if o.n_in < n_in || o.n_out < n_out {
                return bad(oi, o, format!("needs {n_in} inputs and {n_out} outputs"));
            }
            Ok(())
        };
        match o.kind {
            op::CONST => {
                need(0, 1)?;
                let y = self.m.output(o, 0);
                let n = self.len(y);
                let at = o.aux as i64;
                if at + n > self.m.pool.len() as i64 {
                    return bad(oi, o, "constant lies outside the pool");
                }
                if self.facts.sources.contains_key(&y) {
                    // Every reader takes the value from the pool.
                    return Ok(());
                }
                let ym = self.vm(y);
                let c = self.m.pool.get(at as usize).copied().unwrap_or(0.0);
                if n == 1 && c == c.trunc() && c.abs() <= EXACT_F64_INT as f64 {
                    // An integer constant also gets a shadow.
                    let s = self.iconst(c as i64);
                    let f = self.fconst(c);
                    self.st_int(y, s, f, (c as i64, c as i64));
                } else if n <= CONST_IMMEDIATE {
                    for k in 0..n {
                        let x = self.fconst(self.m.pool[(at + k) as usize]);
                        self.st(ym, Ix::C(k), x);
                    }
                } else {
                    let pool = self.field(self.o.pool);
                    self.copy(ym, Mem::raw(pool, at), n)?;
                }
            }
            op::ARG => {
                need(0, 1)?;
                let y = self.m.output(o, 0);
                let data = self.field(self.o.data);
                let null = self.b.ins().icmp_imm_s(IntCC::Equal, data, 0);
                self.raise_if(null, b"StanLIR: no data bound")?;
                if self.facts.sources.contains_key(&y) {
                    // Every reader takes the value from the data.
                    return Ok(());
                }
                let ym = self.vm(y);
                self.copy(ym, Mem::raw(data, o.aux as i64), self.len(y))?;
            }
            op::UNARY => self.unary(oi, o)?,
            op::BINARY => self.binary(oi, o)?,
            op::TERNARY => {
                need(3, 1)?;
                if o.sub != TERNARY_FMA && o.sub != TERNARY_LOG_MIX {
                    return bad(oi, o, format!("unknown ternary op {}", o.sub));
                }
                // A contracted Fma fuses where the target has the
                // instruction and is (a * b) + c where it has none; an
                // explicit fma() must round once.
                let contracted = o.sub == TERNARY_FMA && o.aux & FMA_CONTRACTED != 0;
                let neg_product = contracted && o.aux & FMA_NEG_PRODUCT != 0;
                let neg_addend = contracted && o.aux & FMA_NEG_ADDEND != 0;
                if o.sub == TERNARY_FMA && !contracted && !self.native_fma {
                    return unsupported(
                        oi,
                        o,
                        "Fma needs a fused multiply-add instruction; this target's \
                         baseline has none and std::fma has no callout",
                    );
                }
                let fuse = self.native_fma;
                let (a, b, c, y) = (
                    self.m.input(o, 0),
                    self.m.input(o, 1),
                    self.m.input(o, 2),
                    self.m.output(o, 0),
                );
                let n = self.len(y);
                self.bcast(oi, o, &[a, b, c], n)?;
                let (la, lb, lc) = (self.len(a), self.len(b), self.len(c));
                let (am, bm, cm, ym) = (self.vm(a), self.vm(b), self.vm(c), self.vm(y));
                self.each(n, &mut |l, i| {
                    let mut x = l.ld(am, bix(la, i));
                    let z = l.ld(bm, bix(lb, i));
                    let mut w = l.ld(cm, bix(lc, i));
                    if neg_product {
                        x = l.b.ins().fneg(x);
                    }
                    if neg_addend {
                        w = l.b.ins().fneg(w);
                    }
                    let r = if o.sub == TERNARY_LOG_MIX {
                        l.call_value(fns::SPECIAL_VALUE, SPECIAL_LOG_MIX, &[x, z, w])
                    } else if fuse {
                        l.b.ins().fma(x, z, w)
                    } else {
                        let p = l.b.ins().fmul(x, z);
                        l.b.ins().fadd(p, w)
                    };
                    l.st(ym, i, r);
                    Ok(())
                })?;
            }
            op::CMP => {
                need(2, 1)?;
                let cc = match o.sub {
                    cmp::LT => FloatCC::LessThan,
                    cmp::LE => FloatCC::LessThanOrEqual,
                    cmp::GT => FloatCC::GreaterThan,
                    cmp::GE => FloatCC::GreaterThanOrEqual,
                    cmp::EQ => FloatCC::Equal,
                    cmp::NE => FloatCC::NotEqual,
                    s => return bad(oi, o, format!("unknown comparison {s}")),
                };
                let (a, b, y) = (self.m.input(o, 0), self.m.input(o, 1), self.m.output(o, 0));
                let n = self.len(y);
                self.bcast(oi, o, &[a, b], n)?;
                let (la, lb) = (self.len(a), self.len(b));
                let (am, bm, ym) = (self.vm(a), self.vm(b), self.vm(y));
                self.each(n, &mut |l, i| {
                    let x = l.ld(am, bix(la, i));
                    let z = l.ld(bm, bix(lb, i));
                    let c = l.b.ins().fcmp(cc, x, z);
                    let r = l.bool_f64(c);
                    l.st(ym, i, r);
                    Ok(())
                })?;
            }
            op::SELECT => {
                need(3, 1)?;
                let (c, a, b, y) = (
                    self.m.input(o, 0),
                    self.m.input(o, 1),
                    self.m.input(o, 2),
                    self.m.output(o, 0),
                );
                let n = self.len(y);
                self.bcast(oi, o, &[c, a, b], n)?;
                let (lc, la, lb) = (self.len(c), self.len(a), self.len(b));
                let (cm, am, bm, ym) = (self.vm(c), self.vm(a), self.vm(b), self.vm(y));
                self.each(n, &mut |l, i| {
                    let cv = l.ld(cm, bix(lc, i));
                    let take_a = l.nonzero(cv);
                    let x = l.ld(am, bix(la, i));
                    let z = l.ld(bm, bix(lb, i));
                    // A select of the doubles' bits keeps -0.0 and NaNs.
                    let r = l.b.ins().select(take_a, x, z);
                    l.st(ym, i, r);
                    Ok(())
                })?;
            }
            op::CAST => {
                need(1, 1)?;
                let (x, y) = (self.m.input(o, 0), self.m.output(o, 0));
                let n = self.len(y);
                if self.len(x) < n {
                    return bad(oi, o, "input shorter than output");
                }
                let (xm, ym) = (self.vm(x), self.vm(y));
                let sub = o.sub;
                if sub > CAST_TO_I1 {
                    return bad(oi, o, format!("unknown cast {sub}"));
                }
                self.each(n, &mut |l, i| {
                    let v = l.ld(xm, i);
                    let r = match sub {
                        CAST_TO_F64 => v,
                        CAST_TO_I32 => {
                            let lo = l.fconst(i32::MIN as f64);
                            let hi = l.fconst(i32::MAX as f64);
                            let a = l.b.ins().fcmp(FloatCC::GreaterThanOrEqual, v, lo);
                            let c = l.b.ins().fcmp(FloatCC::LessThanOrEqual, v, hi);
                            let ok = l.b.ins().band(a, c);
                            let not_ok = l.b.ins().bxor_imm_u(ok, 1);
                            l.raise_if(not_ok, b"StanLIR: real value out of the range of int")?;
                            l.round(fns::TRUNC, v)
                        }
                        _ => {
                            let c = l.nonzero(v);
                            l.bool_f64(c)
                        }
                    };
                    l.st(ym, i, r);
                    Ok(())
                })?;
            }
            op::EXTRACT => {
                need(1, 1)?;
                let x = self.m.input(o, 0);
                let at = self.flat_index(oi, o, 1, o.n_in as usize - 1, x)?;
                let xm = self.vm(x);
                let v = self.ld(xm, at);
                let ym = self.vm(self.m.output(o, 0));
                self.st(ym, Ix::C(0), v);
            }
            op::INSERT => self.insert(oi, o)?,
            op::GATHER => {
                need(2, 1)?;
                let (x, idx, y) = (self.m.input(o, 0), self.m.input(o, 1), self.m.output(o, 0));
                let (n, size) = (self.len(y), self.len(x));
                let (xm, im, ym) = (self.vm(x), self.vm(idx), self.vm(y));
                // A run by its start (kGatherRun), or by Const indices that
                // run up by one (`const_run`).
                let start = if o.law & GATHER_RUN != 0 {
                    if self.len(idx) != 1 {
                        return bad(oi, o, "a run gather takes one start");
                    }
                    Some(self.run_start_of(idx, im, n, size)?)
                } else {
                    if self.len(idx) < n {
                        return bad(oi, o, "fewer indices than outputs");
                    }
                    self.const_run(idx, n, size).map(|k| self.iconst(k))
                };
                if let Some(start) = start {
                    let mut one = |l: &mut Self, i: Ix| {
                        let at = l.run_index(start, i);
                        let v = l.ld(xm, Ix::D(at));
                        l.st(ym, i, v);
                        Ok(())
                    };
                    let disjoint = Self::apart(xm, size, ym, n);
                    if n >= BULK_MIN
                        && disjoint
                        && self.unpromoted(xm, size)
                        && self.unpromoted(ym, n)
                    {
                        let src = self.run_ptr(x, start);
                        let dst = self.mem_ptr(ym);
                        let k = self.iconst(n);
                        self.bulk2(fns::BULK_COPY, dst, src, k);
                    } else if n >= 2 * COPY_CHUNK
                        && self.unpromoted(xm, size)
                        && self.unpromoted(ym, n)
                    {
                        self.each_x2(
                            n,
                            &mut |l, i| {
                                let at = l.run_index(start, i);
                                let v = l.ld2(xm, Ix::D(at));
                                l.st2(ym, i, v);
                                Ok(())
                            },
                            &mut one,
                        )?;
                    } else {
                        self.each(n, &mut one)?;
                    }
                } else {
                    let ks = self.const_indices(idx, size);
                    if let Some(ks) = ks.filter(|_| n <= UNROLL) {
                        for (i, k) in (0..n).zip(ks) {
                            let v = self.ld(xm, Ix::C(k));
                            self.st(ym, Ix::C(i), v);
                        }
                    } else if n >= BULK_MIN
                        && Self::apart(ym, n, xm, size)
                        && Self::apart(ym, n, im, n)
                        && self.unpromoted(xm, size)
                        && self.unpromoted(im, n)
                        && self.unpromoted(ym, n)
                    {
                        let (d, p) = (self.mem_ptr(ym), self.mem_ptr(xm));
                        self.bulk_index(fns::BULK_GATHER, d, p, size, im, n)?;
                    } else {
                        self.each(n, &mut |l, i| {
                            let raw = l.ld(im, i);
                            let k = l.checked_index(raw, size)?;
                            let v = l.ld(xm, Ix::D(k));
                            l.st(ym, i, v);
                            Ok(())
                        })?;
                    }
                }
            }
            op::SCATTER_ADD => {
                need(3, 1)?;
                let (base, idx, v, y) = (
                    self.m.input(o, 0),
                    self.m.input(o, 1),
                    self.m.input(o, 2),
                    self.m.output(o, 0),
                );
                let size = self.len(y);
                let (n_idx, lv) = (self.len(idx), self.len(v));
                if self.len(base) != size || !(lv == 1 || lv >= n_idx) {
                    return bad(oi, o, "operand sizes do not match");
                }
                let (bm, im, vm, ym) = (self.vm(base), self.vm(idx), self.vm(v), self.vm(y));
                if self.m.ty(base).off != self.m.ty(y).off {
                    self.copy(ym, bm, size)?;
                }
                let desc = o.law & DESCENDING != 0;
                if !desc
                    && n_idx >= BULK_MIN
                    && lv >= n_idx
                    && Self::apart(ym, size, im, n_idx)
                    && Self::apart(ym, size, vm, n_idx)
                    && self.unpromoted(ym, size)
                    && self.unpromoted(im, n_idx)
                    && self.unpromoted(vm, n_idx)
                {
                    let (d, p) = (self.mem_ptr(ym), self.mem_ptr(vm));
                    self.bulk_index(fns::BULK_SCATTER_ADD, d, p, size, im, n_idx)?;
                } else {
                    self.each(n_idx, &mut |l, k| {
                        let n = if desc { l.rev(n_idx, k) } else { k };
                        let raw = l.ld(im, n);
                        let at = l.checked_index(raw, size)?;
                        let x = l.ld(vm, bix(lv, n));
                        l.acc(ym, Ix::D(at), x);
                        Ok(())
                    })?;
                }
            }
            op::BROADCAST => {
                need(1, 1)?;
                let (x, y) = (self.m.input(o, 0), self.m.output(o, 0));
                if self.len(x) < 1 {
                    return bad(oi, o, "broadcast of an empty value");
                }
                let (xm, ym) = (self.vm(x), self.vm(y));
                let v = self.ld(xm, Ix::C(0));
                let n = self.len(y);
                if n >= BULK_MIN && self.unpromoted(ym, n) {
                    self.bulk_fill(ym, n, Some(v));
                } else {
                    self.each(n, &mut |l, i| {
                        l.st(ym, i, v);
                        Ok(())
                    })?;
                }
            }
            op::RESHAPE => {
                need(1, 1)?;
                let (x, y) = (self.m.input(o, 0), self.m.output(o, 0));
                if self.len(x) != self.len(y) {
                    return bad(oi, o, "copy size mismatch");
                }
                if self.m.ty(x).off != self.m.ty(y).off {
                    let (xm, ym) = (self.vm(x), self.vm(y));
                    self.copy(ym, xm, self.len(y))?;
                }
            }
            op::CONCAT => {
                need(0, 1)?;
                let y = self.m.output(o, 0);
                let mut at = self.m.ty(y).off;
                let total: i64 = (0..o.n_in as usize)
                    .map(|k| self.len(self.m.input(o, k)))
                    .sum();
                if total > self.len(y) {
                    return bad(oi, o, "parts longer than the output");
                }
                for k in 0..o.n_in as usize {
                    let x = self.m.input(o, k);
                    let xm = self.vm(x);
                    let dm = self.vals_at(at, self.len(x));
                    self.copy(dm, xm, self.len(x))?;
                    at += self.len(x);
                }
            }
            op::CALL_KERNEL | op::RNG => {
                self.folds = self.fold_targets(o);
                let r = self.kernel(oi, o);
                self.folds.clear();
                r?
            }
            op::FOR | op::WHILE => self.lower_loop(oi, o)?,
            op::IF => self.lower_if(oi, o)?,
            op::YIELD => {}
            op::TARGET_ADD => {
                need(1, 0)?;
                // One addition per element, in order (`lp += x[k]`), as the
                // register program adds each element of `target += v`.
                let x = self.m.input(o, 0);
                let xm = self.vm(x);
                let s = self.b.declare_var(F64);
                let lp = self.b.ins().load(F64, mem(), self.frame, self.o.lp as i32);
                self.b.def_var(s, lp);
                // A kCompensated TargetAdd folds each element into
                // (lp, lp_comp) (`two_sum`).
                let folded = o.flags & K_COMPENSATED != 0;
                let e = self.b.declare_var(F64);
                if folded {
                    let ev = self
                        .b
                        .ins()
                        .load(F64, mem(), self.frame, self.o.lp_comp as i32);
                    self.b.def_var(e, ev);
                }
                self.each(self.len(x), &mut |l, i| {
                    let v = l.ld(xm, i);
                    let cur = l.b.use_var(s);
                    let next = if folded {
                        let ev = l.b.use_var(e);
                        let (next, ev) = l.two_sum(cur, v, ev);
                        l.b.def_var(e, ev);
                        next
                    } else {
                        l.b.ins().fadd(cur, v)
                    };
                    l.b.def_var(s, next);
                    Ok(())
                })?;
                let lp = self.b.use_var(s);
                self.b.ins().store(mem(), lp, self.frame, self.o.lp as i32);
                if folded {
                    let ev = self.b.use_var(e);
                    self.b
                        .ins()
                        .store(mem(), ev, self.frame, self.o.lp_comp as i32);
                }
            }
            op::REJECT | op::FATAL_ERROR => {
                let kind = if o.kind == op::REJECT { 1 } else { 2 };
                self.flush_dirty_for_fail();
                self.message_op(oi, o, kind)?;
                self.b.ins().jump(self.fail, &[]);
                // Ops after an unconditional reject are unreachable.
                let dead = self.b.create_block();
                self.b.switch_to_block(dead);
            }
            op::PRINT => {
                let st = self.message_op(oi, o, 0)?;
                self.check(st);
            }
            op::CHECK_INDEX => {
                need(1, 1)?;
                let size = o.aux as i64;
                let (x, y) = (self.m.input(o, 0), self.m.output(o, 0));
                let shadow = self.shadow(x);
                let xm = self.vm(x);
                let raw = self.ld(xm, Ix::C(0));
                // !(raw >= 1 && raw <= size), NaN included.
                let one = self.fconst(1.0);
                let hi = self.fconst(size as f64);
                let ge = self.b.ins().fcmp(FloatCC::GreaterThanOrEqual, raw, one);
                let le = self.b.ins().fcmp(FloatCC::LessThanOrEqual, raw, hi);
                let ok = self.b.ins().band(ge, le);
                let fails = self.b.ins().bxor_imm_u(ok, 1);
                let sub = o.sub as i64;
                self.cold_if(fails, true, |l| {
                    l.flush_dirty_for_fail();
                    let f = l.fn_ptr(fns::CHECK_INDEX);
                    let frame = l.frame;
                    let n = l.iconst(size);
                    let s = l.b.ins().iconst(I32, sub);
                    l.b.ins()
                        .call_indirect(l.sigs.check_index, f, &[frame, raw, n, s]);
                    l.b.ins().jump(l.fail, &[]);
                    Ok(())
                })?;
                // Aliasing makes x and y share a slot in the common case (zero
                // copy). Always propagate/tighten any exact integer shadow to
                // [1, size].
                if self.m.ty(x).off != self.m.ty(y).off {
                    let ym = self.vm(y);
                    self.st(ym, Ix::C(0), raw);
                }
                if let Some((s, r)) = shadow {
                    let lo = r.0.max(1);
                    let hi = r.1.min(size);
                    if lo <= hi {
                        self.set_shadow(y, s, (lo, hi));
                    }
                }
            }
            op::DOT_RUN => {
                // The interpreter's dot_value on the two runs, checked as
                // run Gathers check them, a's first. `plan` pins a and b.
                need(4, 1)?;
                let (a, ia, bv, ib) = (
                    self.m.input(o, 0),
                    self.m.input(o, 1),
                    self.m.input(o, 2),
                    self.m.input(o, 3),
                );
                if self.len(ia) != 1 || self.len(ib) != 1 {
                    return bad(oi, o, "a run takes one start");
                }
                let n = o.aux as i64;
                let (iam, ibm) = (self.vm(ia), self.vm(ib));
                let sa = self.run_start(iam, n, self.len(a))?;
                let sb = self.run_start(ibm, n, self.len(bv))?;
                let ap = self.run_ptr(a, sa);
                let bp = self.run_ptr(bv, sb);
                let f = self.fn_ptr(fns::DOT_VALUE);
                let nv = self.iconst(n);
                let var = self.b.ins().iconst(I32, o.sub as i64);
                let c = self
                    .b
                    .ins()
                    .call_indirect(self.sigs.dot_value, f, &[ap, bp, nv, var]);
                let r = self.b.inst_results(c)[0];
                let ym = self.vm(self.m.output(o, 0));
                self.st(ym, Ix::C(0), r);
            }
            op::TAPE_PUSH_F64 => {
                for k in 0..o.n_in as usize {
                    let x = self.m.input(o, k);
                    let xm = self.vm(x);
                    self.push_f64(xm, self.len(x))?;
                }
            }
            op::TAPE_PUSH_BIT => {
                need(1, 0)?;
                let xm = self.vm(self.m.input(o, 0));
                let v = self.ld(xm, Ix::C(0));
                let bit = self.nonzero(v);
                self.push_bit(bit)?;
            }
            op::TAPE_PUSH_TRIP => {
                need(1, 0)?;
                let xm = self.vm(self.m.input(o, 0));
                let v = self.ld(xm, Ix::C(0));
                let t = self.as_i64(v);
                self.push_trip(t)?;
            }
            op::TAPE_POP_F64 | op::TAPE_READ_F64 => {
                let pos_off = if o.kind == op::TAPE_READ_F64 {
                    self.o.tape_f64_cursor
                } else {
                    self.o.tape_f64_top
                };
                let outs = self.outs(o);
                let total: i64 = outs.iter().map(|&y| self.len(y)).sum();
                let p = self.take(pos_off, total, b"StanLIR: f64 tape underflow")?;
                let data = self.field_mut(self.o.tape_f64);
                let sh = self.b.ins().ishl_imm_s(p, 3);
                let base = self.b.ins().iadd(data, sh);
                let mut at = 0;
                for y in outs {
                    let ym = self.vm(y);
                    self.copy(ym, Mem::raw(base, at), self.len(y))?;
                    at += self.len(y);
                }
            }
            op::TAPE_POP_BIT | op::TAPE_READ_BIT => {
                need(0, 1)?;
                let pos_off = if o.kind == op::TAPE_READ_BIT {
                    self.o.tape_bit_cursor
                } else {
                    self.o.tape_bit_top
                };
                let p = self.take(pos_off, 1, b"StanLIR: bit tape underflow")?;
                let bits = self.field_mut(self.o.tape_bits);
                let word_ix = self.b.ins().ushr_imm_s(p, 6);
                let sh = self.b.ins().ishl_imm_s(word_ix, 3);
                let at = self.b.ins().iadd(bits, sh);
                let word = self.b.ins().load(I64, mem(), at, 0);
                let pos = self.b.ins().band_imm_s(p, 63);
                let w = self.b.ins().ushr(word, pos);
                let bit = self.b.ins().band_imm_s(w, 1);
                let set = self.b.ins().icmp_imm_s(IntCC::NotEqual, bit, 0);
                let r = self.bool_f64(set);
                let ym = self.vm(self.m.output(o, 0));
                self.st(ym, Ix::C(0), r);
            }
            op::TAPE_POP_TRIP | op::TAPE_READ_TRIP => {
                need(0, 1)?;
                let pos_off = if o.kind == op::TAPE_READ_TRIP {
                    self.o.tape_trip_cursor
                } else {
                    self.o.tape_trip_top
                };
                let p = self.take(pos_off, 1, b"StanLIR: trip tape underflow")?;
                let trips = self.field_mut(self.o.tape_trips);
                let sh = self.b.ins().ishl_imm_s(p, 3);
                let at = self.b.ins().iadd(trips, sh);
                let t = self.b.ins().load(I64, mem(), at, 0);
                let r = self.i_to_f(t);
                let ym = self.vm(self.m.output(o, 0));
                self.st(ym, Ix::C(0), r);
            }
            op::ADJ_ACCUM => {
                self.folds = self.fold_targets(o);
                let r = self.adj_accum(oi, o);
                self.folds.clear();
                r?
            }
            op::ADJ_ZERO => {
                if o.law & ADJ_ZERO_PREFIX != 0 {
                    let count = o.aux as i64;
                    if count > 0 {
                        self.uses_adj = true;
                        let adj_base = self.field_mut(self.o.adj);
                        let m = Mem::raw(adj_base, 0);
                        let zero = self.fconst(0.0);
                        if count >= BULK_MIN {
                            let f = self.fn_ptr(fns::BULK_ZERO);
                            let k = self.iconst(count);
                            self.b
                                .ins()
                                .call_indirect(self.sigs.bulk_zero, f, &[adj_base, k]);
                        } else if count >= 2 * COPY_CHUNK {
                            let zeros = self.b.ins().splat(F64X2, zero);
                            self.each_x2(
                                count,
                                &mut |l, i| {
                                    l.st2(m, i, zeros);
                                    Ok(())
                                },
                                &mut |l, i| {
                                    l.st(m, i, zero);
                                    Ok(())
                                },
                            )?;
                        } else {
                            self.each(count, &mut |l, i| {
                                l.st(m, i, zero);
                                Ok(())
                            })?;
                        }
                        if self.light_depth > 0 && self.deferred_adj.is_none() {
                            let zero_keys: Vec<(Sp, i64)> = self
                                .promo
                                .slots
                                .iter()
                                .copied()
                                .filter(|&(sp, off)| sp == Sp::Adj && off < count)
                                .collect();
                            for key in zero_keys {
                                let v = self.var_of(key);
                                self.b.def_var(v, zero);
                            }
                        }
                    }
                    return Ok(());
                }
                need(1, 0)?;
                let v = self.m.input(o, 0);
                let c = self.cell(oi, o, v)?;
                let lv = self.len(v);
                let zero = self.fconst(0.0);
                if o.n_in == 1 && lv >= BULK_MIN && self.unpromoted(c, lv) {
                    self.bulk_fill(c, lv, None);
                } else if o.n_in == 1 && lv >= 2 * COPY_CHUNK && self.unpromoted(c, lv) {
                    let zeros = self.b.ins().splat(F64X2, zero);
                    self.each_x2(
                        lv,
                        &mut |l, i| {
                            l.st2(c, i, zeros);
                            Ok(())
                        },
                        &mut |l, i| {
                            l.st(c, i, zero);
                            Ok(())
                        },
                    )?;
                } else if o.n_in == 1 {
                    self.each(lv, &mut |l, i| {
                        l.st(c, i, zero);
                        Ok(())
                    })?;
                } else if o.law & INSERT_RUN != 0 {
                    need(2, 0)?;
                    let idx = self.m.input(o, 1);
                    let n = o.aux as i64;
                    if self.len(idx) != 1 || n < 1 {
                        return bad(oi, o, "a run AdjZero takes one start and positive length");
                    }
                    let im = self.vm(idx);
                    let start = self.run_start_of(idx, im, n, lv)?;
                    let mut one = |l: &mut Self, k: Ix| {
                        let at = l.run_index(start, k);
                        l.st(c, Ix::D(at), zero);
                        Ok(())
                    };
                    if n >= BULK_MIN && self.unpromoted(c, lv) {
                        let dst = self.mem_ptr(c);
                        let sh = self.b.ins().ishl_imm_s(start, 3);
                        let dst = self.b.ins().iadd(dst, sh);
                        let f = self.fn_ptr(fns::BULK_ZERO);
                        let k = self.iconst(n);
                        self.b
                            .ins()
                            .call_indirect(self.sigs.bulk_zero, f, &[dst, k]);
                    } else if n >= 2 * COPY_CHUNK && self.unpromoted(c, lv) {
                        let zeros = self.b.ins().splat(F64X2, zero);
                        self.each_x2(
                            n,
                            &mut |l, k| {
                                let at = Ix::D(l.run_index(start, k));
                                l.st2(c, at, zeros);
                                Ok(())
                            },
                            &mut one,
                        )?;
                    } else {
                        self.each(n, &mut one)?;
                    }
                } else if o.n_in == 2 && self.m.ty(self.m.input(o, 1)).rank >= 1 {
                    let idx = self.m.input(o, 1);
                    let im = self.vm(idx);
                    self.each(self.len(idx), &mut |l, k| {
                        let raw = l.ld(im, k);
                        let at = l.checked_index(raw, lv)?;
                        l.st(c, Ix::D(at), zero);
                        Ok(())
                    })?;
                } else {
                    let at = self.flat_index(oi, o, 1, o.n_in as usize - 1, v)?;
                    self.st(c, at, zero);
                }
            }
            op::ADJ_READ => {
                need(1, 1)?;
                let (v, y) = (self.m.input(o, 0), self.m.output(o, 0));
                let c = self.cell(oi, o, v)?;
                let ym = self.vm(y);
                if o.n_in == 1 {
                    if self.len(y) > self.len(v) {
                        return bad(oi, o, "output longer than the cell");
                    }
                    self.copy(ym, c, self.len(y))?;
                } else {
                    let at = self.flat_index(oi, o, 1, o.n_in as usize - 1, v)?;
                    let x = self.ld(c, at);
                    self.st(ym, Ix::C(0), x);
                }
            }
            k => return bad(oi, o, format!("unknown op kind {k}")),
        }
        Ok(())
    }

    /// Each value must be a scalar or at least `n` long.
    fn bcast(&self, oi: u32, o: &Op, vs: &[u32], n: i64) -> Result<(), Fail> {
        for &v in vs {
            let l = self.len(v);
            if l != 1 && l < n {
                return bad(
                    oi,
                    o,
                    format!("value {v} of {l} elements in an op over {n}"),
                );
            }
        }
        Ok(())
    }

    /// Calls FN_MESSAGE_SPEC for Reject, FatalError or Print (`kind` 1, 2
    /// or 0) with pointers to the operands and their lengths. A scalar
    /// operand is copied to the stack, so that its slot may stay promoted
    /// (`passes_pointers`); a longer one is passed in place. Returns the
    /// callout's status.
    fn message_op(&mut self, oi: u32, o: &Op, kind: i64) -> Result<Value, Fail> {
        if o.aux as usize >= self.m.messages.len() {
            return bad(oi, o, format!("message {} does not exist", o.aux));
        }
        let n = o.n_in as i64;
        let (values, lens) = if n > 0 {
            let bytes = (24 * n) as u32;
            let slot = self.b.create_sized_stack_slot(StackSlotData::new(
                StackSlotKind::ExplicitSlot,
                bytes,
                3,
            ));
            for k in 0..n as usize {
                let v = self.m.input(o, k);
                let len = self.len(v);
                let p = if len == 1 {
                    let at = (8 * (2 * n as usize + k)) as i32;
                    let m = self.vm(v);
                    let x = self.ld(m, Ix::C(0));
                    self.b.ins().stack_store(PTR, x, slot, at);
                    self.b.ins().stack_addr(PTR, slot, at)
                } else {
                    self.vptr(v)
                };
                self.b.ins().stack_store(PTR, p, slot, (8 * k) as i32);
                let lenv = self.iconst(len);
                self.b
                    .ins()
                    .stack_store(PTR, lenv, slot, (8 * (n as usize + k)) as i32);
            }
            let vp = self.b.ins().stack_addr(PTR, slot, 0);
            let lp = self.b.ins().stack_addr(PTR, slot, (8 * n) as i32);
            (vp, lp)
        } else {
            let z = self.iconst(0);
            (z, z)
        };
        let f = self.fn_ptr(fns::MESSAGE_SPEC);
        let frame = self.frame;
        let k = self.b.ins().iconst(I32, kind);
        let msg = self.b.ins().iconst(I32, o.aux as i64);
        let nv = self.b.ins().iconst(I32, n);
        let c =
            self.b
                .ins()
                .call_indirect(self.sigs.message, f, &[frame, k, msg, nv, values, lens]);
        Ok(self.b.inst_results(c)[0])
    }

    /// A value callout `(frame, code, args.., double* y) -> status`
    /// (FN_UNARY_VALUE, FN_BINARY_VALUE, FN_SPECIAL_VALUE): returns y,
    /// after branching to the failure exit when the callout threw.
    fn call_value(&mut self, id: u32, code: i64, args: &[Value]) -> Value {
        let slot = self.tmp_slot();
        let y = self.b.ins().stack_addr(PTR, slot, 0);
        let f = self.fn_ptr(id);
        let frame = self.frame;
        let k = self.b.ins().iconst(I32, code);
        let mut call_args = vec![frame, k];
        call_args.extend_from_slice(args);
        call_args.push(y);
        let sig = match args.len() {
            1 => self.sigs.value1,
            2 => self.sigs.value2,
            _ => self.sigs.value3,
        };
        let c = self.b.ins().call_indirect(sig, f, &call_args);
        let st = self.b.inst_results(c)[0];
        self.check(st);
        self.b.ins().stack_load(PTR, F64, slot, 0)
    }

    /// A 32-byte stack slot for callout results, shared by the function.
    fn tmp_slot(&mut self) -> cranelift_codegen::ir::StackSlot {
        if let Some(s) = self.tmp {
            return s;
        }
        let s =
            self.b
                .create_sized_stack_slot(StackSlotData::new(StackSlotKind::ExplicitSlot, 32, 3));
        self.tmp = Some(s);
        s
    }

    fn round(&mut self, id: u32, x: Value) -> Value {
        if self.native_round {
            match id {
                fns::FLOOR => return self.b.ins().floor(x),
                fns::CEIL => return self.b.ins().ceil(x),
                fns::TRUNC => return self.b.ins().trunc(x),
                _ => {}
            }
        }
        // std::round rounds ties away from zero; Cranelift's nearest rounds
        // them to even, so ROUND is always the callout.
        self.call_un(id, x)
    }

    fn unary(&mut self, oi: u32, o: &Op) -> Result<(), Fail> {
        if o.n_in < 1 || o.n_out < 1 {
            return bad(oi, o, "needs 1 input and 1 output");
        }
        let (x, y) = (self.m.input(o, 0), self.m.output(o, 0));
        let n = self.len(y);
        if self.len(x) < n {
            return bad(oi, o, "input shorter than output");
        }
        let sub = o.sub;
        let callout = match sub {
            un::EXP => Some(fns::EXP),
            un::LOG => Some(fns::LOG),
            un::LOG1P => Some(fns::LOG1P),
            un::EXPM1 => Some(fns::EXPM1),
            un::SIN => Some(fns::SIN),
            un::COS => Some(fns::COS),
            un::TAN => Some(fns::TAN),
            un::TANH => Some(fns::TANH),
            un::SINH => Some(fns::SINH),
            un::COSH => Some(fns::COSH),
            un::ATAN => Some(fns::ATAN),
            un::ASIN => Some(fns::ASIN),
            un::ACOS => Some(fns::ACOS),
            un::LGAMMA => Some(fns::LGAMMA),
            un::ERF => Some(fns::ERF),
            un::ERFC => Some(fns::ERFC),
            _ => None,
        };
        match sub {
            s if s >= un::COUNT => return bad(oi, o, format!("unknown unary op {s}")),
            un::TABLE if o.aux > 0xFFFF => return bad(oi, o, "table opcode out of range"),
            _ => {}
        }
        // The interpreter's unary_value: Stan Math functions and table rows.
        let via_runtime = matches!(
            sub,
            un::INV_LOGIT
                | un::LOGIT
                | un::LOG1M
                | un::IABS
                | un::TABLE
                | un::DIGAMMA
                | un::LOG1P_EXP
        );
        let code = sub as i64 | ((o.aux as i64 & 0xFFFF) << 16);
        // Stan Math's log1p (aux kLog1pChecked) throws for x < -1: that case
        // calls the runtime for its message, and every other x (NaN
        // included) is std::log1p.
        let checked_log1p = sub == un::LOG1P && o.aux == LOG1P_CHECKED;
        let (xm, ym) = (self.vm(x), self.vm(y));
        // Vectorized block callout for non-throwing runtime/special unary ops
        // (`n >= 4`). Each of these five `BLOCK_*` entry points runs the exact
        // same scalar function per element as the interpreter, so this is
        // bit-exact while eliminating `n` indirect cross-language calls.
        let block_fid = match sub {
            un::LOG1P_EXP => Some(fns::BLOCK_LOG1P_EXP),
            un::INV_LOGIT => Some(fns::BLOCK_INV_LOGIT),
            un::LGAMMA => Some(fns::BLOCK_LGAMMA),
            un::DIGAMMA => Some(fns::BLOCK_DIGAMMA),
            un::ERFC => Some(fns::BLOCK_ERFC),
            _ => None,
        };
        let forward_overlap = xm.sp == ym.sp && ym.off > xm.off && ym.off < xm.off + n;
        if n >= 4
            && n <= i32::MAX as i64
            && (o.flags & OP_FLAG_MAY_THROW) == 0
            && !self.mem_has_promoted(xm, n)
            && !self.mem_has_promoted(ym, n)
            && !forward_overlap
        {
            if let Some(fid) = block_fid {
                let (xp, xd) = self.addr(xm, Ix::C(0));
                let src_ptr = if xd == 0 {
                    xp
                } else {
                    self.b.ins().iadd_imm_s(xp, xd as i64)
                };
                let (yp, yd) = self.addr(ym, Ix::C(0));
                let dst_ptr = if yd == 0 {
                    yp
                } else {
                    self.b.ins().iadd_imm_s(yp, yd as i64)
                };
                let f = self.fn_ptr(fid);
                let nb = self.b.ins().iconst(I32, n);
                self.b
                    .ins()
                    .call_indirect(self.sigs.block_un, f, &[src_ptr, dst_ptr, nb]);
                return Ok(());
            }
        }
        self.each(n, &mut |l, i| {
            let v = l.ld(xm, i);
            if checked_log1p {
                let lo = l.fconst(-1.0);
                let below = l.b.ins().fcmp(FloatCC::LessThan, v, lo);
                l.cold_if(below, false, |l| {
                    l.call_value(fns::UNARY_VALUE, code, &[v]);
                    Ok(())
                })?;
            }
            let r = if via_runtime {
                l.call_value(fns::UNARY_VALUE, code, &[v])
            } else if let Some(id) = callout {
                l.call_un(id, v)
            } else {
                match sub {
                    un::NEG => l.b.ins().fneg(v),
                    un::SQRT => l.b.ins().sqrt(v),
                    un::SQUARE => l.b.ins().fmul(v, v),
                    un::FABS => l.b.ins().fabs(v),
                    un::FLOOR => l.round(fns::FLOOR, v),
                    un::CEIL => l.round(fns::CEIL, v),
                    un::TRUNC => l.round(fns::TRUNC, v),
                    un::ROUND => l.round(fns::ROUND, v),
                    un::INV => {
                        let one = l.fconst(1.0);
                        l.b.ins().fdiv(one, v)
                    }
                    un::INEG => {
                        let a = l.b.ins().fcvt_to_sint_sat(I32, v);
                        let r = l.b.ins().ineg(a);
                        l.b.ins().fcvt_from_sint(F64, r)
                    }
                    _ => {
                        // Not
                        let z = l.fconst(0.0);
                        let c = l.b.ins().fcmp(FloatCC::Equal, v, z);
                        l.bool_f64(c)
                    }
                }
            };
            l.st(ym, i, r);
            Ok(())
        })
    }

    fn binary(&mut self, oi: u32, o: &Op) -> Result<(), Fail> {
        if o.n_in < 2 || o.n_out < 1 {
            return bad(oi, o, "needs 2 inputs and 1 output");
        }
        let (a, b, y) = (self.m.input(o, 0), self.m.input(o, 1), self.m.output(o, 0));
        let n = self.len(y);
        self.bcast(oi, o, &[a, b], n)?;
        let sub = o.sub;
        if sub >= bin::COUNT {
            return bad(oi, o, format!("unknown binary op {sub}"));
        }
        // The interpreter's binary_value: std::fmax/fmin (libms differ on
        // signed zeros), atan2, hypot and the Stan Math functions.
        let via_runtime = matches!(
            sub,
            bin::FMAX
                | bin::FMIN
                | bin::ATAN2
                | bin::HYPOT
                | bin::LOG_SUM_EXP
                | bin::LOG_DIFF_EXP
                | bin::MULTIPLY_LOG
                | bin::LBETA
        );
        if n == 1
            && (bin::IADD..=bin::TRIP_COUNT).contains(&sub)
            && sub != bin::AND
            && sub != bin::OR
        {
            return self.int_binary(sub, a, b, y);
        }
        let (la, lb) = (self.len(a), self.len(b));
        let (am, bm, ym) = (self.vm(a), self.vm(b), self.vm(y));
        self.each(n, &mut |l, i| {
            let x = l.ld(am, bix(la, i));
            let z = l.ld(bm, bix(lb, i));
            if via_runtime {
                let r = l.call_value(fns::BINARY_VALUE, sub as i64, &[x, z]);
                l.st(ym, i, r);
                return Ok(());
            }
            let r = match sub {
                bin::ADD => l.b.ins().fadd(x, z),
                bin::SUB => l.b.ins().fsub(x, z),
                bin::MUL => l.b.ins().fmul(x, z),
                bin::DIV => l.b.ins().fdiv(x, z),
                bin::POW => l.call_bin(fns::POW, x, z),
                bin::IADD | bin::ISUB | bin::IMUL => {
                    let p = l.b.ins().fcvt_to_sint_sat(I32, x);
                    let q = l.b.ins().fcvt_to_sint_sat(I32, z);
                    let r = match sub {
                        bin::IADD => l.b.ins().iadd(p, q),
                        bin::ISUB => l.b.ins().isub(p, q),
                        _ => l.b.ins().imul(p, q),
                    };
                    l.b.ins().fcvt_from_sint(F64, r)
                }
                bin::IDIV | bin::IMOD => {
                    let p = l.b.ins().fcvt_to_sint_sat(I32, x);
                    let q = l.b.ins().fcvt_to_sint_sat(I32, z);
                    let r = l.int_div(sub == bin::IMOD, p, q);
                    l.b.ins().fcvt_from_sint(F64, r)
                }
                bin::AND | bin::OR => {
                    let p = l.nonzero(x);
                    let q = l.nonzero(z);
                    let c = if sub == bin::AND {
                        l.b.ins().band(p, q)
                    } else {
                        l.b.ins().bor(p, q)
                    };
                    l.bool_f64(c)
                }
                _ => {
                    // TripCount: max(0, (int64)b - (int64)a + 1).
                    let p = l.as_i64(x);
                    let q = l.as_i64(z);
                    let d = l.b.ins().isub(q, p);
                    let t = l.b.ins().iadd_imm_s(d, 1);
                    let zero = l.iconst(0);
                    let pos = l.b.ins().icmp(IntCC::SignedGreaterThan, t, zero);
                    let t = l.b.ins().select(pos, t, zero);
                    l.i_to_f(t)
                }
            };
            l.st(ym, i, r);
            Ok(())
        })
    }

    /// A scalar integer op (IAdd to TripCount) on native integers: the
    /// operands' shadows where they are exact, and a shadow for the result.
    fn int_binary(&mut self, sub: u16, a: u32, b: u32, y: u32) -> Result<(), Fail> {
        if sub == bin::IADD || sub == bin::ISUB || sub == bin::IMUL {
            let (p, pr) = self.int32_of(a);
            let (q, qr) = self.int32_of(b);
            let (r, ends) = match sub {
                bin::IADD => (
                    self.b.ins().iadd(p, q),
                    [pr.0 + qr.0, pr.1 + qr.1, pr.0 + qr.0, pr.1 + qr.1],
                ),
                bin::ISUB => (
                    self.b.ins().isub(p, q),
                    [pr.0 - qr.1, pr.1 - qr.0, pr.0 - qr.1, pr.1 - qr.0],
                ),
                _ => (
                    self.b.ins().imul(p, q),
                    [pr.0 * qr.0, pr.0 * qr.1, pr.1 * qr.0, pr.1 * qr.1],
                ),
            };
            // Operand ranges lie in i32, so these i64 bounds are exact; the
            // op wraps in i32 unless they fit.
            let lo = *ends.iter().min().unwrap();
            let hi = *ends.iter().max().unwrap();
            let range = if lo >= i32::MIN as i64 && hi <= i32::MAX as i64 {
                (lo, hi)
            } else {
                FULL_I32
            };
            let s = self.b.ins().sextend(I64, r);
            let f = self.b.ins().fcvt_from_sint(F64, r);
            self.st_int(y, s, f, range);
        } else if sub == bin::IDIV || sub == bin::IMOD {
            let (p, _) = self.int32_of(a);
            let (q, _) = self.int32_of(b);
            let r = self.int_div(sub == bin::IMOD, p, q);
            let s = self.b.ins().sextend(I64, r);
            let f = self.b.ins().fcvt_from_sint(F64, r);
            self.st_int(y, s, f, FULL_I32);
        } else {
            // TripCount: max(0, (int64)b - (int64)a + 1).
            let (p, pr) = self.int64_of(a);
            let (q, qr) = self.int64_of(b);
            let d = self.b.ins().isub(q, p);
            let t = self.b.ins().iadd_imm_s(d, 1);
            let zero = self.iconst(0);
            let pos = self.b.ins().icmp(IntCC::SignedGreaterThan, t, zero);
            let t = self.b.ins().select(pos, t, zero);
            let lo = (qr.0 as i128 - pr.1 as i128 + 1).max(0);
            let hi = (qr.1 as i128 - pr.0 as i128 + 1).max(0);
            let range = if pr != FULL_I64 && qr != FULL_I64 && hi <= i64::MAX as i128 {
                (lo as i64, hi as i64)
            } else {
                (0, i64::MAX)
            };
            let f = self.i_to_f(t);
            self.st_int(y, t, f, range);
        }
        Ok(())
    }

    /// int_arith Div/Mod of i32 values: -1 wraps (0 - a, remainder 0), 0
    /// raises stan::math::divide's error through FN_DIV_ZERO. Returns i32.
    fn int_div(&mut self, modulo: bool, p: Value, q: Value) -> Value {
        let merge = self.b.create_block();
        let r = self.b.append_block_param(merge, I32);
        let minus1 = self.b.create_block();
        let not_m1 = self.b.create_block();
        let zero_b = self.b.create_block();
        let divide = self.b.create_block();
        self.b.set_cold_block(zero_b);
        let is_m1 = self.b.ins().icmp_imm_s(IntCC::Equal, q, -1);
        self.b.ins().brif(is_m1, minus1, &[], not_m1, &[]);
        self.b.switch_to_block(minus1);
        let v = if modulo {
            self.b.ins().iconst(I32, 0)
        } else {
            self.b.ins().ineg(p)
        };
        self.b.ins().jump(merge, &[v.into()]);
        self.b.switch_to_block(not_m1);
        self.b.ins().brif(q, divide, &[], zero_b, &[]);
        self.b.switch_to_block(zero_b);
        self.flush_dirty_for_fail();
        if modulo {
            // The interpreter's binary_value throws Stan's modulus error,
            // which differs from the division one.
            let pf = self.b.ins().fcvt_from_sint(F64, p);
            let qf = self.b.ins().fcvt_from_sint(F64, q);
            let _ = self.call_value(fns::BINARY_VALUE, bin::IMOD as i64, &[pf, qf]);
        } else {
            let f = self.fn_ptr(fns::DIV_ZERO);
            let frame = self.frame;
            self.b.ins().call_indirect(self.sigs.div0, f, &[frame]);
        }
        self.b.ins().jump(self.fail, &[]);
        self.b.switch_to_block(divide);
        let v = if modulo {
            self.b.ins().srem(p, q)
        } else {
            self.b.ins().sdiv(p, q)
        };
        self.b.ins().jump(merge, &[v.into()]);
        self.b.switch_to_block(merge);
        r
    }

    fn insert(&mut self, oi: u32, o: &Op) -> Result<(), Fail> {
        if o.n_in < 2 || o.n_out < 1 {
            return bad(oi, o, "needs a container, indices and a value");
        }
        let (x, v, y) = (
            self.m.input(o, 0),
            self.m.input(o, o.n_in as usize - 1),
            self.m.output(o, 0),
        );
        let n_idx = o.n_in as usize - 2;
        let (size, lv) = (self.len(x), self.len(v));
        if self.len(y) != size {
            return bad(oi, o, "output and container differ in size");
        }
        let save = o.law & INSERT_SAVE_OLD != 0;
        let same = self.m.ty(x).off == self.m.ty(y).off;
        let (xm, vm, ym) = (self.vm(x), self.vm(v), self.vm(y));
        let multi = n_idx == 1 && self.m.ty(self.m.input(o, 1)).rank >= 1;
        if o.law & INSERT_RUN != 0 {
            if n_idx != 1 || self.len(self.m.input(o, 1)) != 1 || lv < 1 {
                return bad(oi, o, "a run insert takes one start and non-empty value");
            }
            let idx = self.m.input(o, 1);
            let im = self.vm(idx);
            let start = self.run_start_of(idx, im, lv, size)?;
            if save {
                if self.unpromoted(xm, size) {
                    let p = self.run_ptr(x, start);
                    self.push_f64(Mem::raw(p, 0), lv)?;
                } else {
                    let top = self.load_i64(self.o.tape_f64_top);
                    let need = self.b.ins().iadd_imm_s(top, lv);
                    self.reserve(0, need)?;
                    let data = self.field_mut(self.o.tape_f64);
                    let sh = self.b.ins().ishl_imm_s(top, 3);
                    let base = self.b.ins().iadd(data, sh);
                    let tm = Mem::raw(base, 0);
                    self.each(lv, &mut |l, k| {
                        let at = l.run_index(start, k);
                        let old = l.ld(xm, Ix::D(at));
                        l.st(tm, k, old);
                        Ok(())
                    })?;
                    self.store_i64(need, self.o.tape_f64_top);
                }
            }
            if !same {
                self.copy(ym, xm, size)?;
            }
            let disjoint = Self::apart(ym, size, vm, lv);
            let mut one = |l: &mut Self, k: Ix| {
                let at = l.run_index(start, k);
                let val = l.ld(vm, k);
                l.st(ym, Ix::D(at), val);
                Ok(())
            };
            if lv >= BULK_MIN && disjoint && self.unpromoted(ym, size) && self.unpromoted(vm, lv) {
                let dst = self.run_ptr(y, start);
                let src = self.mem_ptr(vm);
                let k = self.iconst(lv);
                self.bulk2(fns::BULK_COPY, dst, src, k);
            } else if lv >= 2 * COPY_CHUNK
                && disjoint
                && self.unpromoted(ym, size)
                && self.unpromoted(vm, lv)
            {
                self.each_x2(
                    lv,
                    &mut |l, k| {
                        let at = Ix::D(l.run_index(start, k));
                        let val = l.ld2(vm, k);
                        l.st2(ym, at, val);
                        Ok(())
                    },
                    &mut one,
                )?;
            } else {
                self.each(lv, &mut one)?;
            }
            return Ok(());
        }
        if multi {
            let idx = self.m.input(o, 1);
            let n = self.len(idx);
            if lv != n && lv != 1 {
                return bad(oi, o, "assignment size mismatch");
            }
            // The interpreter computes every index before it writes; this
            // recomputes them, which reads the same slots only when the
            // writes cannot reach the indices.
            let (io, yo) = (self.m.ty(idx).off, self.m.ty(y).off);
            if io < yo + size && yo < io + n {
                return unsupported(oi, o, "indices share storage with the result");
            }
            let im = self.vm(idx);
            self.each(n, &mut |l, k| {
                let raw = l.ld(im, k);
                l.checked_index(raw, size)?;
                Ok(())
            })?;
            if save {
                let top = self.load_i64(self.o.tape_f64_top);
                let need = self.b.ins().iadd_imm_s(top, n);
                self.reserve(0, need)?;
                let data = self.field_mut(self.o.tape_f64);
                let sh = self.b.ins().ishl_imm_s(top, 3);
                let base = self.b.ins().iadd(data, sh);
                let tm = Mem::raw(base, 0);
                self.each(n, &mut |l, k| {
                    let raw = l.ld(im, k);
                    let at = l.as_i64(raw);
                    let old = l.ld(xm, Ix::D(at));
                    l.st(tm, k, old);
                    Ok(())
                })?;
                self.store_i64(need, self.o.tape_f64_top);
            }
            if !same {
                self.copy(ym, xm, size)?;
            }
            self.each(n, &mut |l, k| {
                let raw = l.ld(im, k);
                let at = l.as_i64(raw);
                let val = l.ld(vm, bix(lv, k));
                l.st(ym, Ix::D(at), val);
                Ok(())
            })?;
        } else {
            if lv < 1 {
                return bad(oi, o, "an empty value");
            }
            let at = self.flat_index(oi, o, 1, n_idx, x)?;
            if save {
                // The old element, through `ld` so that a promoted slot
                // reads its variable.
                let old = match at {
                    Ix::C(c) => xm.shift(c),
                    Ix::D(_) if xm.len == 1 => xm,
                    Ix::D(_) => {
                        let (p, k) = self.addr(xm, at);
                        let base = self.b.ins().iadd_imm_s(p, k as i64);
                        Mem::raw(base, 0)
                    }
                };
                self.push_f64(old, 1)?;
            }
            if !same {
                self.copy(ym, xm, size)?;
            }
            let val = self.ld(vm, Ix::C(0));
            self.st(ym, at, val);
        }
        Ok(())
    }

    // ---- kernels ----

    fn desc(&mut self, ctx: Value, at: u32, data: Value, len: i64) {
        self.b.ins().store(mem(), data, ctx, at as i32);
        let n = self.iconst(len);
        self.b.ins().store(mem(), n, ctx, at as i32 + 8);
    }

    /// A CallKernel. The reserved builtin sites compute their result
    /// inline when its checks pass, and call the kernel otherwise, which
    /// fails as the interpreter does.
    fn kernel(&mut self, oi: u32, o: &Op) -> Result<(), Fail> {
        if density_pullback(o) {
            return self.density_backward(oi, o);
        }
        if !self.calls_kernel(o) {
            return if o.n_in == 1 {
                self.table_read(oi, o)
            } else {
                self.loop_bounds(oi, o)
            };
        }
        self.kernel_call(oi, o)
    }

    /// The table read of the loop lowering: out = data[at, at + len) of the
    /// site's `{const double* data; int64_t size}` (KernelCtx::udata), where
    /// `at` is the cursor input, read when `cursor >= 0` and
    /// `(int64_t)cursor <= size - len`.
    fn table_read(&mut self, oi: u32, o: &Op) -> Result<(), Fail> {
        let (x, y) = (self.m.input(o, 0), self.m.output(o, 0));
        let n = self.len(y);
        let ctxs = self.field(self.o.ctxs);
        let ctx = self
            .b
            .ins()
            .iadd_imm_s(ctxs, o.aux as i64 * self.o.ctx_size as i64);
        let table = self.b.ins().load(PTR, mem(), ctx, self.o.ctx_udata as i32);
        let check = self.b.create_block();
        let fast = self.b.create_block();
        let slow = self.b.create_block();
        let done = self.b.create_block();
        self.b.set_cold_block(slow);
        self.b.ins().brif(table, check, &[], slow, &[]);

        self.b.switch_to_block(check);
        let xm = self.vm(x);
        let raw = self.ld(xm, Ix::C(0));
        let zero = self.fconst(0.0);
        let nonneg = self.b.ins().fcmp(FloatCC::GreaterThanOrEqual, raw, zero);
        let at = self.b.ins().fcvt_to_sint_sat(I64, raw);
        let size = self.b.ins().load(I64, mem(), table, 8);
        let last = self.b.ins().iadd_imm_s(size, -n);
        let fits = self.b.ins().icmp(IntCC::SignedLessThanOrEqual, at, last);
        let ok = self.b.ins().band(nonneg, fits);
        self.b.ins().brif(ok, fast, &[], slow, &[]);

        self.b.switch_to_block(fast);
        let data = self.b.ins().load(PTR, mem(), table, 0);
        let sh = self.b.ins().ishl_imm_s(at, 3);
        let src = self.b.ins().iadd(data, sh);
        let ym = self.vm(y);
        self.copy(ym, Mem::raw(src, 0), n)?;
        self.b.ins().jump(done, &[]);

        self.b.switch_to_block(slow);
        self.kernel_call(oi, o)?;
        self.b.ins().jump(done, &[]);
        self.b.switch_to_block(done);
        Ok(())
    }

    /// The loop lowering's checked For bounds: each output is its input
    /// when that is an integer in int's range, which also gives it a shadow.
    fn loop_bounds(&mut self, oi: u32, o: &Op) -> Result<(), Fail> {
        let fast = self.b.create_block();
        let slow = self.b.create_block();
        let done = self.b.create_block();
        self.b.set_cold_block(slow);
        let mut ok: Option<Value> = None;
        let mut ints = Vec::new();
        for k in 0..2 {
            let vm = self.vm(self.m.input(o, k));
            let x = self.ld(vm, Ix::C(0));
            let lo = self.fconst(i32::MIN as f64);
            let hi = self.fconst(i32::MAX as f64);
            let ge = self.b.ins().fcmp(FloatCC::GreaterThanOrEqual, x, lo);
            let le = self.b.ins().fcmp(FloatCC::LessThanOrEqual, x, hi);
            let c = self.b.ins().fcvt_to_sint_sat(I64, x);
            let back = self.b.ins().fcvt_from_sint(F64, c);
            let whole = self.b.ins().fcmp(FloatCC::Equal, back, x);
            let a = self.b.ins().band(ge, le);
            let a = self.b.ins().band(a, whole);
            ok = Some(match ok {
                None => a,
                Some(p) => self.b.ins().band(p, a),
            });
            ints.push((x, c));
        }
        self.b.ins().brif(ok.unwrap(), fast, &[], slow, &[]);
        let range = (i32::MIN as i64, i32::MAX as i64);

        self.b.switch_to_block(fast);
        for (k, &(x, c)) in ints.iter().enumerate() {
            self.st_int(self.m.output(o, k), c, x, range);
        }
        self.b.ins().jump(done, &[]);

        // The kernel throws here; if it returned, its outputs are integers
        // in range.
        self.b.switch_to_block(slow);
        self.kernel_call(oi, o)?;
        for k in 0..2 {
            let y = self.m.output(o, k);
            let vm = self.vm(y);
            let x = self.ld(vm, Ix::C(0));
            let c = self.b.ins().fcvt_to_sint_sat(I64, x);
            self.st_int(y, c, x, range);
        }
        self.b.ins().jump(done, &[]);
        self.b.switch_to_block(done);
        Ok(())
    }

    /// The scratch block of `len` doubles that a forward left on the f64
    /// tape (`[pad][scratch][pad as a double]`), for a backward call:
    /// popped, or (`read`) read at the cursor, as the interpreter does.
    /// Returns its address.
    fn scratch_back(&mut self, read: bool, len: i64) -> Result<Value, Fail> {
        let o_ = self.o;
        let pos_off = if read {
            o_.tape_f64_cursor
        } else {
            o_.tape_f64_top
        };
        let pos = self.load_i64(pos_off);
        let short = self.b.ins().icmp_imm_s(IntCC::SignedLessThan, pos, len + 1);
        self.raise_if(short, b"StanLIR: scratch underflow")?;
        let data = self.field_mut(o_.tape_f64);
        let sh = self.b.ins().ishl_imm_s(pos, 3);
        let end = self.b.ins().iadd(data, sh);
        let padf = self.b.ins().load(F64, mem(), end, -8);
        let pad = self.as_i64(padf);
        let scratch = self.b.ins().iadd_imm_s(end, -8 * (len + 1));
        let p = self.b.ins().iadd_imm_s(pos, -(len + 1));
        let p = self.b.ins().isub(p, pad);
        self.store_i64(p, pos_off);
        Ok(scratch)
    }

    /// A density's summed pullback (KernelCall::DensityBackwardPop and
    /// DensityBackwardRead), as the interpreter's `exec_density_backward`
    /// computes it: the scratch holds the partials of the inputs in order
    /// and then a flag. Unless the flag is 0, every input that is active in
    /// the site's variant and adjoint mask, and has a cell, gets
    /// `cell[i] += seed * partial[i]`, with seed the output's adjoint (0
    /// without a cell). The inputs go in order and each update reloads its
    /// cell, so a cell that two inputs share gets both updates in the
    /// kernel's order.
    fn density_backward(&mut self, oi: u32, o: &Op) -> Result<(), Fail> {
        let Some(site) = self.m.sites.get(o.aux as usize) else {
            return bad(oi, o, format!("kernel site {} does not exist", o.aux));
        };
        let (variant, mask, len) = (site.variant, site.adjoint_mask, site.scratch_len);
        let n = o.law as usize;
        if n == 0 || n > 6 || o.n_in as usize != 2 * n + 2 || o.n_out != 0 {
            return bad(oi, o, "a density pullback takes 2n + 2 operands");
        }
        let lens: Vec<i64> = (0..n).map(|k| self.len(self.m.input(o, n + k))).collect();
        if lens.iter().sum::<i64>() + 1 != len {
            return bad(oi, o, "a density pullback's scratch holds its partials");
        }
        // kCompensated: the inputs whose cell has a compensation add into a
        // buffer of -0.0 (one per cell), folded in after the pullback. The
        // buffer lies above the top before the pop, clear of the scratch.
        let mut bufs: Vec<(Mem, i64, Value)> = Vec::new();
        if !self.folds.is_empty() {
            let mut wants: Vec<(Mem, i64)> = Vec::new();
            for (k, &lk) in lens.iter().enumerate() {
                let orig = self.m.input(o, k);
                if (variant >> k) & 1 != 0 && (mask >> k) & 1 != 0 && self.has_cell(orig) {
                    let c = self.cell(oi, o, orig)?;
                    if self.fold_comp(c).is_some() && !wants.iter().any(|w| w.0.off == c.off) {
                        wants.push((c, lk));
                    }
                }
            }
            let total: i64 = wants.iter().map(|w| w.1).sum();
            if total > 0 {
                let base = self.fold_buffer(total)?;
                let mut at = 0;
                for (c, lk) in wants {
                    let p = self.b.ins().iadd_imm_s(base, at * 8);
                    bufs.push((c, lk, p));
                    at += lk;
                }
            }
        }
        let ow = (o.flags & OP_FLAG_ADJ_OVERWRITE) != 0;
        let scratch = self.scratch_back(o.sub == CALL_DENSITY_BACKWARD_READ, len)?;
        let s = Mem::raw(scratch, 0);
        let flag = self.ld(s, Ix::C(len - 1));
        let zero = self.fconst(0.0);
        let skip = self.b.ins().fcmp(FloatCC::Equal, flag, zero);
        let body = self.b.create_block();
        let done = self.b.create_block();
        if ow {
            let zero_b = self.b.create_block();
            self.b.set_cold_block(zero_b);
            self.b.ins().brif(skip, zero_b, &[], body, &[]);
            self.b.switch_to_block(zero_b);
            self.push_scope(false, false);
            for (k, &lk) in lens.iter().enumerate() {
                let orig = self.m.input(o, k);
                if (variant >> k) & 1 != 0 && (mask >> k) & 1 != 0 && self.has_cell(orig) {
                    let c = self.cell(oi, o, orig)?;
                    if lk >= BULK_MIN && self.unpromoted(c, lk) {
                        self.bulk_fill(c, lk, None);
                    } else {
                        self.each(lk, &mut |l, i| {
                            l.st(c, i, zero);
                            Ok(())
                        })?;
                    }
                }
            }
            self.pop_scope();
            self.b.ins().jump(done, &[]);
        } else {
            self.b.ins().brif(skip, done, &[], body, &[]);
        }
        self.b.switch_to_block(body);
        self.push_scope(false, false);
        let out0 = self.m.input(o, 2 * n);
        let seed = if self.has_cell(out0) && self.len(out0) > 0 {
            let c = self.cell(oi, o, out0)?;
            self.ld(c, Ix::C(0))
        } else {
            zero
        };
        let mut off = 0;
        for (k, &lk) in lens.iter().enumerate() {
            let orig = self.m.input(o, k);
            if (variant >> k) & 1 != 0 && (mask >> k) & 1 != 0 && self.has_cell(orig) {
                let mut c = self.cell(oi, o, orig)?;
                if let Some(b) = bufs.iter().find(|b| b.0.off == c.off) {
                    c = Mem::raw(b.2, 0);
                }
                let p = s.shift(off);
                let mut one = |l: &mut Self, i: Ix| {
                    let x = l.ld(p, i);
                    let y = l.b.ins().fmul(seed, x);
                    if ow {
                        l.st(c, i, y);
                    } else {
                        l.acc(c, i, y);
                    }
                    Ok(())
                };
                // The scratch lives on the tape and the cell in the
                // adjoints, so two lanes at a time add the same products to
                // the same elements: each lane rounds its product and then
                // its sum, as `one` does.
                if lk >= 2 * COPY_CHUNK && self.unpromoted(c, lk) {
                    let seeds = self.b.ins().splat(F64X2, seed);
                    self.each_x2(
                        lk,
                        &mut |l, i| {
                            let x = l.ld2(p, i);
                            let y = l.b.ins().fmul(seeds, x);
                            if ow {
                                l.st2(c, i, y);
                            } else {
                                let a = l.ld2(c, i);
                                let t = l.b.ins().fadd(a, y);
                                l.st2(c, i, t);
                            }
                            Ok(())
                        },
                        &mut one,
                    )?;
                } else {
                    self.each(lk, &mut one)?;
                }
            }
            off += lk;
        }
        self.pop_scope();
        self.b.ins().jump(done, &[]);
        self.b.switch_to_block(done);
        for (c, lk, buf) in bufs {
            self.fold_from(buf, c, None, lk)?;
        }
        Ok(())
    }

    /// The KernelCtx of kernel-call op `oi`: every CallKernel and Rng op
    /// has one of its own, after the frame's per-site contexts
    /// (`SlotFacts::op_ctx`).
    fn op_ctx(&mut self, oi: u32) -> Value {
        let k = self.m.sites.len() as i64 + self.facts.op_ctx[oi as usize] as i64;
        let ctxs = self.field(self.o.ctxs);
        self.b.ins().iadd_imm_s(ctxs, k * self.o.ctx_size as i64)
    }

    /// Stores the fields of `ctx` that kernel call `o` sets and that stay
    /// the same from call to call: the variant, the state, and the
    /// descriptors of the operands and their adjoints, which address
    /// `vals`, `adj`, the data or the pool at fixed offsets. The other
    /// fields keep the zeros of a fresh KernelCtx.
    fn ctx_fill(&mut self, oi: u32, o: &Op, ctx: Value) -> Result<CtxShape, Fail> {
        let o_ = self.o;
        let site = &self.m.sites[o.aux as usize];
        let (variant, unit_seed) = (site.variant, site.unit_seed);
        let (stateful, adjoint_mask) = (site.stateful, site.adjoint_mask);
        let backward = o.sub == CALL_BACKWARD_POP || o.sub == CALL_BACKWARD_READ;
        let v8 = self.b.ins().iconst(types::I8, variant as i64);
        self.b.ins().store(mem(), v8, ctx, o_.ctx_variant as i32);
        let uflags = (if unit_seed != 0 {
            CTX_UNIT_SEED as i64
        } else {
            0
        }) | (if o.flags & OP_FLAG_ADJ_OVERWRITE != 0 {
            CTX_ADJ_OVERWRITE as i64
        } else {
            0
        });
        if uflags != 0 {
            let uv = self.b.ins().iconst(types::I8, uflags);
            self.b.ins().store(mem(), uv, ctx, o_.ctx_unit_seed as i32);
        }
        let es = self.field(o_.eval_state);
        self.b.ins().store(mem(), es, ctx, o_.ctx_eval_state as i32);
        if stateful {
            // ctx.state = frame.states ? frame.states[site] : nullptr.
            let states = self.b.ins().load(PTR, mem(), self.frame, o_.states as i32);
            let have = self.b.create_block();
            let done = self.b.create_block();
            self.b.append_block_param(done, PTR);
            let null = self.iconst(0);
            self.b.ins().brif(states, have, &[], done, &[null.into()]);
            self.b.switch_to_block(have);
            let at = self.b.ins().iadd_imm_s(states, o.aux as i64 * 8);
            let st = self.b.ins().load(PTR, mem(), at, 0);
            self.b.ins().jump(done, &[st.into()]);
            self.b.switch_to_block(done);
            let st = self.b.block_params(done)[0];
            self.b.ins().store(mem(), st, ctx, o_.ctx_state as i32);
        }
        let mut shape = CtxShape::default();
        let (out, out2);
        if !backward {
            let n = o.n_in as usize;
            if n > 6 {
                return bad(oi, o, "a kernel takes at most 6 inputs");
            }
            if o.n_out < 1 {
                return bad(oi, o, "a kernel needs an output");
            }
            for k in 0..n {
                let v = self.m.input(o, k);
                shape.ins.push((self.vptr(v), self.len(v)));
            }
            out = self.m.output(o, 0);
            out2 = (o.n_out > 1).then(|| self.m.output(o, 1));
        } else {
            let (n, k_out) = kernel_arity(oi, o)?;
            let null = self.iconst(0);
            for k in 0..n {
                let (orig, val) = (self.m.input(o, k), self.m.input(o, n + k));
                shape.ins.push((self.vptr(val), self.len(val)));
                // Only the inputs in the site's adjoint mask receive one.
                let live = self.has_cell(orig) && (adjoint_mask >> k) & 1 != 0;
                let p = if live {
                    self.cell_ptr(oi, o, orig)?
                } else {
                    null
                };
                shape.in_adj.push((p, self.len(orig)));
                shape.adj_live.push(live);
            }
            let out0 = self.m.input(o, 2 * n);
            out = self.m.input(o, 2 * n + k_out);
            out2 = (k_out > 1).then(|| self.m.input(o, 2 * n + k_out + 1));
            let p = if self.has_cell(out0) {
                self.cell_ptr(oi, o, out0)?
            } else {
                null
            };
            self.desc(ctx, o_.ctx_out_adj_vec, p, self.len(out0));
        }
        for (k, &(p, n)) in shape.ins.iter().enumerate() {
            self.desc(ctx, o_.ctx_in + 16 * k as u32, p, n);
        }
        for (k, &(p, n)) in shape.in_adj.iter().enumerate() {
            self.desc(ctx, o_.ctx_in_adj + 16 * k as u32, p, n);
        }
        let n_in = self.b.ins().iconst(I32, shape.ins.len() as i64);
        self.b.ins().store(mem(), n_in, ctx, o_.ctx_n_in as i32);
        let p = self.vptr(out);
        self.desc(ctx, o_.ctx_out, p, self.len(out));
        if let Some(y) = out2 {
            let p = self.vptr(y);
            self.desc(ctx, o_.ctx_out2, p, self.len(y));
        }
        Ok(shape)
    }

    /// The kernel calls of the function, each with a context of its own
    /// whose call-invariant fields the entry stores once per frame.
    fn filled_ops(&self) -> Vec<u32> {
        fn walk(l: &Lower, r: u32, depth: u32, out: &mut Vec<u32>) {
            let m = l.m;
            if r as usize >= m.regions.len() || depth >= MAX_DEPTH {
                return;
            }
            for &oi in &m.regions[r as usize].ops {
                let o = m.ops[oi as usize];
                // A builtin site falls back to `kernel_call`.
                if (o.kind == op::CALL_KERNEL || o.kind == op::RNG)
                    && !density_pullback(&o)
                    && m.sites
                        .get(o.aux as usize)
                        .is_some_and(|s| s.dyn_lengths == 0)
                {
                    out.push(oi);
                }
                for k in 0..o.n_regions as usize {
                    walk(l, m.region_of(&o, k), depth + 1, out);
                }
            }
        }
        let mut out = Vec::new();
        walk(self, self.f.body, 0, &mut out);
        out
    }

    /// Whether kernel-call op `o` reaches `kernel_call`, rather than the
    /// inline pullback or a builtin site (`kernel`).
    fn calls_kernel(&self, o: &Op) -> bool {
        if density_pullback(o) {
            return false;
        }
        let Some(site) = self.m.sites.get(o.aux as usize) else {
            return true;
        };
        !(o.kind == op::CALL_KERNEL
            && o.sub == CALL_FORWARD
            && site.scratch_len == 0
            && site.dyn_lengths == 0
            && ((site.opcode == SITE_TABLE_READ && o.n_in == 1 && o.n_out == 1)
                || (site.opcode == SITE_LOOP_BOUNDS && o.n_in == 2 && o.n_out == 2)))
    }

    /// Stores the call-invariant context fields of every kernel call of the
    /// function, on the entry's first run in a frame (`IrFrame::ctx_bound`
    /// bit `fi`; a function past bit 63 stores them on every run). The
    /// runtime clears the bits when it changes an address that they hold.
    fn fill_ctxs(&mut self, fi: u32) -> Result<(), Fail> {
        let ops = self.filled_ops();
        if ops.is_empty() {
            return Ok(());
        }
        let n = self.m.sites.len() as i64 + self.facts.n_op_ctxs as i64;
        let o_ = self.o;
        self.check_frame(
            n,
            o_.n_ctxs,
            b"StanLIR: the frame has fewer kernel contexts than the module",
        );
        let after = self.b.create_block();
        let bit = (fi < 64).then(|| 1i64 << fi);
        if let Some(bit) = bit {
            let fill = self.b.create_block();
            let bound = self
                .b
                .ins()
                .load(I64, mem(), self.frame, o_.ctx_bound as i32);
            let set = self.b.ins().band_imm_s(bound, bit);
            self.b.ins().brif(set, after, &[], fill, &[]);
            self.b.switch_to_block(fill);
        }
        for oi in ops {
            let o = self.m.ops[oi as usize];
            let ctx = self.op_ctx(oi);
            self.ctx_fill(oi, &o, ctx)?;
        }
        if let Some(bit) = bit {
            let bound = self
                .b
                .ins()
                .load(I64, mem(), self.frame, o_.ctx_bound as i32);
            let set = self.b.ins().bor_imm_s(bound, bit);
            self.b
                .ins()
                .store(mem(), set, self.frame, o_.ctx_bound as i32);
        }
        self.b.ins().jump(after, &[]);
        self.b.switch_to_block(after);
        Ok(())
    }

    fn kernel_call(&mut self, oi: u32, o: &Op) -> Result<(), Fail> {
        let site_ix = o.aux as usize;
        let Some(site) = self.m.sites.get(site_ix) else {
            return bad(oi, o, format!("kernel site {site_ix} does not exist"));
        };
        let len = site.scratch_len;
        let (dyn_lengths, dyn_extent_in, dyn_capacity) =
            (site.dyn_lengths, site.dyn_extent_in, site.dyn_capacity);
        let call = o.sub;
        if call > CALL_BACKWARD_READ {
            return bad(oi, o, format!("unknown kernel call {call}"));
        }
        let backward = call == CALL_BACKWARD_POP || call == CALL_BACKWARD_READ;
        let o_ = self.o;
        // The op's own KernelCtx (`op_ctx`). The entry stores the fields
        // that stay the same from call to call once per frame
        // (`fill_ctxs`). A dynamic-length call stores them on every call,
        // because its callout rewrites the lengths. Every call stores what
        // changes: the output adjoints and the scratch.
        let ctx = self.op_ctx(oi);
        let shape = if dyn_lengths != 0 {
            self.ctx_fill(oi, o, ctx)?
        } else {
            CtxShape::default()
        };
        if backward {
            let (n, k_out) = kernel_arity(oi, o)?;
            let outs = [(2 * n, o_.ctx_out_adj), (2 * n + 1, o_.ctx_out2_adj)];
            for &(at, field) in outs.iter().take(k_out.min(2)) {
                let y = self.m.input(o, at);
                // The interpreter passes 0 for an empty output, whose cell
                // has no first element; the field keeps its zero then.
                if self.has_cell(y) && self.len(y) > 0 {
                    let c = self.cell(oi, o, y)?;
                    let x = self.ld(c, Ix::C(0));
                    self.b.ins().store(mem(), x, ctx, field as i32);
                }
            }
        }
        let CtxShape {
            ins,
            mut in_adj,
            adj_live,
        } = shape;

        // A kCompensated backward adds into a buffer of -0.0 per input whose
        // cell has a compensation; after the call each element is one term
        // (the interpreter's fold_begin and fold_end). Inputs that share a
        // cell share its buffer. For SITE_DIRECT_COMP (single active input,
        // zero scratch), pass the compensation buffer directly in ctx.scratch
        // so the kernel accumulates into (in_adj, comp) without per-tile
        // rounding or temporary buffer copies.
        let mut direct_comp = false;
        let mut redirects: Vec<(Mem, i64, Value)> = Vec::new();
        if backward && !self.folds.is_empty() {
            let (n, _) = kernel_arity(oi, o)?;
            if site.opcode == SITE_DIRECT_COMP && n >= 1 && (site.adjoint_mask & 1) != 0 {
                let orig = self.m.input(o, 0);
                if self.has_cell(orig) {
                    let c = self.cell(oi, o, orig)?;
                    if let Some(comp) = self.fold_comp(c) {
                        let comp_ptr = self.b.ins().iadd_imm_s(comp.base, comp.off * 8);
                        self.b
                            .ins()
                            .store(mem(), comp_ptr, ctx, o_.ctx_scratch as i32);
                        direct_comp = true;
                    }
                }
            }
            if !direct_comp {
                let mut wants: Vec<(usize, Mem, i64)> = Vec::new();
                for k in 0..n {
                    let orig = self.m.input(o, k);
                    if !self.has_cell(orig) || (site.adjoint_mask >> k) & 1 == 0 {
                        continue;
                    }
                    let c = self.cell(oi, o, orig)?;
                    if self.fold_comp(c).is_some() {
                        wants.push((k, c, self.len(orig)));
                    }
                }
                let mut total = 0;
                let mut at: Vec<(i64, i64)> = Vec::new();
                for &(_, c, l) in &wants {
                    if !at.iter().any(|&(off, _)| off == c.off) {
                        at.push((c.off, total));
                        total += l;
                    }
                }
                if total > 0 {
                    let base = self.fold_buffer(total)?;
                    for &(k, c, l) in &wants {
                        let start = at.iter().find(|&&(off, _)| off == c.off).unwrap().1;
                        let p = self.b.ins().iadd_imm_s(base, start * 8);
                        let field = o_.ctx_in_adj + 16 * k as u32;
                        self.b.ins().store(mem(), p, ctx, field as i32);
                        if let Some(e) = in_adj.get_mut(k) {
                            e.0 = p;
                        }
                        if !redirects.iter().any(|r| r.0.off == c.off) {
                            redirects.push((c, l, p));
                        }
                    }
                }
            }
        }

        // Scratch on the f64 tape.
        let mut saved = None;
        if len > 0 {
            if !backward {
                let start = self.load_i64(o_.tape_f64_top);
                let a = o_.scratch_alignment as i64;
                let r = self.b.ins().urem_imm_s(start, a);
                let am = self.iconst(a);
                let d = self.b.ins().isub(am, r);
                let pad = self.b.ins().urem_imm_s(d, a);
                let s0 = self.b.ins().iadd(start, pad);
                let need = self.b.ins().iadd_imm_s(s0, len + 1);
                self.reserve(0, need)?;
                let data = self.field_mut(o_.tape_f64);
                let sh = self.b.ins().ishl_imm_s(s0, 3);
                let scratch = self.b.ins().iadd(data, sh);
                self.b
                    .ins()
                    .store(mem(), scratch, ctx, o_.ctx_scratch as i32);
                saved = Some((start, pad, s0));
            } else {
                let scratch = self.scratch_back(call == CALL_BACKWARD_READ, len)?;
                self.b
                    .ins()
                    .store(mem(), scratch, ctx, o_.ctx_scratch as i32);
            }
        }

        // site_fns[2 * site + backward]
        let table = self.field(o_.site_fns);
        let slot = (2 * site_ix + backward as usize) as i64 * 8;
        let kfn = if let Ok(s) = i32::try_from(slot) {
            self.b.ins().load(PTR, fixed(), table, s)
        } else {
            let p = self.b.ins().iadd_imm_s(table, slot);
            self.b.ins().load(PTR, fixed(), p, 0)
        };
        let frame = self.frame;
        // A runtime range (KernelSite kDynamicRange): the ranged inputs and
        // their adjoints become elements lo..hi, none when hi < lo, and the
        // kernel is called directly. The lowering (Lowerer::runtime_range)
        // checks a non-empty range against the vector before the call.
        let ranged = dyn_lengths & DYN_RANGE != 0;
        if ranged {
            let e = dyn_extent_in as usize;
            if e + 1 >= ins.len() {
                return bad(oi, o, "a range needs its bounds");
            }
            let lo_f = self.b.ins().load(F64, mem(), ins[e].0, 0);
            let hi_f = self.b.ins().load(F64, mem(), ins[e + 1].0, 0);
            let lo = self.b.ins().fcvt_to_sint_sat(I64, lo_f);
            let hi = self.b.ins().fcvt_to_sint_sat(I64, hi_f);
            let some = self.b.ins().icmp(IntCC::SignedGreaterThanOrEqual, hi, lo);
            let zero = self.iconst(0);
            let lo1 = self.b.ins().iadd_imm_s(lo, -1);
            let begin = self.b.ins().select(some, lo1, zero);
            let span = self.b.ins().isub(hi, lo);
            let span1 = self.b.ins().iadd_imm_s(span, 1);
            let n = self.b.ins().select(some, span1, zero);
            let shift = self.b.ins().ishl_imm_s(begin, 3);
            for k in (0..e).filter(|k| (dyn_lengths >> k) & 1 != 0) {
                let at = (o_.ctx_in + 16 * k as u32) as i32;
                let p = self.b.ins().iadd(ins[k].0, shift);
                self.b.ins().store(mem(), p, ctx, at);
                self.b.ins().store(mem(), n, ctx, at + 8);
                if backward && adj_live.get(k).copied().unwrap_or(false) {
                    let at = (o_.ctx_in_adj + 16 * k as u32) as i32;
                    let q = self.b.ins().iadd(in_adj[k].0, shift);
                    self.b.ins().store(mem(), q, ctx, at);
                    self.b.ins().store(mem(), n, ctx, at + 8);
                }
            }
            let ne = self.b.ins().iconst(I32, e as i64);
            self.b.ins().store(mem(), ne, ctx, o_.ctx_n_in as i32);
        }
        // A kernel sees only its context, never the frame's tapes, so the
        // tape variables stay valid across the call (stanli_jit.h); the
        // failure path stores them.
        if dyn_lengths != 0 && !ranged {
            // apply_dynamic_length, the forward's tail fill and the call.
            let f = self.fn_ptr(fns::CALL_KERNEL_DYN);
            let bits = dyn_lengths as i64
                | ((dyn_extent_in as u8 as i64) << 8)
                | if backward { 0 } else { DYN_FORWARD };
            let d = self.b.ins().iconst(I32, bits);
            let cap = self.iconst(dyn_capacity);
            let c = self
                .b
                .ins()
                .call_indirect(self.sigs.kernel_dyn, f, &[ctx, kfn, frame, d, cap]);
            let st = self.b.inst_results(c)[0];
            self.check(st);
        } else if site.opcode == SITE_NOEXCEPT || site.opcode == SITE_DIRECT_COMP {
            self.b
                .ins()
                .call_indirect(self.sigs.kernel_nothrow, kfn, &[ctx]);
        } else {
            let f = self.fn_ptr(fns::CALL_KERNEL);
            let c = self
                .b
                .ins()
                .call_indirect(self.sigs.kernel, f, &[ctx, kfn, frame]);
            let st = self.b.inst_results(c)[0];
            self.check(st);
        }
        if direct_comp {
            let null = self.iconst(0);
            self.b.ins().store(mem(), null, ctx, o_.ctx_scratch as i32);
        }
        for (c, l, buf) in redirects {
            self.fold_from(buf, c, None, l)?;
        }
        // The kernel wrote its outputs through pointers.
        for k in 0..o.n_out as usize {
            let y = self.m.output(o, k);
            if self.len(y) == 1 {
                self.unmark(self.m.ty(y).off);
            }
        }

        if let Some((start, pad, s0)) = saved {
            if call == CALL_FORWARD_SAVE_SCRATCH {
                let data = self.field_mut(o_.tape_f64);
                let end = self.b.ins().iadd_imm_s(s0, len);
                let sh = self.b.ins().ishl_imm_s(end, 3);
                let at = self.b.ins().iadd(data, sh);
                let padf = self.i_to_f(pad);
                self.b.ins().store(mem(), padf, at, 0);
                let top = self.b.ins().iadd_imm_s(end, 1);
                self.store_i64(top, o_.tape_f64_top);
            } else {
                self.store_i64(start, o_.tape_f64_top);
            }
        }
        Ok(())
    }

    // ---- control flow ----

    /// Drops the shadow facts of the slots that `regions` write: a loop
    /// body starts each iteration with whatever the last one left.
    fn kill_written(&mut self, regions: &[u32]) {
        if self.marks.is_empty() {
            return;
        }
        for &r in regions {
            let w = match self.written.get(&r) {
                Some(w) => w.clone(),
                None => {
                    let mut out = Vec::new();
                    let mut on_stack = vec![false; self.m.regions.len()];
                    written_scalars(self.m, r, &mut out, &mut on_stack, 0);
                    out.sort_unstable();
                    out.dedup();
                    let w = std::rc::Rc::new(out);
                    self.written.insert(r, w.clone());
                    w
                }
            };
            for slot in w.iter() {
                self.marks.remove(slot);
            }
        }
    }

    /// One iteration of the loop over `body`: a scope whose dirty slots are
    /// stored at its end, unless it is `fast`.
    fn iteration(
        &mut self,
        fast: bool,
        body: u32,
        f: impl FnOnce(&mut Self) -> Result<(), Fail>,
    ) -> Result<(), Fail> {
        self.push_scope(true, fast);
        self.scopes.last_mut().unwrap().body = body;
        // The last iteration after fast ones (`counted_loop`).
        if !fast && self.peeled_last {
            self.scopes.last_mut().unwrap().peeled = true;
            self.peeled_last = false;
        }
        f(self)?;
        self.flush_loop();
        self.pop_scope();
        Ok(())
    }

    /// `trip` iterations of `body` (given the iteration number), with the
    /// dirty slots stored after each. When `peel` allows, the last
    /// iteration is a separate copy, and the others store nothing and may
    /// defer Select arms (see `Scope::fast` and `lazy_on`).
    fn counted_loop(
        &mut self,
        trip: Value,
        body_region: u32,
        body: &mut dyn FnMut(&mut Self, Value) -> Result<(), Fail>,
    ) -> Result<(), Fail> {
        let peel = self.peel
            && region_size(self.m, body_region, PEEL_OPS, 0) < PEEL_OPS
            && !nests_loop(self.m, body_region, 0);
        if !peel {
            return self.count_loop(trip, &mut |l, t| {
                let Ix::D(t) = t else { unreachable!() };
                l.iteration(false, body_region, |l| body(l, t))
            });
        }
        #[cfg(test)]
        if self.op_insts.is_none() {
            let n = region_size(self.m, body_region, usize::MAX, 0);
            PEELED.with(|p| p.borrow_mut().push(n));
        }
        let last = self.b.ins().iadd_imm_s(trip, -1);
        self.count_loop(last, &mut |l, t| {
            let Ix::D(t) = t else { unreachable!() };
            l.iteration(true, body_region, |l| body(l, t))
        })?;
        let fin = self.b.create_block();
        let after = self.b.create_block();
        let any = self.b.ins().icmp_imm_s(IntCC::SignedGreaterThan, trip, 0);
        self.b.ins().brif(any, fin, &[], after, &[]);
        self.b.switch_to_block(fin);
        self.peeled_last = true;
        self.iteration(false, body_region, |l| body(l, last))?;
        self.b.ins().jump(after, &[]);
        self.b.switch_to_block(after);
        Ok(())
    }

    /// Enters a light function body (`light_body`): loads the variables of
    /// the promoted slots that the body touches, as a light loop's preheader
    /// does, and lowers the body inside the light scope.
    fn enter_light_body(&mut self) {
        let m = self.m;
        let body = self.f.body as usize;
        let mut keys = Vec::new();
        let mut seen = HashSet::default();
        let mut on_stack = vec![false; m.regions.len()];
        on_stack[body] = true;
        for &a in &m.regions[body].args {
            self.touched_value(a, &mut keys, &mut seen);
        }
        for &qi in &m.regions[body].ops {
            let q = m.ops[qi as usize];
            self.touched(&q, &mut keys, &mut seen, &mut on_stack, 1);
        }
        if self.f.role == crate::slr1::ROLE_FWDBWD {
            let (adj_keys, val_keys): (Vec<_>, Vec<_>) =
                keys.into_iter().partition(|k| k.0 == Sp::Adj);
            self.load_promoted(val_keys);
            if !adj_keys.is_empty() {
                let first_adj = m.regions[body]
                    .ops
                    .iter()
                    .position(|&qi| touches_adj(m, &m.ops[qi as usize], 0));
                if let Some(at) = first_adj {
                    let first_op = m.ops[m.regions[body].ops[at] as usize];
                    let load_at =
                        if first_op.kind == op::ADJ_ZERO && (first_op.law & ADJ_ZERO_PREFIX) != 0 {
                            at + 1
                        } else {
                            at
                        };
                    if load_at == 0 {
                        self.load_promoted(adj_keys);
                    } else if load_at < m.regions[body].ops.len() {
                        self.deferred_adj = Some((load_at, adj_keys));
                    }
                }
            }
        } else {
            self.load_promoted(keys);
        }
        self.light_depth += 1;
        self.light_base = self.scopes.len();
    }

    /// Defines the variables of promoted slots `keys` from memory (or 0.0
    /// for body-local slots that never cross the function boundary).
    fn load_promoted(&mut self, keys: Vec<(Sp, i64)>) {
        for key in keys {
            if self.body_local.contains(&key) {
                let v = self.var_of(key);
                let zero = self.fconst(0.0);
                self.b.def_var(v, zero);
                continue;
            }
            if key.0 == Sp::Adj {
                self.uses_adj = true;
            }
            let v = self.var_of(key);
            let (p, at) = self.slot_addr(key);
            let x = self.b.ins().load(F64, mem(), p, at);
            self.b.def_var(v, x);
        }
    }

    /// A For or While. The outermost light loop around a point loads the
    /// variables of the promoted slots that it touches (see `Promo`).
    fn lower_loop(&mut self, oi: u32, o: &Op) -> Result<(), Fail> {
        let enter = self.light_depth == 0 && !self.promo.slots.is_empty() && light_loop(self.m, o);
        if enter {
            let mut keys = Vec::new();
            let mut seen = HashSet::default();
            let mut on_stack = vec![false; self.m.regions.len()];
            self.touched(o, &mut keys, &mut seen, &mut on_stack, 0);
            self.load_promoted(keys);
            self.light_depth += 1;
        }
        let outer_base = self.light_base;
        if enter {
            self.light_base = self.scopes.len();
        }
        let r = if o.kind == op::FOR {
            self.lower_for(oi, o)
        } else {
            self.lower_while(oi, o)
        };
        if enter {
            self.light_depth -= 1;
            self.light_base = outer_base;
        }
        r
    }

    /// The promoted slots that op `o` and its regions touch, in first-touch
    /// order.
    fn touched(
        &self,
        o: &Op,
        keys: &mut Vec<(Sp, i64)>,
        seen: &mut HashSet<(Sp, i64)>,
        on_stack: &mut Vec<bool>,
        depth: u32,
    ) {
        let m = self.m;
        let mut vals: Vec<u32> = (0..o.n_in as usize).map(|k| m.input(o, k)).collect();
        vals.extend((0..o.n_out as usize).map(|k| m.output(o, k)));
        let mut inner = Vec::new();
        for k in 0..o.n_regions as usize {
            let ri = m.region_of(o, k) as usize;
            if ri >= m.regions.len() || on_stack[ri] || depth >= MAX_DEPTH {
                continue;
            }
            vals.extend(m.regions[ri].args.iter().copied());
            inner.push(ri);
        }
        for v in vals {
            self.touched_value(v, keys, seen);
        }
        // The compensation of a scalar cell that a kCompensated op folds
        // into (promoted with the cell, see `plan`).
        for (_, len, comp) in fold_targets(m, self.f, o) {
            let key = (Sp::Adj, comp);
            if len == 1 && self.promo.slots.contains(&key) && seen.insert(key) {
                keys.push(key);
            }
        }
        for ri in inner {
            on_stack[ri] = true;
            for &qi in &m.regions[ri].ops {
                let q = m.ops[qi as usize];
                self.touched(&q, keys, seen, on_stack, depth + 1);
            }
            on_stack[ri] = false;
        }
    }

    /// Adds the promoted slots of scalar `v` (its value and adjoint cell)
    /// to `keys`, in first-touch order.
    fn touched_value(&self, v: u32, keys: &mut Vec<(Sp, i64)>, seen: &mut HashSet<(Sp, i64)>) {
        let t = self.m.ty(v);
        if t.len != 1 {
            return;
        }
        let cell = cell_at(self.f, v).map(|at| (Sp::Adj, at));
        for key in std::iter::once((Sp::Vals, t.off)).chain(cell) {
            if self.promo.slots.contains(&key) && seen.insert(key) {
                keys.push(key);
            }
        }
    }

    /// Integer constants that this loop reads from slots that this function
    /// never writes, where the module's only writer of the slot is a Const
    /// op (usually of the forward pass, read here by the reverse pass).
    fn foreign_consts(&mut self, o: &Op) -> Vec<(u32, i64)> {
        let m = self.m;
        if self.foreign.is_none() {
            let mut written = Vec::new();
            let mut on_stack = vec![false; m.regions.len()];
            written_scalars(m, self.f.body, &mut written, &mut on_stack, 0);
            let written: HashSet<i64> = written.into_iter().collect();
            // Slots whose only writer in the module is an integer Const.
            let mut consts = HashMap::<i64, Option<i64>>::default();
            for co in &m.ops {
                for k in 0..co.n_out as usize {
                    let t = m.ty(m.output(co, k));
                    if t.len != 1 {
                        continue;
                    }
                    let c = m.pool.get(co.aux as usize).copied();
                    let val = match c {
                        Some(c)
                            if co.kind == op::CONST
                                && c == c.trunc()
                                && c.abs() <= EXACT_F64_INT as f64 =>
                        {
                            Some(c as i64)
                        }
                        _ => None,
                    };
                    consts.entry(t.off).and_modify(|e| *e = None).or_insert(val);
                }
            }
            let known = consts
                .into_iter()
                .filter_map(|(slot, c)| Some((slot, c?)))
                .filter(|(slot, _)| !written.contains(slot))
                .collect();
            self.foreign = Some(known);
        }
        let known = self.foreign.as_ref().unwrap();
        let mut found: Vec<(u32, i64)> = Vec::new();
        let mut seen = HashSet::default();
        let mut visit = |v: u32, found: &mut Vec<(u32, i64)>| {
            let t = m.ty(v);
            if t.len == 1 && !covered(&self.promo.multi_vals, t.off) && seen.insert(t.off) {
                if let Some(&c) = known.get(&t.off) {
                    if !self.marks.contains_key(&t.off) {
                        found.push((v, c));
                    }
                }
            }
        };
        for k in 0..o.n_in as usize {
            visit(m.input(o, k), &mut found);
        }
        let mut stack: Vec<(u32, u32)> = (0..o.n_regions as usize)
            .map(|k| (m.region_of(o, k), 0))
            .collect();
        while let Some((r, depth)) = stack.pop() {
            if r as usize >= m.regions.len() || depth >= MAX_DEPTH {
                continue;
            }
            for &oi in &m.regions[r as usize].ops {
                let io = m.ops[oi as usize];
                for k in 0..io.n_in as usize {
                    visit(m.input(&io, k), &mut found);
                }
                stack.extend((0..io.n_regions as usize).map(|k| (m.region_of(&io, k), depth + 1)));
            }
        }
        found.truncate(MAX_GUARDS);
        found
    }

    /// A For loop. When it reads integer constants that another function
    /// wrote (see `foreign_consts`), a check of their slots chooses between
    /// a copy that knows their values and a plain copy for any other frame.
    fn lower_for(&mut self, oi: u32, o: &Op) -> Result<(), Fail> {
        let facts = if self.peel && !self.guarded {
            self.foreign_consts(o)
        } else {
            Vec::new()
        };
        if facts.is_empty() {
            return self.lower_for_body(oi, o);
        }
        let mut ok: Option<Value> = None;
        for &(v, c) in &facts {
            let vm = self.vm(v);
            let x = self.ld(vm, Ix::C(0));
            let cf = self.fconst(c as f64);
            let eq = self.b.ins().fcmp(FloatCC::Equal, x, cf);
            ok = Some(match ok {
                None => eq,
                Some(a) => self.b.ins().band(a, eq),
            });
        }
        let known = self.b.create_block();
        let plain = self.b.create_block();
        let merge = self.b.create_block();
        self.b.ins().brif(ok.unwrap(), known, &[], plain, &[]);
        self.guarded = true;
        for (blk, specialize) in [(known, true), (plain, false)] {
            self.b.switch_to_block(blk);
            self.push_scope(false, false);
            let peel = self.peel;
            if specialize {
                // The slot equals the constant, so its shadow is exact.
                for &(v, c) in &facts {
                    let slot = self.m.ty(v).off;
                    self.marks.insert(slot, (c, c));
                    self.scopes.last_mut().unwrap().marked.push(slot);
                }
            } else {
                self.peel = false;
            }
            let r = self.lower_for_body(oi, o);
            self.peel = peel;
            self.pop_scope();
            r?;
            self.b.ins().jump(merge, &[]);
        }
        self.guarded = false;
        self.b.switch_to_block(merge);
        Ok(())
    }

    fn lower_for_body(&mut self, oi: u32, o: &Op) -> Result<(), Fail> {
        if o.n_regions < 1 || o.n_in < 1 {
            return bad(oi, o, "needs a body and a trip count or bounds");
        }
        let body = self.m.region_of(o, 0);
        if o.law & FOR_REVERSE != 0 {
            let (trip, _) = self.int64_of(self.m.input(o, 0));
            self.kill_written(&[body]);
            return self.counted_loop(trip, body, &mut |l, _| {
                l.region(body)?;
                Ok(())
            });
        }
        if o.n_in < 2 {
            return bad(oi, o, "needs bounds");
        }
        let args = self.m.regions[body as usize].args.clone();
        if args.is_empty() {
            return bad(oi, o, "the body has no induction argument");
        }
        let carried = args[1..].to_vec();
        let init = self.ins(o, 2, o.n_in as usize - 2);
        if init.len() != carried.len() || o.n_out as usize != carried.len() {
            return bad(oi, o, "carried values do not match");
        }
        let (lo, lr) = self.int64_of(self.m.input(o, 0));
        let (hi, hr) = self.int64_of(self.m.input(o, 1));
        let d = self.b.ins().isub(hi, lo);
        let t = self.b.ins().iadd_imm_s(d, 1);
        let zero = self.iconst(0);
        let pos = self.b.ins().icmp(IntCC::SignedGreaterThan, t, zero);
        let trip = self.b.ins().select(pos, t, zero);
        self.assign(oi, o, &init, &carried)?;
        // The induction variable lies in [lo, hi] whenever the body runs.
        let iv_range = if lr != FULL_I64 && hr != FULL_I64 {
            (lr.0, hr.1)
        } else {
            FULL_I64
        };
        let unroll = if lr.0 == lr.1 && hr.0 == hr.1 {
            let n = (hr.0 as i128 - lr.0 as i128 + 1).max(0);
            (n <= UNROLL_TRIPS
                && n * (region_size(self.m, body, UNROLL_OPS, 0) as i128) < UNROLL_OPS as i128)
                .then_some(n as i64)
        } else {
            None
        };
        if let Some(n) = unroll {
            // A short loop with constant bounds becomes straight-line code,
            // with the induction variable a constant in each copy.
            self.unrolled.push((body, self.scopes.len()));
            for k in 0..n {
                let i = lr.0 + k;
                let s = self.iconst(i);
                let f = self.fconst(i as f64);
                self.st_int(args[0], s, f, (i, i));
                let y = self.region(body)?;
                let ys = self.yield_of(oi, o, y, 0, carried.len())?;
                self.assign(oi, o, &ys, &carried)?;
            }
            self.unrolled.pop();
        } else if (o.law & FOR_BLOCK) != 0
            && (o.law & LOOP_PUSH_TRIP) == 0
            && carried.is_empty()
            && (self.block_simd || (o.law & FOR_CHUNK_REDUCE) != 0)
            && self.try_lower_for_block(oi, o, body, args[0], lo, trip, lr, hr, iv_range)?
        {
            // Lowered as SIMD F64X2 (register-fused or 64-lane SoA) + scalar epilogue.
        } else {
            self.kill_written(&[body]);
            let ahead = f64_pushes(self.m, body);
            self.counted_loop(trip, body, &mut |l, t| {
                if let Some(k) = ahead {
                    // TapeArena::grow picks the same capacity for the same
                    // need and current capacity, so asking for this
                    // iteration's room at its start leaves the tape as
                    // growing at each push would.
                    let top = l.load_i64(l.o.tape_f64_top);
                    let need = l.b.ins().iadd_imm_s(top, k);
                    l.reserve(0, need)?;
                }
                let i = l.b.ins().iadd(lo, t);
                let fi = l.i_to_f(i);
                l.st_int(args[0], i, fi, iv_range);
                let outer = std::mem::replace(&mut l.reserved_ahead, ahead.is_some());
                let y = l.region(body);
                l.reserved_ahead = outer;
                let ys = l.yield_of(oi, o, y?, 0, carried.len())?;
                l.assign(oi, o, &ys, &carried)
            })?;
        }
        let outs = self.outs(o);
        self.assign(oi, o, &carried, &outs)?;
        if o.law & LOOP_PUSH_TRIP != 0 {
            self.push_trip(trip)?;
        }
        Ok(())
    }

    fn lower_while(&mut self, oi: u32, o: &Op) -> Result<(), Fail> {
        if o.n_regions < 2 {
            return bad(oi, o, "needs before and after regions");
        }
        let (before, after) = (self.m.region_of(o, 0), self.m.region_of(o, 1));
        let b_args = self.m.regions[before as usize].args.clone();
        let a_args = self.m.regions[after as usize].args.clone();
        let init = self.ins(o, 0, o.n_in as usize);
        self.assign(oi, o, &init, &b_args)?;
        self.kill_written(&[before, after]);
        let count = self.b.declare_var(I64);
        let zero = self.iconst(0);
        self.b.def_var(count, zero);
        let header = self.b.create_block();
        let exit = self.b.create_block();
        let cont = self.b.create_block();
        let done = self.b.create_block();
        self.b.ins().jump(header, &[]);
        self.b.switch_to_block(header);
        self.push_scope(true, false);
        let y = self.region(before)?;
        let Some(yi) = y else {
            return bad(oi, o, "the before region ends without a Yield");
        };
        let yo = self.m.ops[yi as usize];
        if yo.n_in < 1 {
            return bad(oi, o, "the before region yields no condition");
        }
        let cm = self.vm(self.m.input(&yo, 0));
        let cv = self.ld(cm, Ix::C(0));
        let z = self.fconst(0.0);
        let stop = self.b.ins().fcmp(FloatCC::Equal, cv, z);
        // Both ways out of the before region see its writes stored.
        self.flush_loop();
        self.b.ins().brif(stop, exit, &[], cont, &[]);

        self.b.switch_to_block(cont);
        let fwd = self.yield_of(oi, o, y, 1, a_args.len())?;
        self.assign(oi, o, &fwd, &a_args)?;
        let y2 = self.region(after)?;
        let back = self.yield_of(oi, o, y2, 0, b_args.len())?;
        self.assign(oi, o, &back, &b_args)?;
        let c = self.b.use_var(count);
        let c1 = self.b.ins().iadd_imm_s(c, 1);
        self.b.def_var(count, c1);
        self.flush_loop();
        self.pop_scope();
        self.b.ins().jump(header, &[]);

        self.b.switch_to_block(exit);
        let outs = self.outs(o);
        let fwd = self.yield_of(oi, o, y, 1, outs.len())?;
        self.assign(oi, o, &fwd, &outs)?;
        self.b.ins().jump(done, &[]);

        self.b.switch_to_block(done);
        if o.law & LOOP_PUSH_TRIP != 0 {
            let n = self.b.use_var(count);
            self.push_trip(n)?;
        }
        Ok(())
    }

    fn lower_if(&mut self, oi: u32, o: &Op) -> Result<(), Fail> {
        if o.n_regions < 2 || o.n_in < 1 {
            return bad(oi, o, "needs a condition and two regions");
        }
        let cm = self.vm(self.m.input(o, 0));
        let cv = self.ld(cm, Ix::C(0));
        let c = self.nonzero(cv);
        let then_b = self.b.create_block();
        let else_b = self.b.create_block();
        let merge = self.b.create_block();
        if region_aborts(self.m, self.m.region_of(o, 0)) {
            self.b.set_cold_block(then_b);
        }
        if region_aborts(self.m, self.m.region_of(o, 1)) {
            self.b.set_cold_block(else_b);
        }
        self.b.ins().brif(c, then_b, &[], else_b, &[]);
        let outs = self.outs(o);
        for (blk, k) in [(then_b, 0), (else_b, 1)] {
            self.b.switch_to_block(blk);
            self.push_scope(false, false);
            let y = self.region(self.m.region_of(o, k))?;
            if !outs.is_empty() {
                let ys = self.yield_of(oi, o, y, 0, outs.len())?;
                self.assign(oi, o, &ys, &outs)?;
            }
            self.pop_scope();
            self.b.ins().jump(merge, &[]);
        }
        self.b.switch_to_block(merge);
        // An arm may have written a slot that held a fact before the If.
        self.kill_written(&[self.m.region_of(o, 0), self.m.region_of(o, 1)]);
        for &y in &outs {
            if self.len(y) == 1 {
                self.unmark(self.m.ty(y).off);
            }
        }
        if o.law & IF_PUSH_BIT != 0 {
            self.push_bit(c)?;
        }
        Ok(())
    }

    // ---- adjoints ----

    fn put_adj(&mut self, ow: bool, m: Mem, i: Ix, x: Value) {
        if ow {
            self.st(m, i, x);
        } else {
            self.acc(m, i, x);
        }
    }

    fn put_adj_neg(&mut self, ow: bool, m: Mem, i: Ix, x: Value) {
        if ow {
            let z = self.b.ins().f64const(0.0);
            let nx = self.b.ins().fsub(z, x);
            self.st(m, i, nx);
        } else {
            self.dec(m, i, x);
        }
    }

    fn adj_accum(&mut self, oi: u32, o: &Op) -> Result<(), Fail> {
        let need = |n: u16| -> Result<(), Fail> {
            if o.n_in < n {
                return bad(oi, o, format!("adjoint mode {} needs {n} operands", o.sub));
            }
            Ok(())
        };
        let ow = (o.flags & OP_FLAG_ADJ_OVERWRITE) != 0;
        match o.sub {
            adj::WHOLE => {
                need(2)?;
                let (dst, src) = (self.m.input(o, 0), self.m.input(o, 1));
                let c = self.cell(oi, o, dst)?;
                let s = self.vm(src);
                let (ld, ls) = (self.len(dst), self.len(src));
                if ld == ls {
                    if ow {
                        self.copy(c, s, ld)?;
                    } else if !self.bulk_add(c, s, ld) {
                        self.each(ld, &mut |l, i| {
                            let x = l.ld(s, i);
                            l.acc(c, i, x);
                            Ok(())
                        })?;
                    }
                } else if ld == 1 {
                    if ow {
                        let sum = self.b.declare_var(F64);
                        let z = self.fconst(0.0);
                        self.b.def_var(sum, z);
                        self.each(ls, &mut |l, i| {
                            let x = l.ld(s, i);
                            let cur = l.b.use_var(sum);
                            let next = l.b.ins().fadd(cur, x);
                            l.b.def_var(sum, next);
                            Ok(())
                        })?;
                        let total = self.b.use_var(sum);
                        self.st(c, Ix::C(0), total);
                    } else {
                        self.each_holding(ls, &[c], &mut |l, i| {
                            let x = l.ld(s, i);
                            l.acc(c, Ix::C(0), x);
                            Ok(())
                        })?;
                    }
                } else if ls == 1 {
                    if ow {
                        let x = self.ld(s, Ix::C(0));
                        if ld >= BULK_MIN && self.unpromoted(c, ld) {
                            self.bulk_fill(c, ld, Some(x));
                        } else {
                            self.each(ld, &mut |l, i| {
                                l.st(c, i, x);
                                Ok(())
                            })?;
                        }
                    } else {
                        self.each(ld, &mut |l, i| {
                            let x = l.ld(s, Ix::C(0));
                            l.acc(c, i, x);
                            Ok(())
                        })?;
                    }
                } else {
                    return bad(oi, o, "adjoint size mismatch");
                }
            }
            adj::ASSIGN => {
                need(2)?;
                let (dst, src) = (self.m.input(o, 0), self.m.input(o, 1));
                if self.len(src) < self.len(dst) {
                    return bad(oi, o, "source shorter than the cell");
                }
                let c = self.cell(oi, o, dst)?;
                let s = self.vm(src);
                self.copy(c, s, self.len(dst))?;
            }
            adj::INDEX => {
                if self.skip_adj_index {
                    return Ok(());
                }
                need(2)?;
                let dst = self.m.input(o, 0);
                let c = self.cell(oi, o, dst)?;
                let at = self.flat_index(oi, o, 2, o.n_in as usize - 2, dst)?;
                let sm = self.vm(self.m.input(o, 1));
                let x = self.ld(sm, Ix::C(0));
                self.acc(c, at, x);
            }
            adj::SLICE => {
                need(2)?;
                let (dst, src) = (self.m.input(o, 0), self.m.input(o, 1));
                let ld = self.len(dst);
                if o.aux as i64 + ld > self.len(src) {
                    return bad(oi, o, "slice outside the source");
                }
                let c = self.cell(oi, o, dst)?;
                let s = self.vm(src);
                let s = s.shift(o.aux as i64);
                if ow {
                    self.copy(c, s, ld)?;
                } else if !self.bulk_add(c, s, ld) {
                    self.each(ld, &mut |l, i| {
                        let x = l.ld(s, i);
                        l.acc(c, i, x);
                        Ok(())
                    })?;
                }
            }
            adj::SCATTER => {
                need(3)?;
                let (dst, src, idx) = (self.m.input(o, 0), self.m.input(o, 1), self.m.input(o, 2));
                let (n_idx, ls, size) = (self.len(idx), self.len(src), self.len(dst));
                let c = self.cell(oi, o, dst)?;
                let (sm, im) = (self.vm(src), self.vm(idx));
                // A run by its start (kGatherRun), or by Const indices that
                // run up by one (`const_run`).
                let start = if o.law & GATHER_RUN != 0 {
                    if n_idx != 1 {
                        return bad(oi, o, "a run scatter takes one start");
                    }
                    Some(self.run_start_of(idx, im, ls, size)?)
                } else {
                    if ls != 1 && ls < n_idx {
                        return bad(oi, o, "source shorter than the indices");
                    }
                    let run = self.const_run(idx, n_idx, size).filter(|_| ls >= n_idx);
                    run.map(|k| self.iconst(k))
                };
                let ks = self.const_indices(idx, size).filter(|_| n_idx <= UNROLL);
                if let Some(start) = start {
                    let ls = if o.law & GATHER_RUN != 0 { ls } else { n_idx };
                    // Distinct cells: the order of the additions does not matter.
                    let mut one = |l: &mut Self, n: Ix| {
                        let at = l.run_index(start, n);
                        let x = l.ld(sm, n);
                        l.acc(c, Ix::D(at), x);
                        Ok(())
                    };
                    if ls >= BULK_MIN && self.unpromoted(c, size) && self.unpromoted(sm, ls) {
                        let dst = self.b.ins().iadd_imm_s(c.base, c.off * 8);
                        let sh = self.b.ins().ishl_imm_s(start, 3);
                        let dst = self.b.ins().iadd(dst, sh);
                        let src = self.mem_ptr(sm);
                        let k = self.iconst(ls);
                        self.bulk2(fns::BULK_ADD_ADJ, dst, src, k);
                    } else if ls >= 2 * COPY_CHUNK
                        && self.unpromoted(c, size)
                        && self.unpromoted(sm, ls)
                    {
                        self.each_x2(
                            ls,
                            &mut |l, n| {
                                let at = Ix::D(l.run_index(start, n));
                                let x = l.ld2(sm, n);
                                let y = l.ld2(c, at);
                                let s = l.b.ins().fadd(y, x);
                                l.st2(c, at, s);
                                Ok(())
                            },
                            &mut one,
                        )?;
                    } else {
                        self.each(ls, &mut one)?;
                    }
                } else if let Some(ks) = ks {
                    let desc = o.law & DESCENDING != 0;
                    for k in 0..n_idx {
                        let n = if desc { n_idx - 1 - k } else { k };
                        let x = self.ld(sm, bix(ls, Ix::C(n)));
                        self.acc(c, Ix::C(ks[n as usize]), x);
                    }
                } else {
                    let desc = o.law & DESCENDING != 0;
                    if !desc
                        && n_idx >= BULK_MIN
                        && ls >= n_idx
                        && self.unpromoted(c, size)
                        && self.unpromoted(sm, n_idx)
                        && self.unpromoted(im, n_idx)
                    {
                        let (d, p) = (self.mem_ptr(c), self.mem_ptr(sm));
                        self.bulk_index(fns::BULK_SCATTER_ADD, d, p, size, im, n_idx)?;
                    } else if n_idx > UNROLL
                        && self.unpromoted(c, size)
                        && self.unpromoted(sm, ls)
                        && self.unpromoted(im, n_idx)
                        && Self::apart(c, size, sm, ls)
                    {
                        self.scatter_runs(c, sm, im, ls, n_idx, size, desc)?;
                    } else {
                        self.each(n_idx, &mut |l, k| {
                            let n = if desc { l.rev(n_idx, k) } else { k };
                            let raw = l.ld(im, n);
                            let at = l.checked_index(raw, size)?;
                            let x = l.ld(sm, bix(ls, n));
                            l.acc(c, Ix::D(at), x);
                            Ok(())
                        })?;
                    }
                }
            }
            adj::GATHER_FROM => {
                need(3)?;
                let (dst, src, idx) = (self.m.input(o, 0), self.m.input(o, 1), self.m.input(o, 2));
                let (n_idx, size, ld) = (self.len(idx), self.len(src), self.len(dst));
                if ld != 1 && ld < n_idx {
                    return bad(oi, o, "cell shorter than the indices");
                }
                let c = self.cell(oi, o, dst)?;
                let (sm, im) = (self.vm(src), self.vm(idx));
                self.each(n_idx, &mut |l, n| {
                    let raw = l.ld(im, n);
                    let at = l.checked_index(raw, size)?;
                    let x = l.ld(sm, Ix::D(at));
                    l.acc(c, bix(ld, n), x);
                    Ok(())
                })?;
            }
            adj::INSERT_PULL => {
                need(2)?;
                let (dst, xp) = (self.m.input(o, 0), self.m.input(o, 1));
                let cv = self.cell(oi, o, dst)?;
                let cx = self.cell(oi, o, xp)?;
                let (lv, size) = (self.len(dst), self.len(xp));
                let zero = self.fconst(0.0);
                if o.law & INSERT_RUN != 0 {
                    need(3)?;
                    let idx = self.m.input(o, 2);
                    if self.len(idx) != 1 || lv < 1 {
                        return bad(
                            oi,
                            o,
                            "a run insert pullback takes one start and non-empty value",
                        );
                    }
                    let im = self.vm(idx);
                    let start = self.run_start_of(idx, im, lv, size)?;
                    let disjoint = Self::apart(cv, lv, cx, size);
                    let mut one = |l: &mut Self, k: Ix| {
                        let at = l.run_index(start, k);
                        let x = l.ld(cx, Ix::D(at));
                        l.acc(cv, k, x);
                        l.st(cx, Ix::D(at), zero);
                        Ok(())
                    };
                    if lv >= BULK_MIN
                        && disjoint
                        && self.unpromoted(cv, lv)
                        && self.unpromoted(cx, size)
                    {
                        let src = self.mem_ptr(cx);
                        let sh = self.b.ins().ishl_imm_s(start, 3);
                        let src = self.b.ins().iadd(src, sh);
                        let dst = self.mem_ptr(cv);
                        let k = self.iconst(lv);
                        self.bulk2(fns::BULK_ADD_ADJ, dst, src, k);
                        let f = self.fn_ptr(fns::BULK_ZERO);
                        self.b
                            .ins()
                            .call_indirect(self.sigs.bulk_zero, f, &[src, k]);
                    } else if lv >= 2 * COPY_CHUNK
                        && disjoint
                        && self.unpromoted(cv, lv)
                        && self.unpromoted(cx, size)
                    {
                        let zeros = self.b.ins().splat(F64X2, zero);
                        self.each_x2(
                            lv,
                            &mut |l, k| {
                                let at = Ix::D(l.run_index(start, k));
                                let x = l.ld2(cx, at);
                                let y = l.ld2(cv, k);
                                let s = l.b.ins().fadd(y, x);
                                l.st2(cv, k, s);
                                l.st2(cx, at, zeros);
                                Ok(())
                            },
                            &mut one,
                        )?;
                    } else {
                        self.each(lv, &mut one)?;
                    }
                } else if o.n_in == 3 && self.m.ty(self.m.input(o, 2)).rank >= 1 {
                    let idx = self.m.input(o, 2);
                    let n_idx = self.len(idx);
                    if lv != 1 && lv < n_idx {
                        return bad(oi, o, "cell shorter than the indices");
                    }
                    let im = self.vm(idx);
                    self.each(n_idx, &mut |l, j| {
                        let k = l.rev(n_idx, j);
                        let raw = l.ld(im, k);
                        let at = l.checked_index(raw, size)?;
                        let x = l.ld(cx, Ix::D(at));
                        l.acc(cv, bix(lv, k), x);
                        l.st(cx, Ix::D(at), zero);
                        Ok(())
                    })?;
                } else {
                    if lv < 1 {
                        return bad(oi, o, "an empty cell");
                    }
                    let at = self.flat_index(oi, o, 2, o.n_in as usize - 2, xp)?;
                    let x = self.ld(cx, at);
                    self.acc(cv, Ix::C(0), x);
                    self.st(cx, at, zero);
                }
            }
            adj::LP => {
                need(1)?;
                let dst = self.m.input(o, 0);
                let c = self.cell(oi, o, dst)?;
                let ld = self.len(dst);
                let t = self
                    .b
                    .ins()
                    .load(F64, mem(), self.frame, self.o.lp_adj as i32);
                if ow && ld >= BULK_MIN && self.unpromoted(c, ld) {
                    self.bulk_fill(c, ld, Some(t));
                } else {
                    self.each(ld, &mut |l, i| {
                        l.put_adj(ow, c, i, t);
                        Ok(())
                    })?;
                }
            }
            adj::SELECT_ROUTE => {
                need(3)?;
                let (dst, cnd, seed) = (self.m.input(o, 0), self.m.input(o, 1), self.m.input(o, 2));
                let (lc, ld, n) = (self.len(cnd), self.len(dst), self.len(seed));
                self.bcast(oi, o, &[cnd, dst], n)?;
                let cd = self.cell(oi, o, dst)?;
                let (cm, sm) = (self.vm(cnd), self.vm(seed));
                let want = o.aux != 0;
                if ld == 1 && self.fold_comp(cd).is_none() {
                    self.each_holding(n, &[cd], &mut |l, i| {
                        let cv = l.ld(cm, bix(lc, i));
                        let nz = l.nonzero(cv);
                        let hit = if want {
                            nz
                        } else {
                            l.b.ins().bxor_imm_u(nz, 1)
                        };
                        l.cold_if(hit, false, |l| {
                            let x = l.ld(sm, i);
                            l.acc(cd, Ix::C(0), x);
                            Ok(())
                        })
                    })?;
                } else {
                    self.each(n, &mut |l, i| {
                        let cv = l.ld(cm, bix(lc, i));
                        let nz = l.nonzero(cv);
                        let hit = if want {
                            nz
                        } else {
                            l.b.ins().bxor_imm_u(nz, 1)
                        };
                        l.cold_if(hit, false, |l| {
                            let x = l.ld(sm, i);
                            l.acc(cd, bix(ld, i), x);
                            Ok(())
                        })
                    })?;
                }
            }
            adj::UNARY_RULE => self.unary_rule(oi, o)?,
            adj::BINARY_RULE => self.binary_rule(oi, o)?,
            adj::TERNARY_RULE => {
                need(8)?;
                let top = (o.aux & 0xFFFF) as u16;
                if top != TERNARY_FMA && top != TERNARY_LOG_MIX {
                    return bad(oi, o, "unknown ternary op");
                }
                let neg_product = o.aux & RULE_NEG_PRODUCT != 0;
                let neg_addend = o.aux & RULE_NEG_ADDEND != 0;
                let (a, b, c) = (self.m.input(o, 3), self.m.input(o, 4), self.m.input(o, 5));
                let seed = self.m.input(o, 7);
                let n = self.len(seed);
                self.bcast(oi, o, &[a, b, c], n)?;
                let (la, lb, lc) = (self.len(a), self.len(b), self.len(c));
                let mut cells = [None; 3];
                for (k, cell) in cells.iter_mut().enumerate() {
                    if (o.aux >> (16 + k)) & 1 != 0 {
                        let d = self.m.input(o, k);
                        self.bcast(oi, o, &[d], n)?;
                        *cell = Some(self.cell(oi, o, d)?);
                    }
                }
                let (am, bm, sm) = (self.vm(a), self.vm(b), self.vm(seed));
                let (cm, ym) = (self.vm(c), self.vm(self.m.input(o, 6)));
                self.each(n, &mut |l, i| {
                    let t = l.ld(sm, i);
                    let (ia, ib) = (bix(la, i), bix(lb, i));
                    if top == TERNARY_LOG_MIX {
                        // log_mix_rule through special_pullback on
                        // {ca, cb, cc} (0 for an inactive operand).
                        let ic = bix(lc, i);
                        let slot = l.tmp_slot();
                        let zero = l.fconst(0.0);
                        for (k, at) in [ia, ib, ic].into_iter().enumerate() {
                            let x = match cells[k] {
                                Some(cl) if !ow => l.ld(cl, at),
                                _ => zero,
                            };
                            l.b.ins().stack_store(PTR, x, slot, 8 * k as i32);
                        }
                        let adjp = l.b.ins().stack_addr(PTR, slot, 0);
                        let av = l.ld(am, ia);
                        let bv = l.ld(bm, ib);
                        let cv = l.ld(cm, ic);
                        let yv = l.ld(ym, i);
                        let f = l.fn_ptr(fns::SPECIAL_PULLBACK);
                        let id = l.b.ins().iconst(I32, SPECIAL_LOG_MIX);
                        l.b.ins().call_indirect(
                            l.sigs.special_pb,
                            f,
                            &[id, av, bv, cv, yv, t, adjp],
                        );
                        for (k, at) in [ia, ib, ic].into_iter().enumerate() {
                            if let Some(cl) = cells[k] {
                                let x = l.b.ins().stack_load(PTR, F64, slot, 8 * k as i32);
                                l.st(cl, at, x);
                            }
                        }
                        return Ok(());
                    }
                    // A contracted -(a * b) + c or a * b - c negates the
                    // terms; c + (-x) rounds like c - x.
                    if let Some(ca) = cells[0] {
                        let bv = l.ld(bm, ib);
                        let mut x = l.b.ins().fmul(t, bv);
                        if neg_product {
                            x = l.b.ins().fneg(x);
                        }
                        l.put_adj(ow, ca, ia, x);
                    }
                    if let Some(cb) = cells[1] {
                        let av = l.ld(am, ia);
                        let mut x = l.b.ins().fmul(t, av);
                        if neg_product {
                            x = l.b.ins().fneg(x);
                        }
                        l.put_adj(ow, cb, ib, x);
                    }
                    if let Some(cc) = cells[2] {
                        let x = if neg_addend { l.b.ins().fneg(t) } else { t };
                        l.put_adj(ow, cc, bix(lc, i), x);
                    }
                    Ok(())
                })?;
            }
            adj::DOT_RULE => {
                // dot_pullback into each active side's cell at its run; the
                // Fwd checked both runs. `plan` pins the cells and values.
                need(7)?;
                let n = o.aux as i64;
                let tm = self.vm(self.m.input(o, 6));
                let t = self.ld(tm, Ix::C(0));
                for (bit, dst, start, other, other_start) in [(1u8, 0, 3, 4, 5), (2u8, 1, 5, 2, 3)]
                {
                    if o.law & bit == 0 {
                        continue;
                    }
                    let dst = self.m.input(o, dst);
                    let sm = self.vm(self.m.input(o, start));
                    let sv = self.ld(sm, Ix::C(0));
                    let s0 = self.as_i64(sv);
                    let om = self.vm(self.m.input(o, other_start));
                    let ov = self.ld(om, Ix::C(0));
                    let s1 = self.as_i64(ov);
                    let c = self.cell(oi, o, dst)?;
                    let folded = self.fold_comp(c).is_some();
                    let cp = if folded {
                        self.fold_buffer(n)?
                    } else {
                        let cp = self.cell_ptr(oi, o, dst)?;
                        let sh = self.b.ins().ishl_imm_s(s0, 3);
                        self.b.ins().iadd(cp, sh)
                    };
                    let xp = self.run_ptr(self.m.input(o, other), s1);
                    let f = self.fn_ptr(fns::DOT_PULLBACK);
                    let nv = self.iconst(n);
                    self.b
                        .ins()
                        .call_indirect(self.sigs.dot_pb, f, &[cp, xp, nv, t]);
                    if folded {
                        self.fold_from(cp, c, Some(s0), n)?;
                    }
                }
            }
            s => return bad(oi, o, format!("unknown adjoint mode {s}")),
        }
        Ok(())
    }

    fn unary_rule(&mut self, oi: u32, o: &Op) -> Result<(), Fail> {
        if o.n_in < 4 {
            return bad(oi, o, "UnaryRule needs (dst, x, y, seed)");
        }
        let (dst, x, y, seed) = (
            self.m.input(o, 0),
            self.m.input(o, 1),
            self.m.input(o, 2),
            self.m.input(o, 3),
        );
        // UnaryOp in bits 0..15, a table row's graph opcode in 16..31.
        let code = o.aux;
        let op_ = code & 0xFFFF;
        if op_ >= un::COUNT as u32 {
            return bad(oi, o, format!("unknown unary op {op_}"));
        }
        let op_ = op_ as u16;
        match op_ {
            un::FLOOR | un::CEIL | un::TRUNC | un::ROUND | un::INEG | un::NOT | un::IABS => {
                return Ok(())
            }
            _ => {}
        }
        // The interpreter's unary_pullback for the rules that are Stan Math
        // functions (digamma, logistic_slope, log1m's rule) or graph table
        // rows (Inv, Expm1, Erf, Erfc, Atan, Asin, Acos and Table), whose
        // arithmetic groups differently from the textbook form.
        let via_runtime = matches!(
            op_,
            un::LGAMMA
                | un::DIGAMMA
                | un::LOG1P_EXP
                | un::INV_LOGIT
                | un::LOG1M
                | un::TABLE
                | un::INV
                | un::EXPM1
                | un::ERF
                | un::ERFC
                | un::ATAN
                | un::ASIN
                | un::ACOS
        );
        let n = self.len(seed);
        for v in [dst, x, y] {
            if self.len(v) < n {
                return bad(oi, o, "operand shorter than the seed");
            }
        }
        let c = self.cell(oi, o, dst)?;
        let (xm, ym, sm) = (self.vm(x), self.vm(y), self.vm(seed));
        let ow = (o.flags & OP_FLAG_ADJ_OVERWRITE) != 0;
        // Vectorized block pullback for `LOG1P_EXP` (slope = inv_logit(x)) and
        // `LGAMMA` (slope = digamma(x)) on uncompensated `n >= 4` vectors:
        // computes 64 slopes per C++ call into stack scratch and accumulates
        // `c[i] = (ow ? 0 : c[i]) + seed[i] * slope[i]` in `F64X2` pairs.
        let block_slope_fid = match op_ {
            un::LOG1P_EXP => Some(fns::BLOCK_INV_LOGIT),
            un::LGAMMA => Some(fns::BLOCK_DIGAMMA),
            _ => None,
        };
        if n >= 4
            && n <= i32::MAX as i64
            && self.fold_comp(c).is_none()
            && !self.mem_has_promoted(xm, n)
            && !self.mem_has_promoted(sm, n)
            && !self.mem_has_promoted(c, n)
        {
            if let Some(fid) = block_slope_fid {
                let (xp, xd) = self.addr(xm, Ix::C(0));
                let x_base = if xd == 0 {
                    xp
                } else {
                    self.b.ins().iadd_imm_s(xp, xd as i64)
                };
                let (sp, sd) = self.addr(sm, Ix::C(0));
                let s_base = if sd == 0 {
                    sp
                } else {
                    self.b.ins().iadd_imm_s(sp, sd as i64)
                };
                let (cp, cd) = self.addr(c, Ix::C(0));
                let c_base = if cd == 0 {
                    cp
                } else {
                    self.b.ins().iadd_imm_s(cp, cd as i64)
                };
                let slope_slot = self.b.create_sized_stack_slot(StackSlotData::new(
                    StackSlotKind::ExplicitSlot,
                    512,
                    4,
                ));
                let slope_ptr = self.b.ins().stack_addr(PTR, slope_slot, 0);
                let f = self.fn_ptr(fid);

                let emit_accum_chunk = |l: &mut Self,
                                        base_bytes: Value,
                                        chunk: i64|
                 -> Result<(), Fail> {
                    let x_p = l.b.ins().iadd(x_base, base_bytes);
                    let s_p = l.b.ins().iadd(s_base, base_bytes);
                    let c_p = l.b.ins().iadd(c_base, base_bytes);
                    let nb = l.b.ins().iconst(I32, chunk);
                    l.b.ins()
                        .call_indirect(l.sigs.block_un, f, &[x_p, slope_ptr, nb]);
                    let pairs_bytes = (chunk & !1) * 8;
                    if pairs_bytes > 0 {
                        let lim = l.iconst(pairs_bytes);
                        l.step_loop(lim, 16, &mut |l, boff| {
                            let Ix::D(boff) = boff else { unreachable!() };
                            let sp_i = l.b.ins().iadd(s_p, boff);
                            let sl_i = l.b.ins().iadd(slope_ptr, boff);
                            let cp_i = l.b.ins().iadd(c_p, boff);
                            let sv = l.b.ins().load(F64X2, mem().with_aligned(false), sp_i, 0);
                            let slv = l.b.ins().load(F64X2, mem().with_aligned(true), sl_i, 0);
                            let d = l.b.ins().fmul(sv, slv);
                            let out = if ow {
                                d
                            } else {
                                let cur = l.b.ins().load(F64X2, mem().with_aligned(false), cp_i, 0);
                                l.b.ins().fadd(cur, d)
                            };
                            l.b.ins().store(mem().with_aligned(false), out, cp_i, 0);
                            Ok(())
                        })?;
                    }
                    if (chunk & 1) != 0 {
                        let last = (chunk - 1) * 8;
                        let sv =
                            l.b.ins()
                                .load(F64, mem().with_aligned(false), s_p, last as i32);
                        let slv =
                            l.b.ins()
                                .load(F64, mem().with_aligned(true), slope_ptr, last as i32);
                        let d = l.b.ins().fmul(sv, slv);
                        let out = if ow {
                            d
                        } else {
                            let cur =
                                l.b.ins()
                                    .load(F64, mem().with_aligned(false), c_p, last as i32);
                            l.b.ins().fadd(cur, d)
                        };
                        l.b.ins()
                            .store(mem().with_aligned(false), out, c_p, last as i32);
                    }
                    Ok(())
                };

                let full_bytes = (n / 64) * 512;
                if full_bytes > 0 {
                    let lim = self.iconst(full_bytes);
                    self.step_loop(lim, 512, &mut |l, boff| {
                        let Ix::D(boff) = boff else { unreachable!() };
                        emit_accum_chunk(l, boff, 64)
                    })?;
                }
                let rem = n % 64;
                if rem > 0 {
                    let rem_off = self.iconst(full_bytes);
                    emit_accum_chunk(self, rem_off, rem)?;
                }
                return Ok(());
            }
        }
        // kTwoOverSqrtPi (1.12837916709551257390) rounds to this double.
        const TWO_OVER_SQRT_PI: f64 = std::f64::consts::FRAC_2_SQRT_PI;
        self.each(n, &mut |l, i| {
            let t = l.ld(sm, i);
            let xv = l.ld(xm, i);
            if via_runtime {
                let yv = l.ld(ym, i);
                let cur = if ow { l.fconst(0.0) } else { l.ld(c, i) };
                let f = l.fn_ptr(fns::UNARY_PULLBACK);
                let k = l.b.ins().iconst(I32, code as i64);
                let call =
                    l.b.ins()
                        .call_indirect(l.sigs.unary_pb, f, &[k, xv, yv, t, cur]);
                let next = l.b.inst_results(call)[0];
                l.st(c, i, next);
                return Ok(());
            }
            match op_ {
                un::NEG => l.put_adj_neg(ow, c, i, t),
                un::EXP => {
                    let yv = l.ld(ym, i);
                    let v = l.b.ins().fmul(t, yv);
                    l.put_adj(ow, c, i, v);
                }
                un::LOG => {
                    let v = l.b.ins().fdiv(t, xv);
                    l.put_adj(ow, c, i, v);
                }
                un::LOG1P => {
                    let one = l.fconst(1.0);
                    let d = l.b.ins().fadd(one, xv);
                    let v = l.b.ins().fdiv(t, d);
                    l.put_adj(ow, c, i, v);
                }
                un::EXPM1 => {
                    let yv = l.ld(ym, i);
                    let one = l.fconst(1.0);
                    let d = l.b.ins().fadd(yv, one);
                    let v = l.b.ins().fmul(t, d);
                    l.put_adj(ow, c, i, v);
                }
                un::SIN => {
                    let cs = l.call_un(fns::COS, xv);
                    let v = l.b.ins().fmul(t, cs);
                    l.put_adj(ow, c, i, v);
                }
                un::COS => {
                    let s = l.call_un(fns::SIN, xv);
                    let ns = l.b.ins().fneg(s);
                    let v = l.b.ins().fmul(t, ns);
                    l.put_adj(ow, c, i, v);
                }
                un::TAN => {
                    let yv = l.ld(ym, i);
                    let yy = l.b.ins().fmul(yv, yv);
                    let one = l.fconst(1.0);
                    let d = l.b.ins().fadd(one, yy);
                    let v = l.b.ins().fmul(t, d);
                    l.put_adj(ow, c, i, v);
                }
                un::SQRT => {
                    let yv = l.ld(ym, i);
                    let nz = l.nonzero(yv);
                    if ow {
                        let nz_b = l.b.create_block();
                        let z_b = l.b.create_block();
                        let done = l.b.create_block();
                        l.b.set_cold_block(z_b);
                        l.b.ins().brif(nz, nz_b, &[], z_b, &[]);
                        l.b.switch_to_block(nz_b);
                        let two = l.fconst(2.0);
                        let d = l.b.ins().fmul(two, yv);
                        let v = l.b.ins().fdiv(t, d);
                        l.st(c, i, v);
                        l.b.ins().jump(done, &[]);
                        l.b.switch_to_block(z_b);
                        let z = l.fconst(0.0);
                        l.st(c, i, z);
                        l.b.ins().jump(done, &[]);
                        l.b.switch_to_block(done);
                    } else {
                        l.cold_if(nz, false, |l| {
                            let two = l.fconst(2.0);
                            let d = l.b.ins().fmul(two, yv);
                            let v = l.b.ins().fdiv(t, d);
                            l.acc(c, i, v);
                            Ok(())
                        })?;
                    }
                }
                un::SQUARE => {
                    let two = l.fconst(2.0);
                    let t2 = l.b.ins().fmul(t, two);
                    let v = l.b.ins().fmul(t2, xv);
                    l.put_adj(ow, c, i, v);
                }
                un::FABS => {
                    // fabs_rule: NaN poisons the cell; zero drops the seed.
                    let nan = l.is_nan(xv);
                    let z = l.fconst(0.0);
                    let pos = l.b.ins().fcmp(FloatCC::GreaterThan, xv, z);
                    let neg = l.b.ins().fcmp(FloatCC::LessThan, xv, z);
                    let cur = if ow { z } else { l.ld(c, i) };
                    let plus = if ow { t } else { l.b.ins().fadd(cur, t) };
                    let minus = if ow {
                        l.b.ins().fneg(t)
                    } else {
                        l.b.ins().fsub(cur, t)
                    };
                    let qnan = l.fconst(f64::from_bits(0x7FF8_0000_0000_0000));
                    let r = l.b.ins().select(neg, minus, cur);
                    let r = l.b.ins().select(pos, plus, r);
                    let r = l.b.ins().select(nan, qnan, r);
                    l.st(c, i, r);
                }
                un::TANH => {
                    let ch = l.call_un(fns::COSH, xv);
                    let d = l.b.ins().fmul(ch, ch);
                    let v = l.b.ins().fdiv(t, d);
                    l.put_adj(ow, c, i, v);
                }
                un::SINH => {
                    let ch = l.call_un(fns::COSH, xv);
                    let v = l.b.ins().fmul(t, ch);
                    l.put_adj(ow, c, i, v);
                }
                un::COSH => {
                    let sh = l.call_un(fns::SINH, xv);
                    let v = l.b.ins().fmul(t, sh);
                    l.put_adj(ow, c, i, v);
                }
                un::ATAN => {
                    let xx = l.b.ins().fmul(xv, xv);
                    let one = l.fconst(1.0);
                    let d = l.b.ins().fadd(one, xx);
                    let v = l.b.ins().fdiv(t, d);
                    l.put_adj(ow, c, i, v);
                }
                un::ASIN | un::ACOS => {
                    let xx = l.b.ins().fmul(xv, xv);
                    let one = l.fconst(1.0);
                    let d = l.b.ins().fsub(one, xx);
                    let s = l.b.ins().sqrt(d);
                    let s = if op_ == un::ACOS {
                        l.b.ins().fneg(s)
                    } else {
                        s
                    };
                    let v = l.b.ins().fdiv(t, s);
                    l.put_adj(ow, c, i, v);
                }
                un::ERF | un::ERFC => {
                    let k = if op_ == un::ERF {
                        TWO_OVER_SQRT_PI
                    } else {
                        -TWO_OVER_SQRT_PI
                    };
                    let kc = l.fconst(k);
                    let tk = l.b.ins().fmul(t, kc);
                    let xx = l.b.ins().fmul(xv, xv);
                    let nxx = l.b.ins().fneg(xx);
                    let e = l.call_un(fns::EXP, nxx);
                    let v = l.b.ins().fmul(tk, e);
                    l.put_adj(ow, c, i, v);
                }
                un::INV => {
                    let nt = l.b.ins().fneg(t);
                    let xx = l.b.ins().fmul(xv, xv);
                    let v = l.b.ins().fdiv(nt, xx);
                    l.put_adj(ow, c, i, v);
                }
                un::LOGIT => {
                    let xx = l.b.ins().fmul(xv, xv);
                    let d = l.b.ins().fsub(xv, xx);
                    let v = l.b.ins().fdiv(t, d);
                    l.put_adj(ow, c, i, v);
                }
                _ => {}
            }
            Ok(())
        })
    }

    fn binary_rule(&mut self, oi: u32, o: &Op) -> Result<(), Fail> {
        if o.n_in < 6 {
            return bad(oi, o, "BinaryRule needs (dst_a, dst_b, a, b, y, seed)");
        }
        let (da, db, a, b, y, seed) = (
            self.m.input(o, 0),
            self.m.input(o, 1),
            self.m.input(o, 2),
            self.m.input(o, 3),
            self.m.input(o, 4),
            self.m.input(o, 5),
        );
        let act_a = (o.aux >> 16) & 1 != 0;
        let act_b = (o.aux >> 17) & 1 != 0;
        let bop = (o.aux & 0xFFFF) as u16;
        if bop >= bin::COUNT {
            return bad(oi, o, format!("unknown binary op {bop}"));
        }
        let via_runtime = matches!(
            bop,
            bin::LOG_SUM_EXP | bin::LOG_DIFF_EXP | bin::MULTIPLY_LOG | bin::LBETA
        );
        if !via_runtime
            && !matches!(
                bop,
                bin::ADD
                    | bin::SUB
                    | bin::MUL
                    | bin::DIV
                    | bin::POW
                    | bin::FMAX
                    | bin::FMIN
                    | bin::ATAN2
                    | bin::HYPOT
            )
        {
            return Ok(()); // integer and logical ops have no pullback
        }
        let n = self.len(seed);
        self.bcast(oi, o, &[a, b], n)?;
        if self.len(y) < n {
            return bad(oi, o, "result shorter than the seed");
        }
        let (la, lb) = (self.len(a), self.len(b));
        let ca = if act_a {
            if self.len(da) < la {
                return bad(oi, o, "cell shorter than its operand");
            }
            Some(self.cell(oi, o, da)?)
        } else {
            None
        };
        let cb = if act_b {
            if self.len(db) < lb {
                return bad(oi, o, "cell shorter than its operand");
            }
            Some(self.cell(oi, o, db)?)
        } else {
            None
        };
        let law = o.law;
        let ow = (o.flags & OP_FLAG_ADJ_OVERWRITE) != 0;
        let (am, bm, ym, sm) = (self.vm(a), self.vm(b), self.vm(y), self.vm(seed));
        // A broadcast operand's cell takes an addition on every trip.
        let clear = |c: Mem, other: Option<Mem>, lo: i64| {
            other.is_none_or(|d| (d.sp, d.off) == (c.sp, c.off) || Self::apart(c, 1, d, lo))
        };
        let held: Vec<Mem> = if ow {
            Vec::new()
        } else {
            [(ca, la, cb, lb), (cb, lb, ca, la)]
                .iter()
                .filter_map(|&(c, l, d, ld)| c.filter(|&c| l == 1 && clear(c, d, ld)))
                .collect()
        };
        self.each_holding(n, &held, &mut |l, i| {
            let (ia, ib) = (bix(la, i), bix(lb, i));
            let av = l.ld(am, ia);
            let bv = l.ld(bm, ib);
            let t = l.ld(sm, i);
            if via_runtime {
                // binary_pullback on {ra, rb}; an inactive side's sink is
                // dropped, and no rule reads one side's adjoint for the other.
                let slot = l.tmp_slot();
                let zero = l.fconst(0.0);
                let ra = match ca {
                    Some(c) if !ow => l.ld(c, ia),
                    _ => zero,
                };
                let rb = match cb {
                    Some(c) if !ow => l.ld(c, ib),
                    _ => zero,
                };
                l.b.ins().stack_store(PTR, ra, slot, 0);
                l.b.ins().stack_store(PTR, rb, slot, 8);
                let adjp = l.b.ins().stack_addr(PTR, slot, 0);
                let yv = l.ld(ym, i);
                let f = l.fn_ptr(fns::BINARY_PULLBACK);
                let k = l.b.ins().iconst(I32, bop as i64);
                let lw = l.b.ins().iconst(I32, law as i64);
                l.b.ins()
                    .call_indirect(l.sigs.binary_pb, f, &[k, lw, av, bv, yv, t, adjp]);
                if let Some(c) = ca {
                    let x = l.b.ins().stack_load(PTR, F64, slot, 0);
                    l.st(c, ia, x);
                }
                if let Some(c) = cb {
                    let x = l.b.ins().stack_load(PTR, F64, slot, 8);
                    l.st(c, ib, x);
                }
                return Ok(());
            }
            // `ra += x` for an inactive side writes a local sink: skip it.
            let add_a = |l: &mut Self, x: Value| {
                if let Some(c) = ca {
                    l.put_adj(ow, c, ia, x);
                }
            };
            let add_b = |l: &mut Self, x: Value| {
                if let Some(c) = cb {
                    l.put_adj(ow, c, ib, x);
                }
            };
            match bop {
                bin::ADD => {
                    add_a(l, t);
                    add_b(l, t);
                }
                bin::SUB => {
                    add_a(l, t);
                    if let Some(c) = cb {
                        l.put_adj_neg(ow, c, ib, t);
                    }
                }
                bin::MUL => {
                    let x = l.b.ins().fmul(t, bv);
                    add_a(l, x);
                    let x = l.b.ins().fmul(t, av);
                    add_b(l, x);
                }
                bin::DIV => {
                    let (pa, pb) = if law == DIV_SAFE_GROUPING {
                        // div_partials: da = u / b; db = -out * da, or
                        // -out * u where out = 0 (u / b may overflow).
                        let yv = l.ld(ym, i);
                        let ret = l.b.ins().fdiv(t, bv);
                        let ny = l.b.ins().fneg(yv);
                        let z = l.fconst(0.0);
                        let is0 = l.b.ins().fcmp(FloatCC::Equal, yv, z);
                        let f = l.b.ins().select(is0, t, ret);
                        (ret, l.b.ins().fmul(ny, f))
                    } else {
                        // div_partials_replay. Only the grouping that it
                        // returns is computed: the other costs a division.
                        let da_ = l.b.ins().fdiv(t, bv);
                        let b2 = l.b.ins().fmul(bv, bv);
                        let ab2 = l.b.ins().fabs(b2);
                        let inf = l.fconst(f64::INFINITY);
                        let fin = l.b.ins().fcmp(FloatCC::LessThan, ab2, inf);
                        let z = l.fconst(0.0);
                        let nz = l.b.ins().fcmp(FloatCC::NotEqual, b2, z);
                        let ok = l.b.ins().band(fin, nz);
                        let (usual, other) = (l.b.create_block(), l.b.create_block());
                        let join = l.b.create_block();
                        let pb = l.b.append_block_param(join, F64);
                        l.b.set_cold_block(other);
                        l.b.ins().brif(ok, usual, &[], other, &[]);
                        l.b.switch_to_block(usual);
                        let ua = l.b.ins().fmul(t, av);
                        let nua = l.b.ins().fneg(ua);
                        let p1 = l.b.ins().fdiv(nua, b2);
                        l.b.ins().jump(join, &[p1.into()]);
                        l.b.switch_to_block(other);
                        let nub = l.b.ins().fneg(da_);
                        let ab = l.b.ins().fdiv(av, bv);
                        let p2 = l.b.ins().fmul(nub, ab);
                        l.b.ins().jump(join, &[p2.into()]);
                        l.b.switch_to_block(join);
                        (da_, pb)
                    };
                    add_a(l, pa);
                    add_b(l, pb);
                }
                bin::POW => l.pow_rule(law, ow, t, av, bv, ym, i, ca, ia, cb, ib),
                bin::FMAX | bin::FMIN => {
                    let maximum = bop == bin::FMAX;
                    // extremum_rule: which operand is a var comes from law.
                    let a_var = law == 0 || law & 1 != 0;
                    let b_var = law == 0 || law & 2 != 0;
                    let an = l.is_nan(av);
                    let bn = l.is_nan(bv);
                    let both = l.b.ins().band(an, bn);
                    let cc = match (maximum, a_var && !b_var) {
                        (true, true) => FloatCC::GreaterThanOrEqual,
                        (true, false) => FloatCC::GreaterThan,
                        (false, true) => FloatCC::LessThanOrEqual,
                        (false, false) => FloatCC::LessThan,
                    };
                    let cmp = l.b.ins().fcmp(cc, av, bv);
                    // a wins: y is NaN, or (x not NaN and the comparison).
                    let not_an = l.b.ins().bxor_imm_u(an, 1);
                    let by_cmp = l.b.ins().band(not_an, cmp);
                    let a_wins = l.b.ins().bor(bn, by_cmp);
                    let nan_b = l.b.create_block();
                    let route = l.b.create_block();
                    let wa = l.b.create_block();
                    let wb = l.b.create_block();
                    let done = l.b.create_block();
                    l.b.ins().brif(both, nan_b, &[], route, &[]);
                    l.b.switch_to_block(nan_b);
                    let qnan = l.fconst(f64::from_bits(0x7FF8_0000_0000_0000));
                    if a_var {
                        if let Some(c) = ca {
                            l.st(c, ia, qnan);
                        }
                    }
                    if b_var {
                        if let Some(c) = cb {
                            l.st(c, ib, qnan);
                        }
                    }
                    l.b.ins().jump(done, &[]);
                    l.b.switch_to_block(route);
                    l.b.ins().brif(a_wins, wa, &[], wb, &[]);
                    l.b.switch_to_block(wa);
                    if a_var {
                        add_a(l, t);
                    }
                    l.b.ins().jump(done, &[]);
                    l.b.switch_to_block(wb);
                    if b_var {
                        add_b(l, t);
                    }
                    l.b.ins().jump(done, &[]);
                    l.b.switch_to_block(done);
                }
                bin::ATAN2 => {
                    let aa = l.b.ins().fmul(av, av);
                    let bb = l.b.ins().fmul(bv, bv);
                    let d = l.b.ins().fadd(aa, bb);
                    let tb = l.b.ins().fmul(t, bv);
                    let x = l.b.ins().fdiv(tb, d);
                    add_a(l, x);
                    let nt = l.b.ins().fneg(t);
                    let ta = l.b.ins().fmul(nt, av);
                    let x = l.b.ins().fdiv(ta, d);
                    add_b(l, x);
                }
                _ => {
                    // Hypot.
                    let yv = l.ld(ym, i);
                    let ta = l.b.ins().fmul(t, av);
                    let x = l.b.ins().fdiv(ta, yv);
                    add_a(l, x);
                    let tb = l.b.ins().fmul(t, bv);
                    let x = l.b.ins().fdiv(tb, yv);
                    add_b(l, x);
                }
            }
            Ok(())
        })
    }

    /// pow_rule(law, t, a, b, y): a zero base takes pow_zero_base_partial
    /// and leaves b alone.
    #[allow(clippy::too_many_arguments)]
    fn pow_rule(
        &mut self,
        law: u8,
        ow: bool,
        t: Value,
        av: Value,
        bv: Value,
        ym: Mem,
        i: Ix,
        ca: Option<Mem>,
        ia: Ix,
        cb: Option<Mem>,
        ib: Ix,
    ) {
        let z = self.fconst(0.0);
        let zero_base = self.b.ins().fcmp(FloatCC::Equal, av, z);
        let zb = self.b.create_block();
        let nzb = self.b.create_block();
        let done = self.b.create_block();
        self.b.ins().brif(zero_base, zb, &[], nzb, &[]);

        self.b.switch_to_block(zb);
        if let Some(c) = ca {
            let p = if law == 0 {
                // kPowZeroBaseGuarded
                self.fconst(0.0)
            } else {
                let base2 = self.b.ins().fmul(av, av);
                let nt = self.b.ins().fneg(t);
                let m1 = self.b.ins().fdiv(nt, base2);
                let m2 = if law == 2 {
                    self.fconst(f64::from_bits(0x7FF8_0000_0000_0000))
                } else {
                    let two = self.fconst(-2.0);
                    let num = self.b.ins().fmul(two, t);
                    let b3 = self.b.ins().fmul(base2, av);
                    self.b.ins().fdiv(num, b3)
                };
                let half = self.fconst(-0.5);
                let num = self.b.ins().fmul(half, t);
                let sq = self.b.ins().sqrt(av);
                let den = self.b.ins().fmul(av, sq);
                let mh = self.b.ins().fdiv(num, den);
                let mut r = self.fconst(0.0);
                for (e, v) in [(-0.5, mh), (-2.0, m2), (-1.0, m1), (1.0, t)] {
                    let ec = self.fconst(e);
                    let is = self.b.ins().fcmp(FloatCC::Equal, bv, ec);
                    r = self.b.ins().select(is, v, r);
                }
                r
            };
            self.put_adj(ow, c, ia, p);
        }
        if ow {
            if let Some(c) = cb {
                self.st(c, ib, z);
            }
        }
        self.b.ins().jump(done, &[]);

        self.b.switch_to_block(nzb);
        let yv = self.ld(ym, i);
        let m = self.b.ins().fmul(t, yv);
        if let Some(c) = ca {
            let inf = self.fconst(f64::INFINITY);
            let one = self.fconst(1.0);
            let dbl_min = self.fconst(f64::MIN_POSITIVE);
            let y_abs = self.b.ins().fabs(yv);
            let y_sub = self.b.ins().fcmp(FloatCC::LessThan, y_abs, dbl_min);
            let a_pos = self.b.ins().fcmp(FloatCC::GreaterThan, av, z);
            let a_lt1 = self.b.ins().fcmp(FloatCC::LessThan, av, one);
            let b_abs = self.b.ins().fabs(bv);
            let b_fin = self.b.ins().fcmp(FloatCC::LessThan, b_abs, inf);
            let u0 = self.b.ins().band(y_sub, a_pos);
            let u1 = self.b.ins().band(a_lt1, b_fin);
            let underflow = self.b.ins().band(u0, u1);
            let uf_blk = self.b.create_block();
            let norm_blk = self.b.create_block();
            let ca_done = self.b.create_block();
            self.b.ins().brif(underflow, uf_blk, &[], norm_blk, &[]);

            self.b.switch_to_block(uf_blk);
            let bm1 = self.b.ins().fsub(bv, one);
            let p = self.call_bin(fns::POW, av, bm1);
            let bp = self.b.ins().fmul(bv, p);
            let bp_abs = self.b.ins().fabs(bp);
            let bp_fin = self.b.ins().fcmp(FloatCC::LessThan, bp_abs, inf);
            let t_bp = self.b.ins().fmul(t, bp);
            let tp = self.b.ins().fmul(t, p);
            let tp_b = self.b.ins().fmul(tp, bv);
            let x_uf = self.b.ins().select(bp_fin, t_bp, tp_b);
            self.put_adj(ow, c, ia, x_uf);
            self.b.ins().jump(ca_done, &[]);

            self.b.switch_to_block(norm_blk);
            let mb = self.b.ins().fmul(m, bv);
            let x = self.b.ins().fdiv(mb, av);
            self.put_adj(ow, c, ia, x);
            self.b.ins().jump(ca_done, &[]);

            self.b.switch_to_block(ca_done);
        }
        if let Some(c) = cb {
            let lg = self.call_un(fns::LOG, av);
            let x = self.b.ins().fmul(m, lg);
            self.put_adj(ow, c, ib, x);
        }
        self.b.ins().jump(done, &[]);
        self.b.switch_to_block(done);
    }

    // ---- 64-lane SIMD FOR_BLOCK lowering ------------------------------------

    /// Horizontal plain `fadd` reduction of 4 `F64X2` accumulators into a
    /// scalar `F64` chunk sum. Matches `chunk_reduce_64_plain` in
    /// `runtime/src/stanlir_interp.cpp` bit-for-bit.
    fn combine_plain_4x2(&mut self, s0: Value, s1: Value, s2: Value, s3: Value) -> Value {
        let s01 = self.b.ins().fadd(s0, s1);
        let s23 = self.b.ins().fadd(s2, s3);
        let vcs = self.b.ins().fadd(s01, s23);
        let sl0 = self.b.ins().extractlane(vcs, 0);
        let sl1 = self.b.ins().extractlane(vcs, 1);
        self.b.ins().fadd(sl0, sl1)
    }

    /// Folds a 64-lane chunk sum `cs` into outer `(dst, dst_comp)` via one
    /// outer Knuth `two_sum`, returning `(ns, ne, is_finite)` where `is_finite`
    /// (`I8`) is 1 iff both `ns = dst + cs` and `ne = dst_comp + two_sum_error(...)`
    /// are finite. Matches `try_combine_chunk_comp` in
    /// `runtime/src/stanlir_interp.cpp` bit-for-bit.
    fn fold_comp_chunk(&mut self, dst: Value, dst_comp: Value, cs: Value) -> (Value, Value, Value) {
        let ns = self.b.ins().fadd(dst, cs);
        let bb = self.b.ins().fsub(ns, dst);
        let a = self.b.ins().fsub(ns, bb);
        let e1 = self.b.ins().fsub(dst, a);
        let e2 = self.b.ins().fsub(cs, bb);
        let err = self.b.ins().fadd(e1, e2);
        let d_err = self.b.ins().fadd(dst_comp, err);
        let inf = self.fconst(f64::INFINITY);
        let ans = self.b.ins().fabs(ns);
        let fin_s = self.b.ins().fcmp(FloatCC::LessThan, ans, inf);
        let ane = self.b.ins().fabs(d_err);
        let fin_e = self.b.ins().fcmp(FloatCC::LessThan, ane, inf);
        let fin = self.b.ins().band(fin_s, fin_e);
        let ne = self.b.ins().select(fin, d_err, dst_comp);
        (ns, ne, fin)
    }

    /// Combines a 64-lane chunk sum `cs` into an uncompensated scalar
    /// destination via plain `fadd`, returning `(ns, is_finite)` where
    /// `is_finite` (`I8`) is 1 iff `ns = dst + cs` is finite. Matches
    /// `try_combine_chunk_plain` in `runtime/src/stanlir_interp.cpp` bit-for-bit.
    fn fold_plain_chunk(&mut self, dst: Value, cs: Value) -> (Value, Value) {
        let ns = self.b.ins().fadd(dst, cs);
        let inf = self.fconst(f64::INFINITY);
        let ans = self.b.ins().fabs(ns);
        let fin = self.b.ins().fcmp(FloatCC::LessThan, ans, inf);
        (ns, fin)
    }

    /// Canonical 64-lane 4xF64X2 plain `fadd` reduction over a 512-byte aligned
    /// stack tile or broadcast `F64X2` scalar, returning the scalar `chunk_sum`.
    /// Matches `chunk_reduce_64_plain` in `runtime/src/stanlir_interp.cpp`
    /// bit-for-bit. Any intermediate overflow/Inf/NaN propagates through pure
    /// `fadd` into `chunk_sum` and triggers the cold sequential fallback.
    fn chunk_reduce_64_plain_src(&mut self, src: BlockVecSrc) -> Value {
        let nz = self.fconst(-0.0);
        let vnz = self.b.ins().splat(F64X2, nz);
        match src {
            BlockVecSrc::Ptr(ptr) => {
                let m = mem().with_aligned(true);
                let (mut s0, mut s1, mut s2, mut s3) = (vnz, vnz, vnz, vnz);
                for step in 0..8i32 {
                    let off = step * 64;
                    let v0 = self.b.ins().load(F64X2, m, ptr, off);
                    let v1 = self.b.ins().load(F64X2, m, ptr, off + 16);
                    let v2 = self.b.ins().load(F64X2, m, ptr, off + 32);
                    let v3 = self.b.ins().load(F64X2, m, ptr, off + 48);
                    s0 = self.b.ins().fadd(s0, v0);
                    s1 = self.b.ins().fadd(s1, v1);
                    s2 = self.b.ins().fadd(s2, v2);
                    s3 = self.b.ins().fadd(s3, v3);
                }
                self.combine_plain_4x2(s0, s1, s2, s3)
            }
            BlockVecSrc::Splat(v) => {
                let mut s0 = vnz;
                for _ in 0..8 {
                    s0 = self.b.ins().fadd(s0, v);
                }
                self.combine_plain_4x2(s0, s0, s0, s0)
            }
        }
    }

    /// Lowers a `FOR_BLOCK` loop as 64-lane SoA `F64X2` blocks plus a scalar
    /// epilogue for the trailing `trip % 64` lanes, returning `Ok(true)` if
    /// lowered or `Ok(false)` to fall back to the scalar loop path.
    #[allow(clippy::too_many_arguments)]
    fn try_lower_for_block(
        &mut self,
        _oi: u32,
        o: &Op,
        body: u32,
        iv_val: u32,
        lo: Value,
        trip: Value,
        lr: (i64, i64),
        hr: (i64, i64),
        iv_range: (i64, i64),
    ) -> Result<bool, Fail> {
        let Some(plan) = self.analyze_block_simd(body, iv_val) else {
            return Ok(false);
        };
        let chunk_reduce = (o.law & FOR_CHUNK_REDUCE) != 0;
        if !plan.has_block_callout
            && !plan.has_indirect_extract
            && !plan.has_check_index
            && !plan.has_indirect_adj_index
            && !(plan.has_adj_index && plan.has_in_body_throw)
        {
            if lr.0 == lr.1 && hr.0 == hr.1 {
                let static_trip = hr.0 as i128 - lr.0 as i128 + 1;
                if static_trip < 4 {
                    return Ok(false);
                }
                if static_trip < 64 {
                    return self
                        .lower_for_block_reg_fused_small(body, iv_val, lo, trip, iv_range, &plan);
                }
            }
            if !chunk_reduce {
                return self
                    .lower_for_block_reg_fused_small(body, iv_val, lo, trip, iv_range, &plan);
            }
            return self.lower_for_block_reg_fused(body, iv_val, lo, trip, iv_range, &plan);
        }
        let is_body_const = |v: u32| -> bool {
            self.m.regions[self.f.body as usize].ops.iter().any(|&oi| {
                let def = &self.m.ops[oi as usize];
                def.kind == op::CONST && def.n_out == 1 && self.m.output(def, 0) == v
            })
        };
        let block_n: i64 = if lr.0 == lr.1
            && hr.0 == hr.1
            && is_body_const(self.m.input(o, 0))
            && is_body_const(self.m.input(o, 1))
        {
            let static_trip = hr.0 as i128 - lr.0 as i128 + 1;
            if static_trip < 4 {
                return Ok(false);
            }
            if static_trip > UNROLL_TRIPS && static_trip < 64 {
                (static_trip as i64) & !3
            } else {
                64
            }
        } else {
            64
        };
        let block_bytes = block_n * 8;
        let chunk_reduce = chunk_reduce && block_n == 64;
        if plan.uses_adj {
            self.uses_adj = true;
        }
        self.kill_written(&[body]);

        let ops = self.m.regions[body as usize].ops.clone();
        let (stages, live_tiles) = self.plan_block_simd_stages(&ops, iv_val, &plan);

        // Allocate 64-lane aligned stack slots (512 bytes, 16-byte aligned)
        // ONLY for SSA values live across a stage boundary / TargetAdd / barrier.
        let mut val_slots: HashMap<u32, cranelift_codegen::ir::StackSlot> = HashMap::default();
        let alloc_tile = |b: &mut FunctionBuilder<'_>| {
            b.create_sized_stack_slot(StackSlotData::new(StackSlotKind::ExplicitSlot, 512, 4))
        };
        for &v in &plan.val_tiles {
            if live_tiles.contains(&v) {
                val_slots.insert(v, alloc_tile(&mut self.b));
            }
        }
        let mut cell_slots: HashMap<i64, cranelift_codegen::ir::StackSlot> = HashMap::default();
        for &off in &plan.cell_tiles {
            cell_slots.insert(off, alloc_tile(&mut self.b));
        }
        let mut shadow_slots: Vec<cranelift_codegen::ir::StackSlot> =
            Vec::with_capacity(plan.shadow_writes.len());
        let mut shadow_any_taken: Vec<Option<Variable>> =
            Vec::with_capacity(plan.shadow_writes.len());
        let mut shadow_mask_slots: Vec<Option<cranelift_codegen::ir::StackSlot>> =
            Vec::with_capacity(plan.shadow_writes.len());
        for sw in &plan.shadow_writes {
            shadow_slots.push(alloc_tile(&mut self.b));
            let needs_mask = self.m.ops[sw.op_idx as usize].sub == adj::SELECT_ROUTE;
            shadow_any_taken.push(needs_mask.then(|| self.b.declare_var(types::I64X2)));
            shadow_mask_slots.push(needs_mask.then(|| alloc_tile(&mut self.b)));
        }
        let scratch_a = alloc_tile(&mut self.b);
        let scratch_b = alloc_tile(&mut self.b);

        // Track done/rem across 64-lane blocks.
        let done_var = self.b.declare_var(I64);
        let rem_var = self.b.declare_var(I64);
        let zero_i = self.iconst(0);
        self.b.def_var(done_var, zero_i);
        self.b.def_var(rem_var, trip);

        let head = self.b.create_block();
        let blk_body = self.b.create_block();
        let blk_next = self.b.create_block();
        let cold_replay = self.b.create_block();
        let tail_check = self.b.create_block();
        let tail_blk = self.b.create_block();
        let after = self.b.create_block();
        self.b.set_cold_block(cold_replay);

        // Match the interpreter's exec_block_for i32 IV range gate so wrapped
        // i32 affine index arithmetic cannot saturate on out-of-i32 bounds.
        let i32_min = self.iconst(i32::MIN as i64);
        let i32_max = self.iconst(i32::MAX as i64);
        let lo_ge = self
            .b
            .ins()
            .icmp(IntCC::SignedGreaterThanOrEqual, lo, i32_min);
        let lo_le = self.b.ins().icmp(IntCC::SignedLessThanOrEqual, lo, i32_max);
        let lo_ok = self.b.ins().band(lo_ge, lo_le);
        let range_chk = self.b.create_block();
        self.b.ins().brif(lo_ok, range_chk, &[], tail_check, &[]);
        self.b.switch_to_block(range_chk);
        let max_trip = self.b.ins().isub(i32_max, lo);
        let max_trip = self.b.ins().iadd_imm_s(max_trip, 1);
        let hi_ok = self
            .b
            .ins()
            .icmp(IntCC::SignedLessThanOrEqual, trip, max_trip);
        self.b.ins().brif(hi_ok, head, &[], tail_check, &[]);

        // Loop header: while rem >= block_n
        self.b.switch_to_block(head);
        let cur_rem = self.b.use_var(rem_var);
        let c_bn = self.iconst(block_n);
        let have_block = self
            .b
            .ins()
            .icmp(IntCC::SignedGreaterThanOrEqual, cur_rem, c_bn);
        self.b
            .ins()
            .brif(have_block, blk_body, &[], tail_check, &[]);

        // block_n-lane block body.
        self.b.switch_to_block(blk_body);
        let cur_done = self.b.use_var(done_var);
        let base_iv = self.b.ins().iadd(lo, cur_done);

        // Hoist bounds checks for all contiguous affine Extract and outer
        // AdjAccum::Index ops at block start before any writes.
        for &(base_v, off, wrapped) in &plan.contig_checks {
            let blen = self.len(base_v);
            if blen < block_n {
                self.b.ins().jump(cold_replay, &[]);
                let dead = self.b.create_block();
                self.b.switch_to_block(dead);
            } else {
                let first = self.affine_first(base_iv, off, wrapped);
                let max_first = self.iconst(blen - block_n);
                let bad = self
                    .b
                    .ins()
                    .icmp(IntCC::UnsignedGreaterThan, first, max_first);
                let ok = self.b.create_block();
                self.b.ins().brif(bad, cold_replay, &[], ok, &[]);
                self.b.switch_to_block(ok);
            }
        }

        // Fill IV tile if needed by non-affine ops.
        if let Some(&iv_slot) = val_slots.get(&iv_val) {
            let iv_ptr = self.b.ins().stack_addr(PTR, iv_slot, 0);
            let base_f = self.i_to_f(base_iv);
            let vbase = self.b.ins().splat(F64X2, base_f);
            let f0 = self.fconst(0.0);
            let f1 = self.fconst(1.0);
            let step01 = self.b.ins().splat(F64X2, f0);
            let step01 = self.b.ins().insertlane(step01, f1, 1);
            let f2 = self.fconst(2.0);
            let v2 = self.b.ins().splat(F64X2, f2);
            let cur_v = self.b.declare_var(F64X2);
            let init_v = self.b.ins().fadd(vbase, step01);
            self.b.def_var(cur_v, init_v);
            let nbytes = self.iconst(block_bytes);
            self.step_loop(nbytes, 16, &mut |l, boff| {
                let Ix::D(boff) = boff else { unreachable!() };
                let v = l.b.use_var(cur_v);
                let p = l.b.ins().iadd(iv_ptr, boff);
                l.b.ins().store(mem().with_aligned(true), v, p, 0);
                let next = l.b.ins().fadd(v, v2);
                l.b.def_var(cur_v, next);
                Ok(())
            })?;
        }

        // Zero body-local cell tiles that need initialization, and init
        // outer shadow tiles to -0.0.
        if !shadow_slots.is_empty() {
            let nz = self.fconst(-0.0);
            let vnz = self.b.ins().splat(F64X2, nz);
            let nbytes = self.iconst(block_bytes);
            for &ss in &shadow_slots {
                let sp = self.b.ins().stack_addr(PTR, ss, 0);
                self.step_loop(nbytes, 32, &mut |l, boff| {
                    let Ix::D(boff) = boff else { unreachable!() };
                    let p0 = l.b.ins().iadd(sp, boff);
                    l.b.ins().store(mem().with_aligned(true), vnz, p0, 0);
                    l.b.ins().store(mem().with_aligned(true), vnz, p0, 16);
                    Ok(())
                })?;
            }
        }

        if shadow_any_taken.iter().any(Option::is_some) {
            let iz = self.iconst(0);
            let viz = self.b.ins().splat(types::I64X2, iz);
            for &opt_var in &shadow_any_taken {
                if let Some(v) = opt_var {
                    self.b.def_var(v, viz);
                }
            }
        }

        // Lower each stage (fused register sub-loops and callout/guard barriers) over 64 lanes.
        let mut shadow_idx: HashMap<(u32, u8), usize> = HashMap::default();
        for (idx, sw) in plan.shadow_writes.iter().enumerate() {
            shadow_idx.insert((sw.op_idx, sw.occ), idx);
        }
        self.emit_block_simd_stages(
            &stages,
            &plan,
            &val_slots,
            &cell_slots,
            &shadow_slots,
            &shadow_any_taken,
            &shadow_mask_slots,
            &shadow_idx,
            scratch_a,
            scratch_b,
            base_iv,
            cold_replay,
            block_n,
        )?;

        // Flush TargetAdd terms and outer scalar shadow accumulations:
        // canonical 64-lane compensated chunk reduction when FOR_CHUNK_REDUCE
        // is set (with a cold scalar-order fallback if any combined result is
        // non-finite), otherwise exact scalar trip order with per-lane masking.
        let has_targets = !plan.target_adds.is_empty();
        let has_shadows = !plan.shadow_writes.is_empty();
        if has_targets || has_shadows {
            let lp_at = self.o.lp as i32;
            let comp_at = self.o.lp_comp as i32;
            let any_lp_comp = plan.target_adds.iter().any(|&(_, comp)| comp);

            // Resolve unique shadow destination cells once (canonicalized by
            // adjoint storage offset so aliased ValueIds share one accumulator).
            let mut off_to_idx: HashMap<i64, usize> = HashMap::default();
            let mut dst_cells: Vec<(Mem, Option<Mem>)> = Vec::new();
            for sw in &plan.shadow_writes {
                if let Some(&di) = off_to_idx.get(&sw.adj_off) {
                    if sw.compensated && dst_cells[di].1.is_none() {
                        if let Some(ecm) = self.comp_cell_of(sw.dst) {
                            dst_cells[di].1 = Some(ecm);
                        }
                    }
                } else {
                    let c = self.cell(sw.op_idx, &self.m.ops[sw.op_idx as usize], sw.dst)?;
                    let ec = sw.compensated.then(|| self.comp_cell_of(sw.dst)).flatten();
                    off_to_idx.insert(sw.adj_off, dst_cells.len());
                    dst_cells.push((c, ec));
                }
            }

            let emit_scalar_flush = |l: &mut Self| {
                if has_targets {
                    let lp0 = l.b.ins().load(F64, mem(), l.frame, lp_at);
                    let lp_var = l.b.declare_var(F64);
                    l.b.def_var(lp_var, lp0);
                    let lp_comp_var = any_lp_comp.then(|| {
                        let c0 = l.b.ins().load(F64, mem(), l.frame, comp_at);
                        let v = l.b.declare_var(F64);
                        l.b.def_var(v, c0);
                        v
                    });
                    let srcs: Vec<(BlockVecSrc, bool)> = plan
                        .target_adds
                        .iter()
                        .map(|&(tv, comp)| (l.block_simd_vec_src(tv, &plan, &val_slots), comp))
                        .collect();
                    let l_var = l.b.declare_var(I64);
                    let z0 = l.iconst(0);
                    l.b.def_var(l_var, z0);
                    let th = l.b.create_block();
                    let tb = l.b.create_block();
                    let td = l.b.create_block();
                    l.b.ins().jump(th, &[]);
                    l.b.switch_to_block(th);
                    let l_cur = l.b.use_var(l_var);
                    let c_bn_t = l.iconst(block_n);
                    let l_ok = l.b.ins().icmp(IntCC::SignedLessThan, l_cur, c_bn_t);
                    l.b.ins().brif(l_ok, tb, &[], td, &[]);
                    l.b.switch_to_block(tb);
                    let boff = l.b.ins().ishl_imm_s(l_cur, 3);
                    for &(src, comp) in &srcs {
                        let x = match src {
                            BlockVecSrc::Ptr(p) => {
                                let a = l.b.ins().iadd(p, boff);
                                l.b.ins().load(F64, mem(), a, 0)
                            }
                            BlockVecSrc::Splat(v) => l.b.ins().extractlane(v, 0),
                        };
                        let s = l.b.use_var(lp_var);
                        if comp {
                            let ev = lp_comp_var.unwrap();
                            let e = l.b.use_var(ev);
                            let (ns, ne) = l.two_sum(s, x, e);
                            l.b.def_var(lp_var, ns);
                            l.b.def_var(ev, ne);
                        } else {
                            let ns = l.b.ins().fadd(s, x);
                            l.b.def_var(lp_var, ns);
                        }
                    }
                    let l_next = l.b.ins().iadd_imm_s(l_cur, 1);
                    l.b.def_var(l_var, l_next);
                    l.b.ins().jump(th, &[]);
                    l.b.switch_to_block(td);
                    let lp_fin = l.b.use_var(lp_var);
                    l.b.ins().store(mem(), lp_fin, l.frame, lp_at);
                    if let Some(ev) = lp_comp_var {
                        let c_fin = l.b.use_var(ev);
                        l.b.ins().store(mem(), c_fin, l.frame, comp_at);
                    }
                }
                if has_shadows {
                    let mut dst_vars: Vec<(Variable, Option<Variable>)> =
                        Vec::with_capacity(dst_cells.len());
                    for &(c, ec) in &dst_cells {
                        let sv = l.b.declare_var(F64);
                        let s0 = l.ld(c, Ix::C(0));
                        l.b.def_var(sv, s0);
                        let ev = ec.map(|ecm| {
                            let v = l.b.declare_var(F64);
                            let e0 = l.ld(ecm, Ix::C(0));
                            l.b.def_var(v, e0);
                            v
                        });
                        dst_vars.push((sv, ev));
                    }
                    let l_var = l.b.declare_var(I64);
                    let z0 = l.iconst(0);
                    l.b.def_var(l_var, z0);
                    let sh = l.b.create_block();
                    let sb = l.b.create_block();
                    let sd = l.b.create_block();
                    l.b.ins().jump(sh, &[]);
                    l.b.switch_to_block(sh);
                    let l_cur = l.b.use_var(l_var);
                    let c_bn_s = l.iconst(block_n);
                    let l_ok = l.b.ins().icmp(IntCC::SignedLessThan, l_cur, c_bn_s);
                    l.b.ins().brif(l_ok, sb, &[], sd, &[]);
                    l.b.switch_to_block(sb);
                    let boff = l.b.ins().ishl_imm_s(l_cur, 3);
                    for (k, sw) in plan.shadow_writes.iter().enumerate() {
                        let sp = l.b.ins().stack_addr(PTR, shadow_slots[k], 0);
                        let a = l.b.ins().iadd(sp, boff);
                        let x = l.b.ins().load(F64, mem(), a, 0);
                        let di = off_to_idx[&sw.adj_off];
                        let (sv, ev) = dst_vars[di];
                        let s = l.b.use_var(sv);
                        let (ns, ne_pair) = if sw.compensated {
                            if let Some(ev) = ev {
                                let e = l.b.use_var(ev);
                                let (ns, ne) = l.two_sum(s, x, e);
                                (ns, Some((ev, e, ne)))
                            } else {
                                (l.b.ins().fadd(s, x), None)
                            }
                        } else {
                            (l.b.ins().fadd(s, x), None)
                        };
                        if let Some(mslot) = shadow_mask_slots[k] {
                            let mp = l.b.ins().stack_addr(PTR, mslot, 0);
                            let ma = l.b.ins().iadd(mp, boff);
                            let m_lane = l.b.ins().load(I64, mem(), ma, 0);
                            let taken = l.b.ins().icmp_imm_s(IntCC::NotEqual, m_lane, 0);
                            let fs = l.b.ins().select(taken, ns, s);
                            l.b.def_var(sv, fs);
                            if let Some((ev, e, ne)) = ne_pair {
                                let fe = l.b.ins().select(taken, ne, e);
                                l.b.def_var(ev, fe);
                            }
                        } else {
                            l.b.def_var(sv, ns);
                            if let Some((ev, _, ne)) = ne_pair {
                                l.b.def_var(ev, ne);
                            }
                        }
                    }
                    let l_next = l.b.ins().iadd_imm_s(l_cur, 1);
                    l.b.def_var(l_var, l_next);
                    l.b.ins().jump(sh, &[]);
                    l.b.switch_to_block(sd);
                    for (di, &(c, ec)) in dst_cells.iter().enumerate() {
                        let (sv, ev) = dst_vars[di];
                        let sf = l.b.use_var(sv);
                        l.st(c, Ix::C(0), sf);
                        if let (Some(ecm), Some(ev)) = (ec, ev) {
                            let ef = l.b.use_var(ev);
                            l.st(ecm, Ix::C(0), ef);
                        }
                    }
                }
            };

            if chunk_reduce {
                let one_i8 = self.b.ins().iconst(types::I8, 1);
                let mut all_fin = one_i8;
                let mut lp_tent = if has_targets {
                    Some(self.b.ins().load(F64, mem(), self.frame, lp_at))
                } else {
                    None
                };
                let mut lp_comp_tent = if any_lp_comp {
                    Some(self.b.ins().load(F64, mem(), self.frame, comp_at))
                } else {
                    None
                };
                for &(tv, comp) in &plan.target_adds {
                    let src = self.block_simd_vec_src(tv, &plan, &val_slots);
                    let cs = self.chunk_reduce_64_plain_src(src);
                    let lp_cur = lp_tent.unwrap();
                    if comp {
                        let e_cur = lp_comp_tent.unwrap();
                        let (ns, ne, fin) = self.fold_comp_chunk(lp_cur, e_cur, cs);
                        lp_tent = Some(ns);
                        lp_comp_tent = Some(ne);
                        all_fin = self.b.ins().band(all_fin, fin);
                    } else {
                        let (ns, fin) = self.fold_plain_chunk(lp_cur, cs);
                        lp_tent = Some(ns);
                        all_fin = self.b.ins().band(all_fin, fin);
                    }
                }
                let mut sh_tent: Vec<(Value, Option<Value>)> = dst_cells
                    .iter()
                    .map(|&(c, ec)| {
                        let s0 = self.ld(c, Ix::C(0));
                        let e0 = ec.map(|ecm| self.ld(ecm, Ix::C(0)));
                        (s0, e0)
                    })
                    .collect();
                for (k, sw) in plan.shadow_writes.iter().enumerate() {
                    let sp = self.b.ins().stack_addr(PTR, shadow_slots[k], 0);
                    let di = off_to_idx[&sw.adj_off];
                    let (s, e_opt) = sh_tent[di];
                    let cs = self.chunk_reduce_64_plain_src(BlockVecSrc::Ptr(sp));
                    let (ns, ne_opt, fin) = if sw.compensated {
                        if let Some(e) = e_opt {
                            let (ns, ne, fin) = self.fold_comp_chunk(s, e, cs);
                            (ns, Some(ne), fin)
                        } else {
                            let (ns, fin) = self.fold_plain_chunk(s, cs);
                            (ns, None, fin)
                        }
                    } else {
                        let (ns, fin) = self.fold_plain_chunk(s, cs);
                        (ns, e_opt, fin)
                    };
                    if let Some(any_var) = shadow_any_taken[k] {
                        let av = self.b.use_var(any_var);
                        let lo_m = self.b.ins().extractlane(av, 0);
                        let hi_m = self.b.ins().extractlane(av, 1);
                        let any = self.b.ins().bor(lo_m, hi_m);
                        let taken = self.b.ins().icmp_imm_s(IntCC::NotEqual, any, 0);
                        let fs = self.b.ins().select(taken, ns, s);
                        let fe = match (e_opt, ne_opt) {
                            (Some(e), Some(ne)) => Some(self.b.ins().select(taken, ne, e)),
                            _ => e_opt,
                        };
                        let fin_m = self.b.ins().select(taken, fin, one_i8);
                        all_fin = self.b.ins().band(all_fin, fin_m);
                        sh_tent[di] = (fs, fe);
                    } else {
                        all_fin = self.b.ins().band(all_fin, fin);
                        sh_tent[di] = (ns, ne_opt);
                    }
                }
                let chunk_ok = self.b.create_block();
                let cold_scalar_flush = self.b.create_block();
                self.b.set_cold_block(cold_scalar_flush);
                self.b
                    .ins()
                    .brif(all_fin, chunk_ok, &[], cold_scalar_flush, &[]);
                self.b.switch_to_block(chunk_ok);
                if let Some(lp_fin) = lp_tent {
                    self.b.ins().store(mem(), lp_fin, self.frame, lp_at);
                }
                if let Some(c_fin) = lp_comp_tent {
                    self.b.ins().store(mem(), c_fin, self.frame, comp_at);
                }
                for (di, &(c, ec)) in dst_cells.iter().enumerate() {
                    let (sf, ef_opt) = sh_tent[di];
                    self.st(c, Ix::C(0), sf);
                    if let (Some(ecm), Some(ef)) = (ec, ef_opt) {
                        self.st(ecm, Ix::C(0), ef);
                    }
                }
                self.b.ins().jump(blk_next, &[]);
                self.b.switch_to_block(cold_scalar_flush);
                emit_scalar_flush(self);
                self.b.ins().jump(blk_next, &[]);
            } else {
                emit_scalar_flush(self);
                self.b.ins().jump(blk_next, &[]);
            }
        } else {
            self.b.ins().jump(blk_next, &[]);
        }

        // Cold scalar replay block: re-runs lanes [base_iv, base_iv + block_n) in
        // exact scalar trip order so the first failing lane throws its exact
        // error and leaves exact frame.lp.
        self.b.switch_to_block(cold_replay);
        let replay_base = self.b.use_var(done_var);
        let replay_lo = self.b.ins().iadd(lo, replay_base);
        let c_bn_r = self.iconst(block_n);
        self.counted_loop(c_bn_r, body, &mut |l, t| {
            let i = l.b.ins().iadd(replay_lo, t);
            let fi = l.i_to_f(i);
            l.st_int(iv_val, i, fi, iv_range);
            let _ = l.region(body)?;
            Ok(())
        })?;
        self.b.ins().jump(blk_next, &[]);

        // Advance block counter.
        self.b.switch_to_block(blk_next);
        let d_now = self.b.use_var(done_var);
        let r_now = self.b.use_var(rem_var);
        let d_next = self.b.ins().iadd_imm_s(d_now, block_n);
        let r_next = self.b.ins().iadd_imm_s(r_now, -block_n);
        self.b.def_var(done_var, d_next);
        self.b.def_var(rem_var, r_next);
        self.b.ins().jump(head, &[]);

        // Tail check: if rem > 0 run scalar epilogue; else if done > 0 update
        // iv_val to the final iteration index (lo + done - 1).
        self.b.switch_to_block(tail_check);
        let rem_fin = self.b.use_var(rem_var);
        let zero_t = self.iconst(0);
        let has_tail = self.b.ins().icmp(IntCC::SignedGreaterThan, rem_fin, zero_t);
        let sync_iv = self.b.create_block();
        self.b.ins().brif(has_tail, tail_blk, &[], sync_iv, &[]);

        self.b.switch_to_block(sync_iv);
        let done_s = self.b.use_var(done_var);
        let zero_s = self.iconst(0);
        let did_any = self.b.ins().icmp(IntCC::SignedGreaterThan, done_s, zero_s);
        let do_iv = self.b.create_block();
        self.b.ins().brif(did_any, do_iv, &[], after, &[]);
        self.b.switch_to_block(do_iv);
        let last_i = self.b.ins().iadd(lo, done_s);
        let last_i = self.b.ins().iadd_imm_s(last_i, -1);
        let last_fi = self.i_to_f(last_i);
        self.st_int(iv_val, last_i, last_fi, iv_range);
        self.b.ins().jump(after, &[]);

        // Scalar epilogue for final trip % 64 lanes.
        self.b.switch_to_block(tail_blk);
        let done_t = self.b.use_var(done_var);
        let tail_lo = self.b.ins().iadd(lo, done_t);
        self.counted_loop(rem_fin, body, &mut |l, t| {
            let i = l.b.ins().iadd(tail_lo, t);
            let fi = l.i_to_f(i);
            l.st_int(iv_val, i, fi, iv_range);
            let _ = l.region(body)?;
            Ok(())
        })?;
        self.b.ins().jump(after, &[]);

        self.b.switch_to_block(after);
        Ok(true)
    }

    /// Register-fused 64-lane chunk-pairwise `F64X2` loop for `FOR_BLOCK` bodies
    /// that have no `BLOCK_*` math callouts, no indirect `Extract`, no
    /// `CheckIndex`, and no `AdjAccum::Index` paired with an in-body throw.
    /// Zero 512-byte stack tiles: outer `trip / 64` chunks wrap an inner
    /// 32-iteration `F64X2` loop accumulating into 4 rotating `F64X2` registers
    /// per target/shadow, horizontal-adding once per 64 lanes with 1 `two_sum`
    /// (or `fadd`) per chunk. Matches `chunk_reduce_64` in `stanlir_interp.cpp`
    /// bit-for-bit.
    #[allow(clippy::too_many_arguments)]
    fn lower_for_block_reg_fused(
        &mut self,
        body: u32,
        iv_val: u32,
        lo: Value,
        trip: Value,
        iv_range: (i64, i64),
        plan: &BlockSimdPlan,
    ) -> Result<bool, Fail> {
        if plan.uses_adj {
            self.uses_adj = true;
        }
        self.kill_written(&[body]);

        let range_chk = self.b.create_block();
        let size_chk = self.b.create_block();
        let scalar_full = self.b.create_block();
        let vec_prep = self.b.create_block();
        let chunk_head = self.b.create_block();
        let chunk_body = self.b.create_block();
        let inner_head = self.b.create_block();
        let inner_body = self.b.create_block();
        let chunk_commit = self.b.create_block();
        let cold_replay = self.b.create_block();
        let chunk_next = self.b.create_block();
        let chunk_done = self.b.create_block();
        let tail_blk = self.b.create_block();
        let sync_iv = self.b.create_block();
        let after = self.b.create_block();
        self.b.set_cold_block(scalar_full);
        self.b.set_cold_block(cold_replay);

        // Match stanlir_interp.cpp exec_block_for's i32 IV range + trip >= 64 gate.
        let i32_min = self.iconst(i32::MIN as i64);
        let i32_max = self.iconst(i32::MAX as i64);
        let lo_ge = self
            .b
            .ins()
            .icmp(IntCC::SignedGreaterThanOrEqual, lo, i32_min);
        let lo_le = self.b.ins().icmp(IntCC::SignedLessThanOrEqual, lo, i32_max);
        let lo_ok = self.b.ins().band(lo_ge, lo_le);
        self.b.ins().brif(lo_ok, range_chk, &[], scalar_full, &[]);

        self.b.switch_to_block(range_chk);
        let max_trip = self.b.ins().isub(i32_max, lo);
        let max_trip = self.b.ins().iadd_imm_s(max_trip, 1);
        let hi_ok = self
            .b
            .ins()
            .icmp(IntCC::SignedLessThanOrEqual, trip, max_trip);
        self.b.ins().brif(hi_ok, size_chk, &[], scalar_full, &[]);

        self.b.switch_to_block(size_chk);
        let c64_init = self.iconst(64);
        let has_chunk0 = self
            .b
            .ins()
            .icmp(IntCC::SignedGreaterThanOrEqual, trip, c64_init);
        self.b
            .ins()
            .brif(has_chunk0, vec_prep, &[], scalar_full, &[]);

        // Scalar fallback for trip < 64 or out-of-i32 bounds.
        self.b.switch_to_block(scalar_full);
        self.counted_loop(trip, body, &mut |l, t| {
            let i = l.b.ins().iadd(lo, t);
            let fi = l.i_to_f(i);
            l.st_int(iv_val, i, fi, iv_range);
            let _ = l.region(body)?;
            Ok(())
        })?;
        self.b.ins().jump(after, &[]);

        // Prepare outer register-held accumulators and hoisted splats.
        self.b.switch_to_block(vec_prep);
        let lp_at = self.o.lp as i32;
        let comp_at = self.o.lp_comp as i32;
        let has_lp = !plan.target_adds.is_empty();
        let lp_any_comp = plan.target_adds.iter().any(|&(_, c)| c);
        let lp_var = self.b.declare_var(F64);
        let lp_comp_var = self.b.declare_var(F64);
        let fzero = self.fconst(0.0);
        let vzero = self.b.ins().splat(F64X2, fzero);
        let fnz = self.fconst(-0.0);
        let vnz = self.b.ins().splat(F64X2, fnz);
        let zero_i = self.iconst(0);
        let viz = self.b.ins().splat(types::I64X2, zero_i);
        if has_lp {
            let lp0 = self.b.ins().load(F64, mem(), self.frame, lp_at);
            self.b.def_var(lp_var, lp0);
            if lp_any_comp {
                let c0 = self.b.ins().load(F64, mem(), self.frame, comp_at);
                self.b.def_var(lp_comp_var, c0);
            }
        }

        // Unique outer scalar shadows keyed by canonical adjoint storage offset.
        let mut sh_off_idx: HashMap<i64, usize> = HashMap::default();
        let mut sh_info: Vec<(Mem, Option<Mem>, Variable, Option<Variable>)> = Vec::new();
        for sw in &plan.shadow_writes {
            if let Some(&si) = sh_off_idx.get(&sw.adj_off) {
                if sw.compensated && sh_info[si].1.is_none() {
                    if let Some(ecm) = self.comp_cell_of(sw.dst) {
                        let v = self.b.declare_var(F64);
                        let e0 = self.ld(ecm, Ix::C(0));
                        self.b.def_var(v, e0);
                        sh_info[si].1 = Some(ecm);
                        sh_info[si].3 = Some(v);
                    }
                }
            } else {
                let c = self.cell(sw.op_idx, &self.m.ops[sw.op_idx as usize], sw.dst)?;
                let ec = sw.compensated.then(|| self.comp_cell_of(sw.dst)).flatten();
                let sv = self.b.declare_var(F64);
                let s0 = self.ld(c, Ix::C(0));
                self.b.def_var(sv, s0);
                let ev = ec.map(|ecm| {
                    let v = self.b.declare_var(F64);
                    let e0 = self.ld(ecm, Ix::C(0));
                    self.b.def_var(v, e0);
                    v
                });
                sh_off_idx.insert(sw.adj_off, sh_info.len());
                sh_info.push((c, ec, sv, ev));
            }
        }
        // Map (op_idx, occ) -> (shadow_writes index k, compensated) so each op
        // gets its own 4xF64X2 chunk accumulator matching stanlir_interp.cpp.
        let mut op_to_sh: HashMap<(u32, u8), (usize, bool)> = HashMap::default();
        for (k, sw) in plan.shadow_writes.iter().enumerate() {
            op_to_sh.insert((sw.op_idx, sw.occ), (k, sw.compensated));
        }

        // Pre-compute base pointers at `lo` for contiguous Extract / AdjAccum::Index.
        let ops = self.m.regions[body as usize].ops.clone();
        let mut extract_bases: HashMap<u32, Value> = HashMap::default();
        let mut index_bases: HashMap<u32, Value> = HashMap::default();
        for &oi in &ops {
            let o = self.m.ops[oi as usize];
            if o.kind == op::EXTRACT {
                let base = self.m.input(&o, 0);
                let idx = self.m.input(&o, 1);
                let (off, wrapped) = plan.affine_iv[&idx];
                let first = self.affine_first(lo, off, wrapped);
                let bm = self.vm(base);
                let (p, d) = self.addr(bm, Ix::D(first));
                let bp = if d == 0 {
                    p
                } else {
                    self.b.ins().iadd_imm_s(p, d as i64)
                };
                extract_bases.insert(oi, bp);
            } else if o.kind == op::ADJ_ACCUM && o.sub == adj::INDEX {
                let dst = self.m.input(&o, 0);
                let idx = self.m.input(&o, 2);
                let (off, wrapped) = plan.affine_iv[&idx];
                let first = self.affine_first(lo, off, wrapped);
                let c = self.cell(oi, &o, dst)?;
                let (p, d) = self.addr(c, Ix::D(first));
                let bp = if d == 0 {
                    p
                } else {
                    self.b.ins().iadd_imm_s(p, d as i64)
                };
                index_bases.insert(oi, bp);
            }
        }

        let lp_adj_x2 = if plan.uses_adj {
            let s = self
                .b
                .ins()
                .load(F64, mem(), self.frame, self.o.lp_adj as i32);
            Some(self.b.ins().splat(F64X2, s))
        } else {
            None
        };
        let one_v = self.fconst(1.0);
        let one_x2 = self.b.ins().splat(F64X2, one_v);
        let two_v = self.fconst(2.0);
        let two_x2 = self.b.ins().splat(F64X2, two_v);
        let inf_v = self.fconst(f64::INFINITY);
        let inf_x2 = self.b.ins().splat(F64X2, inf_v);
        let step01 = self.b.ins().insertlane(vzero, one_v, 1);

        // Chunk-local 4xF64X2 plain fadd rotating accumulators for ALL
        // target/shadow reductions, matching chunk_reduce_64_plain in
        // stanlir_interp.cpp bit-for-bit.
        let t_accs: Vec<[Variable; 4]> = (0..plan.target_adds.len())
            .map(|_| {
                [
                    self.b.declare_var(F64X2),
                    self.b.declare_var(F64X2),
                    self.b.declare_var(F64X2),
                    self.b.declare_var(F64X2),
                ]
            })
            .collect();
        let sh_use_comp: Vec<bool> = plan
            .shadow_writes
            .iter()
            .map(|sw| sw.compensated && sh_info[sh_off_idx[&sw.adj_off]].3.is_some())
            .collect();
        let sh_accs: Vec<[Variable; 4]> = (0..plan.shadow_writes.len())
            .map(|_| {
                [
                    self.b.declare_var(F64X2),
                    self.b.declare_var(F64X2),
                    self.b.declare_var(F64X2),
                    self.b.declare_var(F64X2),
                ]
            })
            .collect();
        let sh_any: Vec<Option<Variable>> = plan
            .shadow_writes
            .iter()
            .map(|sw| {
                (self.m.ops[sw.op_idx as usize].sub == adj::SELECT_ROUTE)
                    .then(|| self.b.declare_var(types::I64X2))
            })
            .collect();

        let done_var = self.b.declare_var(I64);
        let rem_var = self.b.declare_var(I64);
        let inner_bo_var = self.b.declare_var(I64);
        let inner_end_var = self.b.declare_var(I64);
        let iv_x2_var = self.b.declare_var(F64X2);
        self.b.def_var(done_var, zero_i);
        self.b.def_var(rem_var, trip);
        self.b.ins().jump(chunk_head, &[]);

        // Outer 64-lane chunk loop: while rem >= 64.
        self.b.switch_to_block(chunk_head);
        let cur_rem = self.b.use_var(rem_var);
        let c64 = self.iconst(64);
        let have_chunk = self
            .b
            .ins()
            .icmp(IntCC::SignedGreaterThanOrEqual, cur_rem, c64);
        self.b
            .ins()
            .brif(have_chunk, chunk_body, &[], chunk_done, &[]);

        self.b.switch_to_block(chunk_body);
        let cur_done = self.b.use_var(done_var);
        let base_iv = self.b.ins().iadd(lo, cur_done);

        // Per-chunk contiguous bounds checks (matches SoA / interpreter).
        for &(base_v, off, wrapped) in &plan.contig_checks {
            let blen = self.len(base_v);
            if blen < 64 {
                self.b.ins().jump(cold_replay, &[]);
                let dead = self.b.create_block();
                self.b.switch_to_block(dead);
            } else {
                let first = self.affine_first(base_iv, off, wrapped);
                let max_first = self.iconst(blen - 64);
                let bad = self
                    .b
                    .ins()
                    .icmp(IntCC::UnsignedGreaterThan, first, max_first);
                let ok = self.b.create_block();
                self.b.ins().brif(bad, cold_replay, &[], ok, &[]);
                self.b.switch_to_block(ok);
            }
        }

        let batch_reject = !plan.reject_ifs.is_empty()
            && !plan.has_adj_index
            && plan.target_adds.is_empty()
            && plan.shadow_writes.is_empty();
        let rej_accs: Option<[Variable; 4]> = batch_reject.then(|| {
            [
                self.b.declare_var(types::I64X2),
                self.b.declare_var(types::I64X2),
                self.b.declare_var(types::I64X2),
                self.b.declare_var(types::I64X2),
            ]
        });

        // Reset chunk accumulators to -0.0 (exact IEEE-754 additive identity).
        for acc in &t_accs {
            for &v in acc {
                self.b.def_var(v, vnz);
            }
        }
        for acc in &sh_accs {
            for &v in acc {
                self.b.def_var(v, vnz);
            }
        }
        for &opt_a in &sh_any {
            if let Some(a) = opt_a {
                self.b.def_var(a, viz);
            }
        }
        if let Some(racc) = rej_accs {
            for v in racc {
                self.b.def_var(v, viz);
            }
        }

        let start_bo = self.b.ins().ishl_imm_s(cur_done, 3);
        let end_bo = self.b.ins().iadd_imm_s(start_bo, 512);
        self.b.def_var(inner_bo_var, start_bo);
        self.b.def_var(inner_end_var, end_bo);
        let base_f = self.i_to_f(base_iv);
        let vbase = self.b.ins().splat(F64X2, base_f);
        let iv0 = self.b.ins().fadd(vbase, step01);
        self.b.def_var(iv_x2_var, iv0);
        self.b.ins().jump(inner_head, &[]);

        // Filter out pure ops whose outputs are only read inside cold Reject
        // arms (e.g. `idx = i + 1` in stdlib check loops); cold_replay re-runs
        // the full scalar body on failure.
        let mut live_hot: HashSet<u32> = HashSet::default();
        for &oi in ops.iter().rev() {
            let o = &self.m.ops[oi as usize];
            let always_live = matches!(
                o.kind,
                op::TARGET_ADD | op::ADJ_ACCUM | op::ADJ_ZERO | op::IF | op::YIELD
            ) || (o.kind == op::CAST && o.sub == CAST_TO_I32);
            let is_live = always_live
                || (0..o.n_out as usize).any(|k| live_hot.contains(&self.m.output(o, k)));
            if !is_live {
                continue;
            }
            for k in 0..o.n_in as usize {
                live_hot.insert(self.m.input(o, k));
            }
            if o.kind == op::IF && o.n_out > 0 {
                for r_idx in 0..2 {
                    let r = self.m.region_of(o, r_idx);
                    for &roi in &self.m.regions[r as usize].ops {
                        let ro = &self.m.ops[roi as usize];
                        for k in 0..ro.n_in as usize {
                            live_hot.insert(self.m.input(ro, k));
                        }
                    }
                }
            }
        }
        let hot_ops: Vec<u32> = ops
            .iter()
            .copied()
            .filter(|&oi| {
                let o = &self.m.ops[oi as usize];
                matches!(
                    o.kind,
                    op::TARGET_ADD | op::ADJ_ACCUM | op::ADJ_ZERO | op::IF | op::YIELD
                ) || (o.kind == op::CAST && o.sub == CAST_TO_I32)
                    || (0..o.n_out as usize).any(|k| live_hot.contains(&self.m.output(o, k)))
            })
            .collect();
        let unroll4 = hot_ops.len() <= 32 && (plan.reject_ifs.is_empty() || batch_reject);

        // Inner F64X2 loop (64 lanes: 8x4 pairs when unroll4, else 32x1 pair).
        self.b.switch_to_block(inner_head);
        let cur_bo = self.b.use_var(inner_bo_var);
        let cur_end = self.b.use_var(inner_end_var);
        let cont = self.b.ins().icmp(IntCC::SignedLessThan, cur_bo, cur_end);
        self.b.ins().brif(cont, inner_body, &[], chunk_commit, &[]);

        self.b.switch_to_block(inner_body);
        let cur_iv_x2 = self.b.use_var(iv_x2_var);
        let mut outer_splats: HashMap<u32, Value> = HashMap::default();
        if unroll4 {
            let mut iv_lane = cur_iv_x2;
            for lp in 0..4usize {
                let bo_lp = if lp == 0 {
                    cur_bo
                } else {
                    self.b.ins().iadd_imm_s(cur_bo, (lp * 16) as i64)
                };
                let mut rvals: HashMap<u32, Value> = HashMap::default();
                let mut rcells: HashMap<i64, Value> = HashMap::default();
                rvals.insert(iv_val, iv_lane);
                let mut iter_targets: Vec<(Value, bool)> = Vec::new();
                let mut iter_shadows: Vec<(usize, bool, Value, Option<Value>)> = Vec::new();
                self.emit_reg_fused_ops(
                    &hot_ops,
                    plan,
                    bo_lp,
                    &extract_bases,
                    &index_bases,
                    &op_to_sh,
                    &mut rvals,
                    &mut rcells,
                    &mut outer_splats,
                    &mut iter_targets,
                    &mut iter_shadows,
                    lp_adj_x2,
                    vzero,
                    one_x2,
                    two_x2,
                    inf_x2,
                    cold_replay,
                    rej_accs.map(|a| a[lp]),
                )?;
                for (idx, &(v, _comp)) in iter_targets.iter().enumerate() {
                    let a = self.b.use_var(t_accs[idx][lp]);
                    let ns = self.b.ins().fadd(a, v);
                    self.b.def_var(t_accs[idx][lp], ns);
                }
                for &(k, _comp, v, opt_mask) in &iter_shadows {
                    let a = self.b.use_var(sh_accs[k][lp]);
                    let ns = self.b.ins().fadd(a, v);
                    self.b.def_var(sh_accs[k][lp], ns);
                    if let (Some(mask_v), Some(any_v)) = (opt_mask, sh_any[k]) {
                        let ca = self.b.use_var(any_v);
                        let na = self.b.ins().bor(ca, mask_v);
                        self.b.def_var(any_v, na);
                    }
                }
                iv_lane = self.b.ins().fadd(iv_lane, two_x2);
            }
            let next_bo = self.b.ins().iadd_imm_s(cur_bo, 64);
            self.b.def_var(inner_bo_var, next_bo);
            self.b.def_var(iv_x2_var, iv_lane);
            self.b.ins().jump(inner_head, &[]);
        } else {
            let mut rvals: HashMap<u32, Value> = HashMap::default();
            let mut rcells: HashMap<i64, Value> = HashMap::default();
            rvals.insert(iv_val, cur_iv_x2);

            let mut iter_targets: Vec<(Value, bool)> = Vec::new();
            let mut iter_shadows: Vec<(usize, bool, Value, Option<Value>)> = Vec::new();

            self.emit_reg_fused_ops(
                &hot_ops,
                plan,
                cur_bo,
                &extract_bases,
                &index_bases,
                &op_to_sh,
                &mut rvals,
                &mut rcells,
                &mut outer_splats,
                &mut iter_targets,
                &mut iter_shadows,
                lp_adj_x2,
                vzero,
                one_x2,
                two_x2,
                inf_x2,
                cold_replay,
                rej_accs.map(|a| a[0]),
            )?;

            // Rotate 4xF64X2 plain fadd chunk accumulators for TargetAdds and ShadowWrites.
            for (idx, &(v, _comp)) in iter_targets.iter().enumerate() {
                let acc = t_accs[idx];
                let a0 = self.b.use_var(acc[0]);
                let a1 = self.b.use_var(acc[1]);
                let a2 = self.b.use_var(acc[2]);
                let a3 = self.b.use_var(acc[3]);
                let ns = self.b.ins().fadd(a0, v);
                self.b.def_var(acc[0], a1);
                self.b.def_var(acc[1], a2);
                self.b.def_var(acc[2], a3);
                self.b.def_var(acc[3], ns);
            }
            for &(k, _comp, v, opt_mask) in &iter_shadows {
                let acc = sh_accs[k];
                let a0 = self.b.use_var(acc[0]);
                let a1 = self.b.use_var(acc[1]);
                let a2 = self.b.use_var(acc[2]);
                let a3 = self.b.use_var(acc[3]);
                let ns = self.b.ins().fadd(a0, v);
                self.b.def_var(acc[0], a1);
                self.b.def_var(acc[1], a2);
                self.b.def_var(acc[2], a3);
                self.b.def_var(acc[3], ns);
                if let (Some(mask_v), Some(any_v)) = (opt_mask, sh_any[k]) {
                    let ca = self.b.use_var(any_v);
                    let na = self.b.ins().bor(ca, mask_v);
                    self.b.def_var(any_v, na);
                }
            }

            let next_bo = self.b.ins().iadd_imm_s(cur_bo, 16);
            let next_iv = self.b.ins().fadd(cur_iv_x2, two_x2);
            self.b.def_var(inner_bo_var, next_bo);
            self.b.def_var(iv_x2_var, next_iv);
            self.b.ins().jump(inner_head, &[]);
        }

        // Commit this 64-lane chunk via canonical plain 4xF64X2 tree + one
        // outer two_sum (when kCompensated), falling back to exact scalar
        // replay if any combined reduction is non-finite (matches
        // try_chunk_reduce_block in stanlir_interp.cpp).
        self.b.switch_to_block(chunk_commit);
        if let Some(racc) = rej_accs {
            let r0 = self.b.use_var(racc[0]);
            let r1 = self.b.use_var(racc[1]);
            let r2 = self.b.use_var(racc[2]);
            let r3 = self.b.use_var(racc[3]);
            let r01 = self.b.ins().bor(r0, r1);
            let r23 = self.b.ins().bor(r2, r3);
            let r_all = self.b.ins().bor(r01, r23);
            let lo_m = self.b.ins().extractlane(r_all, 0);
            let hi_m = self.b.ins().extractlane(r_all, 1);
            let any = self.b.ins().bor(lo_m, hi_m);
            let failed = self.b.ins().icmp_imm_s(IntCC::NotEqual, any, 0);
            let ok = self.b.create_block();
            self.b.ins().brif(failed, cold_replay, &[], ok, &[]);
            self.b.switch_to_block(ok);
        }
        let one_i8 = self.b.ins().iconst(types::I8, 1);
        let mut all_fin = one_i8;
        let mut lp_tent = has_lp.then(|| self.b.use_var(lp_var));
        let mut lp_comp_tent = lp_any_comp.then(|| self.b.use_var(lp_comp_var));
        for (idx, &(_tv, comp)) in plan.target_adds.iter().enumerate() {
            let acc = t_accs[idx];
            let s0 = self.b.use_var(acc[0]);
            let s1 = self.b.use_var(acc[1]);
            let s2 = self.b.use_var(acc[2]);
            let s3 = self.b.use_var(acc[3]);
            let cs = self.combine_plain_4x2(s0, s1, s2, s3);
            let s = lp_tent.unwrap();
            if comp {
                let e = lp_comp_tent.unwrap();
                let (ns, ne, fin) = self.fold_comp_chunk(s, e, cs);
                lp_tent = Some(ns);
                lp_comp_tent = Some(ne);
                all_fin = self.b.ins().band(all_fin, fin);
            } else {
                let (ns, fin) = self.fold_plain_chunk(s, cs);
                lp_tent = Some(ns);
                all_fin = self.b.ins().band(all_fin, fin);
            }
        }
        let mut sh_tent: Vec<(Value, Option<Value>)> = sh_info
            .iter()
            .map(|&(_, _, sv, ev)| (self.b.use_var(sv), ev.map(|v| self.b.use_var(v))))
            .collect();
        for (k, sw) in plan.shadow_writes.iter().enumerate() {
            let acc = sh_accs[k];
            let s0 = self.b.use_var(acc[0]);
            let s1 = self.b.use_var(acc[1]);
            let s2 = self.b.use_var(acc[2]);
            let s3 = self.b.use_var(acc[3]);
            let cs = self.combine_plain_4x2(s0, s1, s2, s3);
            let di = sh_off_idx[&sw.adj_off];
            let (s, e_opt) = sh_tent[di];
            let (ns, ne_opt, fin) = if sh_use_comp[k] {
                let e = e_opt.unwrap();
                let (ns, ne, fin) = self.fold_comp_chunk(s, e, cs);
                (ns, Some(ne), fin)
            } else {
                let (ns, fin) = self.fold_plain_chunk(s, cs);
                (ns, e_opt, fin)
            };
            if let Some(any_v) = sh_any[k] {
                let av = self.b.use_var(any_v);
                let lo_m = self.b.ins().extractlane(av, 0);
                let hi_m = self.b.ins().extractlane(av, 1);
                let any = self.b.ins().bor(lo_m, hi_m);
                let taken = self.b.ins().icmp_imm_s(IntCC::NotEqual, any, 0);
                let fs = self.b.ins().select(taken, ns, s);
                let fe = match (e_opt, ne_opt) {
                    (Some(e), Some(ne)) => Some(self.b.ins().select(taken, ne, e)),
                    _ => e_opt,
                };
                let fin_m = self.b.ins().select(taken, fin, one_i8);
                all_fin = self.b.ins().band(all_fin, fin_m);
                sh_tent[di] = (fs, fe);
            } else {
                all_fin = self.b.ins().band(all_fin, fin);
                sh_tent[di] = (ns, ne_opt);
            }
        }
        let commit_ok = self.b.create_block();
        let cold_overflow_replay = if plan.has_adj_index {
            let b = self.b.create_block();
            self.b.set_cold_block(b);
            Some(b)
        } else {
            None
        };
        let overflow_target = cold_overflow_replay.unwrap_or(cold_replay);
        self.b
            .ins()
            .brif(all_fin, commit_ok, &[], overflow_target, &[]);
        self.b.switch_to_block(commit_ok);
        if let Some(lp_n) = lp_tent {
            self.b.def_var(lp_var, lp_n);
        }
        if let Some(c_n) = lp_comp_tent {
            self.b.def_var(lp_comp_var, c_n);
        }
        for (di, &(_, _, sv, ev)) in sh_info.iter().enumerate() {
            let (sf, ef_opt) = sh_tent[di];
            self.b.def_var(sv, sf);
            if let (Some(ev), Some(ef)) = (ev, ef_opt) {
                self.b.def_var(ev, ef);
            }
        }
        self.b.ins().jump(chunk_next, &[]);

        // Cold overflow replay when AdjAccum::Index already ran in inner_body:
        // flush pre-chunk outer accumulators, replay 64 trips skipping
        // AdjAccum::Index, and reload outer accumulators.
        if let Some(ov_blk) = cold_overflow_replay {
            self.b.switch_to_block(ov_blk);
            if has_lp {
                let lp_f = self.b.use_var(lp_var);
                self.b.ins().store(mem(), lp_f, self.frame, lp_at);
                if lp_any_comp {
                    let cf = self.b.use_var(lp_comp_var);
                    self.b.ins().store(mem(), cf, self.frame, comp_at);
                }
            }
            for &(c, ec, sv, ev) in &sh_info {
                let sf = self.b.use_var(sv);
                self.st(c, Ix::C(0), sf);
                if let (Some(ecm), Some(ev)) = (ec, ev) {
                    let ef = self.b.use_var(ev);
                    self.st(ecm, Ix::C(0), ef);
                }
            }
            let replay_done = self.b.use_var(done_var);
            let replay_lo = self.b.ins().iadd(lo, replay_done);
            let c64_r = self.iconst(64);
            let prev_skip = self.skip_adj_index;
            self.skip_adj_index = true;
            let res = self.counted_loop(c64_r, body, &mut |l, t| {
                let i = l.b.ins().iadd(replay_lo, t);
                let fi = l.i_to_f(i);
                l.st_int(iv_val, i, fi, iv_range);
                let _ = l.region(body)?;
                Ok(())
            });
            self.skip_adj_index = prev_skip;
            res?;
            if has_lp {
                let lp_r = self.b.ins().load(F64, mem(), self.frame, lp_at);
                self.b.def_var(lp_var, lp_r);
                if lp_any_comp {
                    let cr = self.b.ins().load(F64, mem(), self.frame, comp_at);
                    self.b.def_var(lp_comp_var, cr);
                }
            }
            for &(c, ec, sv, ev) in &sh_info {
                let sr = self.ld(c, Ix::C(0));
                self.b.def_var(sv, sr);
                if let (Some(ecm), Some(ev)) = (ec, ev) {
                    let er = self.ld(ecm, Ix::C(0));
                    self.b.def_var(ev, er);
                }
            }
            self.b.ins().jump(chunk_next, &[]);
        }

        // Cold replay: flush pre-chunk outer accumulators and replay the
        // failing 64-lane chunk [lo + done, lo + done + 64) in exact scalar order.
        self.b.switch_to_block(cold_replay);
        if has_lp {
            let lp_f = self.b.use_var(lp_var);
            self.b.ins().store(mem(), lp_f, self.frame, lp_at);
            if lp_any_comp {
                let cf = self.b.use_var(lp_comp_var);
                self.b.ins().store(mem(), cf, self.frame, comp_at);
            }
        }
        for &(c, ec, sv, ev) in &sh_info {
            let sf = self.b.use_var(sv);
            self.st(c, Ix::C(0), sf);
            if let (Some(ecm), Some(ev)) = (ec, ev) {
                let ef = self.b.use_var(ev);
                self.st(ecm, Ix::C(0), ef);
            }
        }
        let replay_done = self.b.use_var(done_var);
        let replay_lo = self.b.ins().iadd(lo, replay_done);
        let c64_r = self.iconst(64);
        self.counted_loop(c64_r, body, &mut |l, t| {
            let i = l.b.ins().iadd(replay_lo, t);
            let fi = l.i_to_f(i);
            l.st_int(iv_val, i, fi, iv_range);
            let _ = l.region(body)?;
            Ok(())
        })?;
        if has_lp {
            let lp_r = self.b.ins().load(F64, mem(), self.frame, lp_at);
            self.b.def_var(lp_var, lp_r);
            if lp_any_comp {
                let cr = self.b.ins().load(F64, mem(), self.frame, comp_at);
                self.b.def_var(lp_comp_var, cr);
            }
        }
        for &(c, ec, sv, ev) in &sh_info {
            let sr = self.ld(c, Ix::C(0));
            self.b.def_var(sv, sr);
            if let (Some(ecm), Some(ev)) = (ec, ev) {
                let er = self.ld(ecm, Ix::C(0));
                self.b.def_var(ev, er);
            }
        }
        self.b.ins().jump(chunk_next, &[]);

        // Advance chunk counter.
        self.b.switch_to_block(chunk_next);
        let d_now = self.b.use_var(done_var);
        let r_now = self.b.use_var(rem_var);
        let d_next = self.b.ins().iadd_imm_s(d_now, 64);
        let r_next = self.b.ins().iadd_imm_s(r_now, -64);
        self.b.def_var(done_var, d_next);
        self.b.def_var(rem_var, r_next);
        self.b.ins().jump(chunk_head, &[]);

        // Loop exit: store outer register accumulators ONCE to frame memory.
        self.b.switch_to_block(chunk_done);
        if has_lp {
            let lp_f = self.b.use_var(lp_var);
            self.b.ins().store(mem(), lp_f, self.frame, lp_at);
            if lp_any_comp {
                let cf = self.b.use_var(lp_comp_var);
                self.b.ins().store(mem(), cf, self.frame, comp_at);
            }
        }
        for &(c, ec, sv, ev) in &sh_info {
            let sf = self.b.use_var(sv);
            self.st(c, Ix::C(0), sf);
            if let (Some(ecm), Some(ev)) = (ec, ev) {
                let ef = self.b.use_var(ev);
                self.st(ecm, Ix::C(0), ef);
            }
        }
        let rem_fin = self.b.use_var(rem_var);
        let has_tail = self.b.ins().icmp(IntCC::SignedGreaterThan, rem_fin, zero_i);
        self.b.ins().brif(has_tail, tail_blk, &[], sync_iv, &[]);

        // Scalar epilogue for trailing trip % 64 lanes (matches interpreter).
        self.b.switch_to_block(tail_blk);
        let done_t = self.b.use_var(done_var);
        let tail_lo = self.b.ins().iadd(lo, done_t);
        self.counted_loop(rem_fin, body, &mut |l, t| {
            let i = l.b.ins().iadd(tail_lo, t);
            let fi = l.i_to_f(i);
            l.st_int(iv_val, i, fi, iv_range);
            let _ = l.region(body)?;
            Ok(())
        })?;
        self.b.ins().jump(after, &[]);

        // Update iv_val to lo + done - 1 when trip is a non-zero multiple of 64.
        self.b.switch_to_block(sync_iv);
        let done_s = self.b.use_var(done_var);
        let last_i = self.b.ins().iadd(lo, done_s);
        let last_i = self.b.ins().iadd_imm_s(last_i, -1);
        let last_fi = self.i_to_f(last_i);
        self.st_int(iv_val, last_i, last_fi, iv_range);
        self.b.ins().jump(after, &[]);

        self.b.switch_to_block(after);
        Ok(true)
    }

    /// Register-fused 2-lane `F64X2` loop for small static `FOR_BLOCK` bodies
    /// (`4 <= trip < 64`), where the interpreter runs in exact scalar order.
    #[allow(clippy::too_many_arguments)]
    fn lower_for_block_reg_fused_small(
        &mut self,
        body: u32,
        iv_val: u32,
        lo: Value,
        trip: Value,
        iv_range: (i64, i64),
        plan: &BlockSimdPlan,
    ) -> Result<bool, Fail> {
        if plan.uses_adj {
            self.uses_adj = true;
        }
        self.kill_written(&[body]);

        // pairs = trip & !1 (even count), tail = trip & 1 (0 or 1).
        let mask_even = self.iconst(!1i64);
        let pairs = self.b.ins().band(trip, mask_even);
        let one_i = self.iconst(1);
        let tail = self.b.ins().band(trip, one_i);

        let check_blk = self.b.create_block();
        let scalar_full = self.b.create_block();
        let vec_prep = self.b.create_block();
        let vec_head = self.b.create_block();
        let vec_body = self.b.create_block();
        let cold_replay = self.b.create_block();
        let vec_done = self.b.create_block();
        let tail_blk = self.b.create_block();
        let sync_iv = self.b.create_block();
        let after = self.b.create_block();
        self.b.set_cold_block(scalar_full);
        self.b.set_cold_block(cold_replay);

        let zero_i = self.iconst(0);
        let has_pairs = self.b.ins().icmp(IntCC::SignedGreaterThan, pairs, zero_i);
        self.b
            .ins()
            .brif(has_pairs, check_blk, &[], scalar_full, &[]);

        // Hoist bounds check for all contiguous Extract / AdjAccum::Index ONCE
        // for the entire [lo + off, lo + off + pairs) range.
        self.b.switch_to_block(check_blk);
        if plan.contig_checks.iter().any(|&(_, _, w)| w) {
            let i32_min = self.iconst(i32::MIN as i64);
            let i32_max = self.iconst(i32::MAX as i64);
            let lo_ge = self
                .b
                .ins()
                .icmp(IntCC::SignedGreaterThanOrEqual, lo, i32_min);
            let lo_le = self.b.ins().icmp(IntCC::SignedLessThanOrEqual, lo, i32_max);
            let lo_ok = self.b.ins().band(lo_ge, lo_le);
            let hi_chk = self.b.create_block();
            self.b.ins().brif(lo_ok, hi_chk, &[], scalar_full, &[]);
            self.b.switch_to_block(hi_chk);
            let max_p = self.b.ins().isub(i32_max, lo);
            let max_p = self.b.ins().iadd_imm_s(max_p, 1);
            let hi_ok = self
                .b
                .ins()
                .icmp(IntCC::SignedLessThanOrEqual, pairs, max_p);
            let ok = self.b.create_block();
            self.b.ins().brif(hi_ok, ok, &[], scalar_full, &[]);
            self.b.switch_to_block(ok);
        }
        for &(base_v, off, wrapped) in &plan.contig_checks {
            let blen = self.len(base_v);
            let first = self.affine_first(lo, off, wrapped);
            let blen_v = self.iconst(blen);
            let end = self.b.ins().iadd(first, pairs);
            let neg_first = self.b.ins().icmp(IntCC::SignedLessThan, first, zero_i);
            let oob_end = self.b.ins().icmp(IntCC::SignedGreaterThan, end, blen_v);
            let bad = self.b.ins().bor(neg_first, oob_end);
            let ok = self.b.create_block();
            self.b.ins().brif(bad, scalar_full, &[], ok, &[]);
            self.b.switch_to_block(ok);
        }
        self.b.ins().jump(vec_prep, &[]);

        // Scalar fallback for trip < 2 or out-of-bounds contiguous slice.
        self.b.switch_to_block(scalar_full);
        self.counted_loop(trip, body, &mut |l, t| {
            let i = l.b.ins().iadd(lo, t);
            let fi = l.i_to_f(i);
            l.st_int(iv_val, i, fi, iv_range);
            let _ = l.region(body)?;
            Ok(())
        })?;
        self.b.ins().jump(after, &[]);

        // Prepare register-held accumulators and hoisted splats.
        self.b.switch_to_block(vec_prep);
        let lp_at = self.o.lp as i32;
        let comp_at = self.o.lp_comp as i32;
        let has_lp = !plan.target_adds.is_empty();
        let lp_any_comp = plan.target_adds.iter().any(|&(_, c)| c);
        let lp_var = self.b.declare_var(F64);
        let lp_comp_var = self.b.declare_var(F64);
        let fzero = self.fconst(0.0);
        let vzero = self.b.ins().splat(F64X2, fzero);
        if has_lp {
            let lp0 = self.b.ins().load(F64, mem(), self.frame, lp_at);
            self.b.def_var(lp_var, lp0);
            if lp_any_comp {
                let c0 = self.b.ins().load(F64, mem(), self.frame, comp_at);
                self.b.def_var(lp_comp_var, c0);
            }
        }

        // Unique outer scalar shadows keyed by canonical adjoint storage offset.
        let mut sh_off_idx: HashMap<i64, usize> = HashMap::default();
        let mut sh_info: Vec<(Mem, Option<Mem>, Variable, Option<Variable>)> = Vec::new();
        for sw in &plan.shadow_writes {
            if let Some(&si) = sh_off_idx.get(&sw.adj_off) {
                if sw.compensated && sh_info[si].1.is_none() {
                    if let Some(ecm) = self.comp_cell_of(sw.dst) {
                        let v = self.b.declare_var(F64);
                        let e0 = self.ld(ecm, Ix::C(0));
                        self.b.def_var(v, e0);
                        sh_info[si].1 = Some(ecm);
                        sh_info[si].3 = Some(v);
                    }
                }
            } else {
                let c = self.cell(sw.op_idx, &self.m.ops[sw.op_idx as usize], sw.dst)?;
                let ec = sw.compensated.then(|| self.comp_cell_of(sw.dst)).flatten();
                let sv = self.b.declare_var(F64);
                let s0 = self.ld(c, Ix::C(0));
                self.b.def_var(sv, s0);
                let ev = ec.map(|ecm| {
                    let v = self.b.declare_var(F64);
                    let e0 = self.ld(ecm, Ix::C(0));
                    self.b.def_var(v, e0);
                    v
                });
                sh_off_idx.insert(sw.adj_off, sh_info.len());
                sh_info.push((c, ec, sv, ev));
            }
        }
        let mut op_to_sh: HashMap<(u32, u8), (usize, bool)> = HashMap::default();
        for sw in &plan.shadow_writes {
            op_to_sh.insert(
                (sw.op_idx, sw.occ),
                (sh_off_idx[&sw.adj_off], sw.compensated),
            );
        }

        // Pre-compute base pointers for contiguous Extract / AdjAccum::Index.
        let ops = self.m.regions[body as usize].ops.clone();
        let mut extract_bases: HashMap<u32, Value> = HashMap::default();
        let mut index_bases: HashMap<u32, Value> = HashMap::default();
        for &oi in &ops {
            let o = self.m.ops[oi as usize];
            if o.kind == op::EXTRACT {
                let base = self.m.input(&o, 0);
                let idx = self.m.input(&o, 1);
                let (off, wrapped) = plan.affine_iv[&idx];
                let first = self.affine_first(lo, off, wrapped);
                let bm = self.vm(base);
                let (p, d) = self.addr(bm, Ix::D(first));
                let bp = if d == 0 {
                    p
                } else {
                    self.b.ins().iadd_imm_s(p, d as i64)
                };
                extract_bases.insert(oi, bp);
            } else if o.kind == op::ADJ_ACCUM && o.sub == adj::INDEX {
                let dst = self.m.input(&o, 0);
                let idx = self.m.input(&o, 2);
                let (off, wrapped) = plan.affine_iv[&idx];
                let first = self.affine_first(lo, off, wrapped);
                let c = self.cell(oi, &o, dst)?;
                let (p, d) = self.addr(c, Ix::D(first));
                let bp = if d == 0 {
                    p
                } else {
                    self.b.ins().iadd_imm_s(p, d as i64)
                };
                index_bases.insert(oi, bp);
            }
        }

        // Hoist outer scalar splats and lp_adj splat.
        let lp_adj_x2 = if plan.uses_adj {
            let s = self
                .b
                .ins()
                .load(F64, mem(), self.frame, self.o.lp_adj as i32);
            Some(self.b.ins().splat(F64X2, s))
        } else {
            None
        };
        let one_v = self.fconst(1.0);
        let one_x2 = self.b.ins().splat(F64X2, one_v);
        let two_v = self.fconst(2.0);
        let two_x2 = self.b.ins().splat(F64X2, two_v);
        let inf_v = self.fconst(f64::INFINITY);
        let inf_x2 = self.b.ins().splat(F64X2, inf_v);

        let k_var = self.b.declare_var(I64);
        let iv_x2_var = self.b.declare_var(F64X2);
        self.b.def_var(k_var, zero_i);
        let lo_f = self.i_to_f(lo);
        let vlo = self.b.ins().splat(F64X2, lo_f);
        let step01 = self.b.ins().insertlane(vzero, one_v, 1);
        let iv0 = self.b.ins().fadd(vlo, step01);
        self.b.def_var(iv_x2_var, iv0);
        let pairs_bytes = self.b.ins().ishl_imm_s(pairs, 3);
        self.b.ins().jump(vec_head, &[]);

        // Main register-fused F64X2 loop: byte_off = 0, 16, 32, ..., pairs*8 - 16.
        self.b.switch_to_block(vec_head);
        let cur_bo = self.b.use_var(k_var);
        let cont = self
            .b
            .ins()
            .icmp(IntCC::SignedLessThan, cur_bo, pairs_bytes);
        self.b.ins().brif(cont, vec_body, &[], vec_done, &[]);

        self.b.switch_to_block(vec_body);
        let cur_iv_x2 = self.b.use_var(iv_x2_var);
        let mut rvals: HashMap<u32, Value> = HashMap::default();
        let mut rcells: HashMap<i64, Value> = HashMap::default();
        let mut outer_splats: HashMap<u32, Value> = HashMap::default();
        rvals.insert(iv_val, cur_iv_x2);

        let mut iter_targets: Vec<(Value, bool)> = Vec::new();
        let mut iter_shadows: Vec<(usize, bool, Value, Option<Value>)> = Vec::new();

        self.emit_reg_fused_ops(
            &ops,
            plan,
            cur_bo,
            &extract_bases,
            &index_bases,
            &op_to_sh,
            &mut rvals,
            &mut rcells,
            &mut outer_splats,
            &mut iter_targets,
            &mut iter_shadows,
            lp_adj_x2,
            vzero,
            one_x2,
            two_x2,
            inf_x2,
            cold_replay,
            None,
        )?;

        // Commit this iteration's TargetAdds in exact trip order.
        if !iter_targets.is_empty() {
            for lane in 0..2u8 {
                for &(v, comp) in &iter_targets {
                    let x = self.b.ins().extractlane(v, lane);
                    let s = self.b.use_var(lp_var);
                    if comp {
                        let e = self.b.use_var(lp_comp_var);
                        let (ns, ne) = self.two_sum(s, x, e);
                        self.b.def_var(lp_var, ns);
                        self.b.def_var(lp_comp_var, ne);
                    } else {
                        let ns = self.b.ins().fadd(s, x);
                        self.b.def_var(lp_var, ns);
                    }
                }
            }
        }

        // Commit this iteration's outer scalar shadows in exact trip order,
        // selecting compensation per write.
        for lane in 0..2u8 {
            for &(si, comp, v, opt_mask) in &iter_shadows {
                let (_, _, sv, ev) = sh_info[si];
                let x = self.b.ins().extractlane(v, lane);
                let s = self.b.use_var(sv);
                if comp {
                    if let Some(ev) = ev {
                        let e = self.b.use_var(ev);
                        let (ns, ne) = self.two_sum(s, x, e);
                        if let Some(mask_v) = opt_mask {
                            let ml = self.b.ins().extractlane(mask_v, lane);
                            let taken = self.b.ins().icmp_imm_s(IntCC::NotEqual, ml, 0);
                            let fs = self.b.ins().select(taken, ns, s);
                            let fe = self.b.ins().select(taken, ne, e);
                            self.b.def_var(sv, fs);
                            self.b.def_var(ev, fe);
                        } else {
                            self.b.def_var(sv, ns);
                            self.b.def_var(ev, ne);
                        }
                    } else {
                        let ns = self.b.ins().fadd(s, x);
                        self.b.def_var(sv, ns);
                    }
                } else {
                    let ns = self.b.ins().fadd(s, x);
                    self.b.def_var(sv, ns);
                }
            }
        }

        let next_bo = self.b.ins().iadd_imm_s(cur_bo, 16);
        let next_iv = self.b.ins().fadd(cur_iv_x2, two_x2);
        self.b.def_var(k_var, next_bo);
        self.b.def_var(iv_x2_var, next_iv);
        self.b.ins().jump(vec_head, &[]);

        // Cold replay block: flush prior iterations' register accumulators, then
        // replay the failing 2 lanes [lo + k, lo + k + 2) in exact scalar order.
        self.b.switch_to_block(cold_replay);
        if has_lp {
            let lp_f = self.b.use_var(lp_var);
            self.b.ins().store(mem(), lp_f, self.frame, lp_at);
            if lp_any_comp {
                let cf = self.b.use_var(lp_comp_var);
                self.b.ins().store(mem(), cf, self.frame, comp_at);
            }
        }
        for &(c, ec, sv, ev) in &sh_info {
            let sf = self.b.use_var(sv);
            self.st(c, Ix::C(0), sf);
            if let (Some(ecm), Some(ev)) = (ec, ev) {
                let ef = self.b.use_var(ev);
                self.st(ecm, Ix::C(0), ef);
            }
        }
        let fail_bo = self.b.use_var(k_var);
        let fail_k = self.b.ins().ushr_imm_s(fail_bo, 3);
        let fail_lo = self.b.ins().iadd(lo, fail_k);
        let c2 = self.iconst(2);
        self.counted_loop(c2, body, &mut |l, t| {
            let i = l.b.ins().iadd(fail_lo, t);
            let fi = l.i_to_f(i);
            l.st_int(iv_val, i, fi, iv_range);
            let _ = l.region(body)?;
            Ok(())
        })?;
        self.b.ins().jump(after, &[]);

        // Loop exit: store register accumulators ONCE to frame memory.
        self.b.switch_to_block(vec_done);
        if has_lp {
            let lp_f = self.b.use_var(lp_var);
            self.b.ins().store(mem(), lp_f, self.frame, lp_at);
            if lp_any_comp {
                let cf = self.b.use_var(lp_comp_var);
                self.b.ins().store(mem(), cf, self.frame, comp_at);
            }
        }
        for &(c, ec, sv, ev) in &sh_info {
            let sf = self.b.use_var(sv);
            self.st(c, Ix::C(0), sf);
            if let (Some(ecm), Some(ev)) = (ec, ev) {
                let ef = self.b.use_var(ev);
                self.st(ecm, Ix::C(0), ef);
            }
        }
        let has_tail = self.b.ins().icmp(IntCC::SignedGreaterThan, tail, zero_i);
        self.b.ins().brif(has_tail, tail_blk, &[], sync_iv, &[]);

        // 1-lane scalar tail if trip is odd.
        self.b.switch_to_block(tail_blk);
        let tail_i = self.b.ins().iadd(lo, pairs);
        let tail_fi = self.i_to_f(tail_i);
        self.st_int(iv_val, tail_i, tail_fi, iv_range);
        let _ = self.region(body)?;
        self.b.ins().jump(after, &[]);

        // Update iv_val to lo + pairs - 1 when trip is even and > 0.
        self.b.switch_to_block(sync_iv);
        let last_i = self.b.ins().iadd(lo, pairs);
        let last_i = self.b.ins().iadd_imm_s(last_i, -1);
        let last_fi = self.i_to_f(last_i);
        self.st_int(iv_val, last_i, last_fi, iv_range);
        self.b.ins().jump(after, &[]);

        self.b.switch_to_block(after);
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    fn reg_fused_val(
        &mut self,
        v: u32,
        plan: &BlockSimdPlan,
        rvals: &HashMap<u32, Value>,
        outer_splats: &mut HashMap<u32, Value>,
    ) -> Value {
        if let Some(&rv) = rvals.get(&v) {
            return rv;
        }
        if let Some(&sv) = outer_splats.get(&v) {
            return sv;
        }
        let s = if let Some(&c) = plan.const_vals.get(&v) {
            self.fconst(c)
        } else {
            let vm = self.vm(v);
            self.ld(vm, Ix::C(0))
        };
        let sv = self.b.ins().splat(F64X2, s);
        outer_splats.insert(v, sv);
        sv
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_reg_fused_ops(
        &mut self,
        ops: &[u32],
        plan: &BlockSimdPlan,
        cur_bo: Value,
        extract_bases: &HashMap<u32, Value>,
        index_bases: &HashMap<u32, Value>,
        op_to_sh: &HashMap<(u32, u8), (usize, bool)>,
        rvals: &mut HashMap<u32, Value>,
        rcells: &mut HashMap<i64, Value>,
        outer_splats: &mut HashMap<u32, Value>,
        iter_targets: &mut Vec<(Value, bool)>,
        iter_shadows: &mut Vec<(usize, bool, Value, Option<Value>)>,
        lp_adj_x2: Option<Value>,
        vzero: Value,
        one_x2: Value,
        two_x2: Value,
        inf_x2: Value,
        cold_replay: Block,
        opt_reject_acc: Option<Variable>,
    ) -> Result<(), Fail> {
        let mut rmasks: HashMap<u32, Value> = HashMap::default();
        let mut zero_cells: HashSet<i64> = HashSet::default();
        macro_rules! get_mask {
            ($v:expr) => {{
                let vv = $v;
                if let Some(&m) = rmasks.get(&vv) {
                    m
                } else {
                    let fv = self.reg_fused_val(vv, plan, rvals, outer_splats);
                    self.b.ins().fcmp(FloatCC::NotEqual, fv, vzero)
                }
            }};
        }
        for &oi in ops {
            let o = self.m.ops[oi as usize];
            match o.kind {
                op::CONST | op::YIELD => {}
                op::TARGET_ADD => {
                    let v = self.reg_fused_val(self.m.input(&o, 0), plan, rvals, outer_splats);
                    iter_targets.push((v, o.flags & K_COMPENSATED != 0));
                }
                op::EXTRACT => {
                    let bp = extract_bases[&oi];
                    let p = self.b.ins().iadd(bp, cur_bo);
                    let v = self.b.ins().load(F64X2, mem().with_aligned(false), p, 0);
                    rvals.insert(self.m.output(&o, 0), v);
                }
                op::UNARY => {
                    let x = self.m.input(&o, 0);
                    let y = self.m.output(&o, 0);
                    if o.sub == un::NOT {
                        let m = get_mask!(x);
                        let nm = self.b.ins().bnot(m);
                        rmasks.insert(y, nm);
                        let yv = self.simd_bitselect(nm, one_x2, vzero);
                        rvals.insert(y, yv);
                    } else {
                        let xv = self.reg_fused_val(x, plan, rvals, outer_splats);
                        let yv = match o.sub {
                            un::NEG => self.b.ins().fneg(xv),
                            un::INEG => self.simd_i32_neg(xv),
                            un::FABS => self.b.ins().fabs(xv),
                            un::SQRT => self.b.ins().sqrt(xv),
                            un::SQUARE => self.b.ins().fmul(xv, xv),
                            un::INV => self.b.ins().fdiv(one_x2, xv),
                            _ => unreachable!(),
                        };
                        rvals.insert(y, yv);
                    }
                }
                op::BINARY => {
                    let a = self.m.input(&o, 0);
                    let b = self.m.input(&o, 1);
                    let y = self.m.output(&o, 0);
                    if o.sub == bin::AND || o.sub == bin::OR {
                        let ma = get_mask!(a);
                        let mb = get_mask!(b);
                        let m = if o.sub == bin::AND {
                            self.b.ins().band(ma, mb)
                        } else {
                            self.b.ins().bor(ma, mb)
                        };
                        rmasks.insert(y, m);
                        let yv = self.simd_bitselect(m, one_x2, vzero);
                        rvals.insert(y, yv);
                    } else {
                        let av = self.reg_fused_val(a, plan, rvals, outer_splats);
                        let bv = self.reg_fused_val(b, plan, rvals, outer_splats);
                        let yv = match o.sub {
                            bin::ADD => self.b.ins().fadd(av, bv),
                            bin::SUB => self.b.ins().fsub(av, bv),
                            bin::MUL => self.b.ins().fmul(av, bv),
                            bin::IADD | bin::ISUB | bin::IMUL => {
                                self.simd_i32_binary(o.sub, av, bv)
                            }
                            bin::DIV => self.b.ins().fdiv(av, bv),
                            _ => unreachable!(),
                        };
                        rvals.insert(y, yv);
                    }
                }
                op::TERNARY => {
                    let mut av = self.reg_fused_val(self.m.input(&o, 0), plan, rvals, outer_splats);
                    let bv = self.reg_fused_val(self.m.input(&o, 1), plan, rvals, outer_splats);
                    let mut cv = self.reg_fused_val(self.m.input(&o, 2), plan, rvals, outer_splats);
                    let contracted = o.aux & FMA_CONTRACTED != 0;
                    if contracted && (o.aux & FMA_NEG_PRODUCT != 0) {
                        av = self.b.ins().fneg(av);
                    }
                    if contracted && (o.aux & FMA_NEG_ADDEND != 0) {
                        cv = self.b.ins().fneg(cv);
                    }
                    let yv = if self.native_fma {
                        self.b.ins().fma(av, bv, cv)
                    } else {
                        let p = self.b.ins().fmul(av, bv);
                        self.b.ins().fadd(p, cv)
                    };
                    rvals.insert(self.m.output(&o, 0), yv);
                }
                op::CMP => {
                    let av = self.reg_fused_val(self.m.input(&o, 0), plan, rvals, outer_splats);
                    let bv = self.reg_fused_val(self.m.input(&o, 1), plan, rvals, outer_splats);
                    let cc = match o.sub {
                        cmp::LT => FloatCC::LessThan,
                        cmp::LE => FloatCC::LessThanOrEqual,
                        cmp::GT => FloatCC::GreaterThan,
                        cmp::GE => FloatCC::GreaterThanOrEqual,
                        cmp::EQ => FloatCC::Equal,
                        _ => FloatCC::NotEqual,
                    };
                    let m = self.b.ins().fcmp(cc, av, bv);
                    let y = self.m.output(&o, 0);
                    rmasks.insert(y, m);
                    let yv = self.simd_bitselect(m, one_x2, vzero);
                    rvals.insert(y, yv);
                }
                op::SELECT => {
                    let m = get_mask!(self.m.input(&o, 0));
                    let tv = self.reg_fused_val(self.m.input(&o, 1), plan, rvals, outer_splats);
                    let fv = self.reg_fused_val(self.m.input(&o, 2), plan, rvals, outer_splats);
                    let yv = self.simd_bitselect(m, tv, fv);
                    rvals.insert(self.m.output(&o, 0), yv);
                }
                op::CAST => {
                    let xv = self.reg_fused_val(self.m.input(&o, 0), plan, rvals, outer_splats);
                    let yv = match o.sub {
                        CAST_TO_F64 => xv,
                        CAST_TO_I32 => {
                            let lo_c = self.fconst(i32::MIN as f64);
                            let hi_c = self.fconst(i32::MAX as f64);
                            let vlo = self.b.ins().splat(F64X2, lo_c);
                            let vhi = self.b.ins().splat(F64X2, hi_c);
                            let ge = self.b.ins().fcmp(FloatCC::GreaterThanOrEqual, xv, vlo);
                            let le = self.b.ins().fcmp(FloatCC::LessThanOrEqual, xv, vhi);
                            let ok = self.b.ins().band(ge, le);
                            let bad = self.b.ins().bnot(ok);
                            let lo_m = self.b.ins().extractlane(bad, 0);
                            let hi_m = self.b.ins().extractlane(bad, 1);
                            let any = self.b.ins().bor(lo_m, hi_m);
                            let failed = self.b.ins().icmp_imm_s(IntCC::NotEqual, any, 0);
                            let ok_blk = self.b.create_block();
                            self.b.ins().brif(failed, cold_replay, &[], ok_blk, &[]);
                            self.b.switch_to_block(ok_blk);
                            self.b.ins().trunc(xv)
                        }
                        CAST_TO_I1 => {
                            let m = self.b.ins().fcmp(FloatCC::NotEqual, xv, vzero);
                            self.simd_bitselect(m, one_x2, vzero)
                        }
                        _ => unreachable!(),
                    };
                    rvals.insert(self.m.output(&o, 0), yv);
                }
                op::IF => {
                    let cond_v = self.m.input(&o, 0);
                    if let Some(&reject_on_true) = plan.reject_ifs.get(&oi) {
                        let raw_m = get_mask!(cond_v);
                        let m = if reject_on_true {
                            raw_m
                        } else {
                            self.b.ins().bnot(raw_m)
                        };
                        if let Some(rej_var) = opt_reject_acc {
                            let cur = self.b.use_var(rej_var);
                            let nxt = self.b.ins().bor(cur, m);
                            self.b.def_var(rej_var, nxt);
                        } else {
                            let lo_m = self.b.ins().extractlane(m, 0);
                            let hi_m = self.b.ins().extractlane(m, 1);
                            let any = self.b.ins().bor(lo_m, hi_m);
                            let failed = self.b.ins().icmp_imm_s(IntCC::NotEqual, any, 0);
                            let ok = self.b.create_block();
                            self.b.ins().brif(failed, cold_replay, &[], ok, &[]);
                            self.b.switch_to_block(ok);
                        }
                    } else {
                        let rt = self.m.region_of(&o, 0);
                        let re = self.m.region_of(&o, 1);
                        let tops = self.m.regions[rt as usize].ops.clone();
                        let eops = self.m.regions[re as usize].ops.clone();
                        self.emit_reg_fused_ops(
                            &tops,
                            plan,
                            cur_bo,
                            extract_bases,
                            index_bases,
                            op_to_sh,
                            rvals,
                            rcells,
                            outer_splats,
                            iter_targets,
                            iter_shadows,
                            lp_adj_x2,
                            vzero,
                            one_x2,
                            two_x2,
                            inf_x2,
                            cold_replay,
                            opt_reject_acc,
                        )?;
                        self.emit_reg_fused_ops(
                            &eops,
                            plan,
                            cur_bo,
                            extract_bases,
                            index_bases,
                            op_to_sh,
                            rvals,
                            rcells,
                            outer_splats,
                            iter_targets,
                            iter_shadows,
                            lp_adj_x2,
                            vzero,
                            one_x2,
                            two_x2,
                            inf_x2,
                            cold_replay,
                            opt_reject_acc,
                        )?;
                        let yt = self.m.ops[*tops.last().unwrap() as usize];
                        let ye = self.m.ops[*eops.last().unwrap() as usize];
                        let m = get_mask!(cond_v);
                        for k in 0..o.n_out as usize {
                            let tv =
                                self.reg_fused_val(self.m.input(&yt, k), plan, rvals, outer_splats);
                            let ev =
                                self.reg_fused_val(self.m.input(&ye, k), plan, rvals, outer_splats);
                            let yv = self.simd_bitselect(m, tv, ev);
                            rvals.insert(self.m.output(&o, k), yv);
                        }
                    }
                }
                op::ADJ_ZERO => {
                    let off = self.adj_offset(self.m.input(&o, 0)).unwrap();
                    rcells.insert(off, vzero);
                    zero_cells.insert(off);
                }
                op::ADJ_READ => {
                    let off = self.adj_offset(self.m.input(&o, 0)).unwrap();
                    let cv = *rcells.get(&off).unwrap_or(&vzero);
                    rvals.insert(self.m.output(&o, 0), cv);
                }
                op::ADJ_ACCUM => {
                    let add_dst = |b: &mut FunctionBuilder<'_>,
                                   rcells: &mut HashMap<i64, Value>,
                                   iter_shadows: &mut Vec<(usize, bool, Value, Option<Value>)>,
                                   occ: u8,
                                   dst_off: i64,
                                   delta: Value,
                                   is_sub: bool| {
                        if let Some(&(si, comp)) = op_to_sh.get(&(oi, occ)) {
                            let d = if is_sub { b.ins().fneg(delta) } else { delta };
                            iter_shadows.push((si, comp, d, None));
                        } else {
                            let cur = *rcells.get(&dst_off).unwrap_or(&vzero);
                            let next = if is_sub {
                                b.ins().fsub(cur, delta)
                            } else {
                                b.ins().fadd(cur, delta)
                            };
                            rcells.insert(dst_off, next);
                        }
                    };
                    match o.sub {
                        adj::WHOLE => {
                            let dst_off = self.adj_offset(self.m.input(&o, 0)).unwrap();
                            let vv =
                                self.reg_fused_val(self.m.input(&o, 1), plan, rvals, outer_splats);
                            add_dst(&mut self.b, rcells, iter_shadows, 0, dst_off, vv, false);
                        }
                        adj::ASSIGN => {
                            let dst_off = self.adj_offset(self.m.input(&o, 0)).unwrap();
                            let vv =
                                self.reg_fused_val(self.m.input(&o, 1), plan, rvals, outer_splats);
                            zero_cells.remove(&dst_off);
                            rcells.insert(dst_off, vv);
                        }
                        adj::LP => {
                            let dst_off = self.adj_offset(self.m.input(&o, 0)).unwrap();
                            let seed = lp_adj_x2.unwrap();
                            if op_to_sh.contains_key(&(oi, 0)) {
                                add_dst(&mut self.b, rcells, iter_shadows, 0, dst_off, seed, false);
                            } else if zero_cells.remove(&dst_off) {
                                rcells.insert(dst_off, seed);
                            } else {
                                add_dst(&mut self.b, rcells, iter_shadows, 0, dst_off, seed, false);
                            }
                        }
                        adj::SELECT_ROUTE => {
                            let dst_off = self.adj_offset(self.m.input(&o, 0)).unwrap();
                            let cv =
                                self.reg_fused_val(self.m.input(&o, 1), plan, rvals, outer_splats);
                            let sv =
                                self.reg_fused_val(self.m.input(&o, 2), plan, rvals, outer_splats);
                            let cc = if o.aux != 0 {
                                FloatCC::NotEqual
                            } else {
                                FloatCC::Equal
                            };
                            let m = self.b.ins().fcmp(cc, cv, vzero);
                            // A lane whose route is not taken adds -0.0, which
                            // leaves every cell value's bits (scalar code
                            // does not write it at all). Compensated shadows
                            // also carry the mask so untaken lanes skip two_sum.
                            let nz = self.fconst(-0.0);
                            let vnz = self.b.ins().splat(F64X2, nz);
                            let d = self.simd_bitselect(m, sv, vnz);
                            if let Some(&(si, comp)) = op_to_sh.get(&(oi, 0)) {
                                iter_shadows.push((si, comp, d, Some(m)));
                            } else {
                                let cur = *rcells.get(&dst_off).unwrap_or(&vzero);
                                let next = self.b.ins().fadd(cur, d);
                                rcells.insert(dst_off, next);
                            }
                        }
                        adj::INDEX => {
                            let bp = index_bases[&oi];
                            let vv =
                                self.reg_fused_val(self.m.input(&o, 1), plan, rvals, outer_splats);
                            let p = self.b.ins().iadd(bp, cur_bo);
                            let cur = self.b.ins().load(F64X2, mem().with_aligned(false), p, 0);
                            let out = self.b.ins().fadd(cur, vv);
                            self.b.ins().store(mem().with_aligned(false), out, p, 0);
                        }
                        adj::UNARY_RULE => {
                            let (dst, x, y, seed) = (
                                self.m.input(&o, 0),
                                self.m.input(&o, 1),
                                self.m.input(&o, 2),
                                self.m.input(&o, 3),
                            );
                            let dst_off = self.adj_offset(dst).unwrap();
                            let uop = (o.aux & 0xFFFF) as u16;
                            if matches!(
                                uop,
                                un::FLOOR
                                    | un::CEIL
                                    | un::TRUNC
                                    | un::ROUND
                                    | un::INEG
                                    | un::NOT
                                    | un::IABS
                            ) {
                                continue;
                            }
                            let t = self.reg_fused_val(seed, plan, rvals, outer_splats);
                            let xv = self.reg_fused_val(x, plan, rvals, outer_splats);
                            match uop {
                                un::NEG => {
                                    add_dst(&mut self.b, rcells, iter_shadows, 0, dst_off, t, true)
                                }
                                un::EXP => {
                                    let yv = self.reg_fused_val(y, plan, rvals, outer_splats);
                                    let d = self.b.ins().fmul(t, yv);
                                    add_dst(
                                        &mut self.b,
                                        rcells,
                                        iter_shadows,
                                        0,
                                        dst_off,
                                        d,
                                        false,
                                    );
                                }
                                un::LOG => {
                                    let d = self.b.ins().fdiv(t, xv);
                                    add_dst(
                                        &mut self.b,
                                        rcells,
                                        iter_shadows,
                                        0,
                                        dst_off,
                                        d,
                                        false,
                                    );
                                }
                                un::LOG1P => {
                                    let den = self.b.ins().fadd(one_x2, xv);
                                    let d = self.b.ins().fdiv(t, den);
                                    add_dst(
                                        &mut self.b,
                                        rcells,
                                        iter_shadows,
                                        0,
                                        dst_off,
                                        d,
                                        false,
                                    );
                                }
                                un::LOG1M => {
                                    let den = self.b.ins().fsub(xv, one_x2);
                                    let d = self.b.ins().fdiv(t, den);
                                    add_dst(
                                        &mut self.b,
                                        rcells,
                                        iter_shadows,
                                        0,
                                        dst_off,
                                        d,
                                        false,
                                    );
                                }
                                un::SQRT => {
                                    let yv = self.reg_fused_val(y, plan, rvals, outer_splats);
                                    let nz = self.b.ins().fcmp(FloatCC::NotEqual, yv, vzero);
                                    let den = self.b.ins().fmul(two_x2, yv);
                                    let q = self.b.ins().fdiv(t, den);
                                    let d = self.simd_bitselect(nz, q, vzero);
                                    add_dst(
                                        &mut self.b,
                                        rcells,
                                        iter_shadows,
                                        0,
                                        dst_off,
                                        d,
                                        false,
                                    );
                                }
                                un::SQUARE => {
                                    let t2 = self.b.ins().fmul(t, two_x2);
                                    let d = self.b.ins().fmul(t2, xv);
                                    add_dst(
                                        &mut self.b,
                                        rcells,
                                        iter_shadows,
                                        0,
                                        dst_off,
                                        d,
                                        false,
                                    );
                                }
                                un::INV => {
                                    let x2 = self.b.ins().fmul(xv, xv);
                                    let ax2 = self.b.ins().fabs(x2);
                                    let fin = self.b.ins().fcmp(FloatCC::LessThan, ax2, inf_x2);
                                    let nz = self.b.ins().fcmp(FloatCC::NotEqual, x2, vzero);
                                    let ok = self.b.ins().band(fin, nz);
                                    let q1 = self.b.ins().fdiv(t, x2);
                                    let tx = self.b.ins().fdiv(t, xv);
                                    let q2 = self.b.ins().fdiv(tx, xv);
                                    let q = self.simd_bitselect(ok, q1, q2);
                                    let d = self.b.ins().fneg(q);
                                    add_dst(
                                        &mut self.b,
                                        rcells,
                                        iter_shadows,
                                        0,
                                        dst_off,
                                        d,
                                        false,
                                    );
                                }
                                un::FABS => {
                                    let nan = self.b.ins().fcmp(FloatCC::Unordered, xv, xv);
                                    let pos = self.b.ins().fcmp(FloatCC::GreaterThan, xv, vzero);
                                    let neg = self.b.ins().fcmp(FloatCC::LessThan, xv, vzero);
                                    let nt = self.b.ins().fneg(t);
                                    let d = self.simd_bitselect(neg, nt, vzero);
                                    let d = self.simd_bitselect(pos, t, d);
                                    if let Some(&(si, comp)) = op_to_sh.get(&(oi, 0)) {
                                        let d = self.simd_bitselect(nan, xv, d);
                                        iter_shadows.push((si, comp, d, None));
                                    } else {
                                        let cur = *rcells.get(&dst_off).unwrap_or(&vzero);
                                        let sum = self.b.ins().fadd(cur, d);
                                        let next = self.simd_bitselect(nan, xv, sum);
                                        rcells.insert(dst_off, next);
                                    }
                                }
                                _ => unreachable!(),
                            }
                        }
                        adj::BINARY_RULE => {
                            let (da, db, a, b, y, seed) = (
                                self.m.input(&o, 0),
                                self.m.input(&o, 1),
                                self.m.input(&o, 2),
                                self.m.input(&o, 3),
                                self.m.input(&o, 4),
                                self.m.input(&o, 5),
                            );
                            let act_a = (o.aux >> 16) & 1 != 0;
                            let act_b = (o.aux >> 17) & 1 != 0;
                            let bop = (o.aux & 0xFFFF) as u16;
                            if !matches!(bop, bin::ADD | bin::SUB | bin::MUL | bin::DIV) {
                                continue;
                            }
                            let da_off = act_a.then(|| self.adj_offset(da).unwrap());
                            let db_off = act_b.then(|| self.adj_offset(db).unwrap());
                            let t = self.reg_fused_val(seed, plan, rvals, outer_splats);
                            let av = self.reg_fused_val(a, plan, rvals, outer_splats);
                            let bv = self.reg_fused_val(b, plan, rvals, outer_splats);
                            match bop {
                                bin::ADD => {
                                    if let Some(off) = da_off {
                                        add_dst(
                                            &mut self.b,
                                            rcells,
                                            iter_shadows,
                                            0,
                                            off,
                                            t,
                                            false,
                                        );
                                    }
                                    if let Some(off) = db_off {
                                        add_dst(
                                            &mut self.b,
                                            rcells,
                                            iter_shadows,
                                            1,
                                            off,
                                            t,
                                            false,
                                        );
                                    }
                                }
                                bin::SUB => {
                                    if let Some(off) = da_off {
                                        add_dst(
                                            &mut self.b,
                                            rcells,
                                            iter_shadows,
                                            0,
                                            off,
                                            t,
                                            false,
                                        );
                                    }
                                    if let Some(off) = db_off {
                                        add_dst(&mut self.b, rcells, iter_shadows, 1, off, t, true);
                                    }
                                }
                                bin::MUL => {
                                    if let Some(off) = da_off {
                                        let d = self.b.ins().fmul(t, bv);
                                        add_dst(
                                            &mut self.b,
                                            rcells,
                                            iter_shadows,
                                            0,
                                            off,
                                            d,
                                            false,
                                        );
                                    }
                                    if let Some(off) = db_off {
                                        let d = self.b.ins().fmul(t, av);
                                        add_dst(
                                            &mut self.b,
                                            rcells,
                                            iter_shadows,
                                            1,
                                            off,
                                            d,
                                            false,
                                        );
                                    }
                                }
                                bin::DIV => {
                                    let da_ = self.b.ins().fdiv(t, bv);
                                    if let Some(off) = da_off {
                                        add_dst(
                                            &mut self.b,
                                            rcells,
                                            iter_shadows,
                                            0,
                                            off,
                                            da_,
                                            false,
                                        );
                                    }
                                    if let Some(off) = db_off {
                                        let db_ = if o.law == DIV_SAFE_GROUPING {
                                            let yv =
                                                self.reg_fused_val(y, plan, rvals, outer_splats);
                                            let ny = self.b.ins().fneg(yv);
                                            self.b.ins().fmul(ny, da_)
                                        } else {
                                            let b2 = self.b.ins().fmul(bv, bv);
                                            let ab2 = self.b.ins().fabs(b2);
                                            let fin =
                                                self.b.ins().fcmp(FloatCC::LessThan, ab2, inf_x2);
                                            let nz =
                                                self.b.ins().fcmp(FloatCC::NotEqual, b2, vzero);
                                            let ok = self.b.ins().band(fin, nz);
                                            let ua = self.b.ins().fmul(t, av);
                                            let nua = self.b.ins().fneg(ua);
                                            let p1 = self.b.ins().fdiv(nua, b2);
                                            let nda = self.b.ins().fneg(da_);
                                            let ab = self.b.ins().fdiv(av, bv);
                                            let p2 = self.b.ins().fmul(nda, ab);
                                            self.simd_bitselect(ok, p1, p2)
                                        };
                                        add_dst(
                                            &mut self.b,
                                            rcells,
                                            iter_shadows,
                                            1,
                                            off,
                                            db_,
                                            false,
                                        );
                                    }
                                }
                                _ => unreachable!(),
                            }
                        }
                        adj::TERNARY_RULE => {
                            let (da, db, dc, a, b, _c, _y, seed) = (
                                self.m.input(&o, 0),
                                self.m.input(&o, 1),
                                self.m.input(&o, 2),
                                self.m.input(&o, 3),
                                self.m.input(&o, 4),
                                self.m.input(&o, 5),
                                self.m.input(&o, 6),
                                self.m.input(&o, 7),
                            );
                            let act_a = (o.aux >> 16) & 1 != 0;
                            let act_b = (o.aux >> 17) & 1 != 0;
                            let act_c = (o.aux >> 18) & 1 != 0;
                            let neg_p = o.aux & RULE_NEG_PRODUCT != 0;
                            let neg_c = o.aux & RULE_NEG_ADDEND != 0;
                            let t = self.reg_fused_val(seed, plan, rvals, outer_splats);
                            let tp = if neg_p { self.b.ins().fneg(t) } else { t };
                            if act_a {
                                let off = self.adj_offset(da).unwrap();
                                let bv = self.reg_fused_val(b, plan, rvals, outer_splats);
                                let d = self.b.ins().fmul(tp, bv);
                                add_dst(&mut self.b, rcells, iter_shadows, 0, off, d, false);
                            }
                            if act_b {
                                let off = self.adj_offset(db).unwrap();
                                let av = self.reg_fused_val(a, plan, rvals, outer_splats);
                                let d = self.b.ins().fmul(tp, av);
                                add_dst(&mut self.b, rcells, iter_shadows, 1, off, d, false);
                            }
                            if act_c {
                                let off = self.adj_offset(dc).unwrap();
                                add_dst(&mut self.b, rcells, iter_shadows, 2, off, t, neg_c);
                            }
                        }
                        _ => unreachable!(),
                    }
                }
                _ => unreachable!(),
            }
        }
        Ok(())
    }

    fn adj_offset(&self, v: u32) -> Option<i64> {
        if !self.has_cell(v) {
            return None;
        }
        let c = self.f.val_to_adj_cell[v as usize] as usize;
        let &at = self.f.adj_cell_offset.get(c)?;
        if at < 0 || at + self.len(v) > self.f.n_adj {
            return None;
        }
        Some(at)
    }

    fn comp_offset(&self, v: u32) -> Option<i64> {
        if !self.has_cell(v) || self.f.comp_cell.is_empty() {
            return None;
        }
        let ci = self.f.val_to_adj_cell[v as usize] as usize;
        let ec = *self.f.comp_cell.get(ci)?;
        if ec == NONE {
            return None;
        }
        let &at = self.f.adj_cell_offset.get(ec as usize)?;
        Some(at)
    }

    fn comp_cell_of(&mut self, v: u32) -> Option<Mem> {
        let at = self.comp_offset(v)?;
        let base = self.field(self.o.adj);
        Some(Mem {
            base,
            off: at,
            len: self.len(v),
            sp: Sp::Adj,
        })
    }

    /// Bitwise lane select on `F64X2` from an `I64X2` comparison mask.
    fn simd_bitselect(&mut self, mask: Value, a: Value, b: Value) -> Value {
        let mf = self.b.ins().bitcast(F64X2, MemFlagsData::new(), mask);
        self.b.ins().bitselect(mf, a, b)
    }

    /// Wrapping 32-bit integer negation on two `F64X2` lanes.
    fn simd_i32_neg(&mut self, xv: Value) -> Value {
        let x0 = self.b.ins().extractlane(xv, 0);
        let x1 = self.b.ins().extractlane(xv, 1);
        let i0 = self.b.ins().fcvt_to_sint_sat(I32, x0);
        let i1 = self.b.ins().fcvt_to_sint_sat(I32, x1);
        let r0 = self.b.ins().ineg(i0);
        let r1 = self.b.ins().ineg(i1);
        let f0 = self.b.ins().fcvt_from_sint(F64, r0);
        let f1 = self.b.ins().fcvt_from_sint(F64, r1);
        let v = self.b.ins().splat(F64X2, f0);
        self.b.ins().insertlane(v, f1, 1)
    }

    /// Wrapping 32-bit integer binary op (`IAdd`/`ISub`/`IMul`) on two `F64X2` lanes.
    fn simd_i32_binary(&mut self, sub: u16, av: Value, bv: Value) -> Value {
        let a0 = self.b.ins().extractlane(av, 0);
        let a1 = self.b.ins().extractlane(av, 1);
        let b0 = self.b.ins().extractlane(bv, 0);
        let b1 = self.b.ins().extractlane(bv, 1);
        let pa0 = self.b.ins().fcvt_to_sint_sat(I32, a0);
        let pa1 = self.b.ins().fcvt_to_sint_sat(I32, a1);
        let pb0 = self.b.ins().fcvt_to_sint_sat(I32, b0);
        let pb1 = self.b.ins().fcvt_to_sint_sat(I32, b1);
        let (r0, r1) = match sub {
            bin::IADD => (self.b.ins().iadd(pa0, pb0), self.b.ins().iadd(pa1, pb1)),
            bin::ISUB => (self.b.ins().isub(pa0, pb0), self.b.ins().isub(pa1, pb1)),
            _ => (self.b.ins().imul(pa0, pb0), self.b.ins().imul(pa1, pb1)),
        };
        let f0 = self.b.ins().fcvt_from_sint(F64, r0);
        let f1 = self.b.ins().fcvt_from_sint(F64, r1);
        let v = self.b.ins().splat(F64X2, f0);
        self.b.ins().insertlane(v, f1, 1)
    }

    fn block_simd_load_scalar(
        &mut self,
        v: u32,
        boff: Value,
        plan: &BlockSimdPlan,
        val_slots: &HashMap<u32, cranelift_codegen::ir::StackSlot>,
    ) -> Value {
        if let Some(&slot) = val_slots.get(&v) {
            let sp = self.b.ins().stack_addr(PTR, slot, 0);
            let p = self.b.ins().iadd(sp, boff);
            self.b.ins().load(F64, mem().with_aligned(true), p, 0)
        } else if let Some(&c) = plan.const_vals.get(&v) {
            self.fconst(c)
        } else {
            let vm = self.vm(v);
            self.ld(vm, Ix::C(0))
        }
    }

    fn block_simd_vec_src(
        &mut self,
        v: u32,
        plan: &BlockSimdPlan,
        val_slots: &HashMap<u32, cranelift_codegen::ir::StackSlot>,
    ) -> BlockVecSrc {
        if let Some(&slot) = val_slots.get(&v) {
            BlockVecSrc::Ptr(self.b.ins().stack_addr(PTR, slot, 0))
        } else if let Some(&c) = plan.const_vals.get(&v) {
            let fc = self.fconst(c);
            BlockVecSrc::Splat(self.b.ins().splat(F64X2, fc))
        } else {
            let vm = self.vm(v);
            let s = self.ld(vm, Ix::C(0));
            BlockVecSrc::Splat(self.b.ins().splat(F64X2, s))
        }
    }

    fn block_simd_load_x2(&mut self, src: BlockVecSrc, boff: Value, disp: i32) -> Value {
        match src {
            BlockVecSrc::Ptr(base) => {
                let p = self.b.ins().iadd(base, boff);
                self.b.ins().load(F64X2, mem().with_aligned(true), p, disp)
            }
            BlockVecSrc::Splat(v) => v,
        }
    }

    fn block_simd_materialize(
        &mut self,
        v: u32,
        plan: &BlockSimdPlan,
        val_slots: &HashMap<u32, cranelift_codegen::ir::StackSlot>,
        scratch: cranelift_codegen::ir::StackSlot,
        block_n: i64,
    ) -> Result<Value, Fail> {
        if let Some(&slot) = val_slots.get(&v) {
            return Ok(self.b.ins().stack_addr(PTR, slot, 0));
        }
        let s = if let Some(&c) = plan.const_vals.get(&v) {
            self.fconst(c)
        } else {
            let vm = self.vm(v);
            self.ld(vm, Ix::C(0))
        };
        let vs = self.b.ins().splat(F64X2, s);
        let sp = self.b.ins().stack_addr(PTR, scratch, 0);
        let nbytes = self.iconst(block_n * 8);
        self.step_loop(nbytes, 32, &mut |l, boff| {
            let Ix::D(boff) = boff else { unreachable!() };
            let p = l.b.ins().iadd(sp, boff);
            l.b.ins().store(mem().with_aligned(true), vs, p, 0);
            l.b.ins().store(mem().with_aligned(true), vs, p, 16);
            Ok(())
        })?;
        Ok(sp)
    }

    fn block_simd_cell_ptr(
        &mut self,
        op_idx: u32,
        occ: u8,
        dst: u32,
        cell_slots: &HashMap<i64, cranelift_codegen::ir::StackSlot>,
        shadow_slots: &[cranelift_codegen::ir::StackSlot],
        shadow_idx: &HashMap<(u32, u8), usize>,
    ) -> Value {
        let off = self.adj_offset(dst).unwrap();
        if let Some(&slot) = cell_slots.get(&off) {
            self.b.ins().stack_addr(PTR, slot, 0)
        } else {
            let idx = shadow_idx[&(op_idx, occ)];
            self.b.ins().stack_addr(PTR, shadow_slots[idx], 0)
        }
    }

    fn affine_first(&mut self, base_iv: Value, off: i32, wrapped: bool) -> Value {
        if !wrapped {
            return base_iv;
        }
        let base32 = self.b.ins().ireduce(I32, base_iv);
        let f32 = if off == 0 {
            base32
        } else {
            self.b.ins().iadd_imm_s(base32, off as i64)
        };
        self.b.ins().sextend(I64, f32)
    }

    fn is_fuseable_simd_op(&self, oi: u32, plan: &BlockSimdPlan) -> bool {
        let o = &self.m.ops[oi as usize];
        match o.kind {
            op::CONST | op::YIELD | op::TARGET_ADD => true,
            op::UNARY => !matches!(
                o.sub,
                un::LOG
                    | un::EXP
                    | un::LOG1P
                    | un::LOG1M
                    | un::LGAMMA
                    | un::DIGAMMA
                    | un::ERFC
                    | un::LOG1P_EXP
                    | un::INV_LOGIT
            ),
            op::BINARY => o.sub != bin::POW && o.sub != bin::LBETA,
            op::TERNARY | op::CMP | op::SELECT | op::ADJ_ZERO | op::ADJ_READ => true,
            op::CAST => o.sub != CAST_TO_I32,
            op::EXTRACT => plan.affine_iv.contains_key(&self.m.input(o, 1)),
            op::IF => o.n_out > 0,
            op::ADJ_ACCUM => match o.sub {
                adj::WHOLE
                | adj::ASSIGN
                | adj::LP
                | adj::SELECT_ROUTE
                | adj::BINARY_RULE
                | adj::TERNARY_RULE => true,
                adj::INDEX => plan.affine_iv.contains_key(&self.m.input(o, 2)),
                adj::UNARY_RULE => !matches!((o.aux & 0xFFFF) as u16, un::LGAMMA | un::LOG1P_EXP),
                _ => false,
            },
            _ => false,
        }
    }

    /// Collect value-slot inputs (excluding destination cells, Extract bases,
    /// and affine Extract/Index indices) of `oi`, descending into pure If arms.
    fn collect_simd_val_inputs(&self, oi: u32, plan: &BlockSimdPlan, out: &mut Vec<u32>) {
        let o = &self.m.ops[oi as usize];
        match o.kind {
            op::CONST | op::YIELD | op::ADJ_ZERO | op::ADJ_READ => {}
            op::TARGET_ADD => out.push(self.m.input(o, 0)),
            op::EXTRACT => {
                let idx = self.m.input(o, 1);
                if !plan.affine_iv.contains_key(&idx) {
                    out.push(idx);
                }
            }
            op::IF => {
                out.push(self.m.input(o, 0));
                if o.n_out > 0 {
                    for r_idx in 0..2 {
                        let r = self.m.region_of(o, r_idx);
                        for &roi in &self.m.regions[r as usize].ops {
                            let ro = &self.m.ops[roi as usize];
                            if ro.kind == op::YIELD {
                                for k in 0..ro.n_in as usize {
                                    out.push(self.m.input(ro, k));
                                }
                            } else {
                                self.collect_simd_val_inputs(roi, plan, out);
                            }
                        }
                    }
                }
            }
            op::ADJ_ACCUM => match o.sub {
                adj::WHOLE | adj::ASSIGN => out.push(self.m.input(o, 1)),
                adj::LP => {}
                adj::SELECT_ROUTE => {
                    out.push(self.m.input(o, 1));
                    out.push(self.m.input(o, 2));
                }
                adj::INDEX => {
                    out.push(self.m.input(o, 1));
                    let idx = self.m.input(o, 2);
                    if !plan.affine_iv.contains_key(&idx) {
                        out.push(idx);
                    }
                }
                adj::UNARY_RULE => {
                    for k in 1..4 {
                        out.push(self.m.input(o, k));
                    }
                }
                adj::BINARY_RULE => {
                    for k in 2..6 {
                        out.push(self.m.input(o, k));
                    }
                }
                adj::TERNARY_RULE => {
                    for k in 3..8 {
                        out.push(self.m.input(o, k));
                    }
                }
                _ => {}
            },
            _ => {
                for k in 0..o.n_in as usize {
                    out.push(self.m.input(o, k));
                }
            }
        }
    }

    /// Partition body ops into fuseable register runs separated by barriers
    /// (`BLOCK_*` callouts, `CAST_TO_I32`, indirect `EXTRACT`, `CHECK_INDEX`,
    /// reject-only `IF`, `LGAMMA`/`LOG1P_EXP` pullbacks), and compute the
    /// exact subset of `plan.val_tiles` that must materialize into 512-byte
    /// stack tiles.
    fn plan_block_simd_stages(
        &self,
        ops: &[u32],
        iv_val: u32,
        plan: &BlockSimdPlan,
    ) -> (Vec<SimdStage>, HashSet<u32>) {
        let mut stages: Vec<SimdStage> = Vec::new();
        let mut cur_run: Vec<u32> = Vec::new();
        let flush_run = |cur: &mut Vec<u32>, stages: &mut Vec<SimdStage>, ops_slice: &[Op]| {
            let has_work = cur.iter().any(|&oi| {
                !matches!(
                    ops_slice[oi as usize].kind,
                    op::CONST | op::YIELD | op::TARGET_ADD
                )
            });
            if has_work {
                stages.push(SimdStage::Run(std::mem::take(cur)));
            } else {
                cur.clear();
            }
        };
        for &oi in ops {
            if self.is_fuseable_simd_op(oi, plan) {
                cur_run.push(oi);
            } else {
                flush_run(&mut cur_run, &mut stages, &self.m.ops);
                stages.push(SimdStage::Barrier(oi));
            }
        }
        flush_run(&mut cur_run, &mut stages, &self.m.ops);

        let mut def_stage: HashMap<u32, usize> = HashMap::default();
        let mut live_tiles: HashSet<u32> = HashSet::default();
        for (s_idx, st) in stages.iter().enumerate() {
            match st {
                SimdStage::Run(run_ops) => {
                    for &oi in run_ops {
                        let o = &self.m.ops[oi as usize];
                        for k in 0..o.n_out as usize {
                            def_stage.insert(self.m.output(o, k), s_idx);
                        }
                        if o.kind == op::IF && o.n_out > 0 {
                            for r_idx in 0..2 {
                                let r = self.m.region_of(o, r_idx);
                                for &roi in &self.m.regions[r as usize].ops {
                                    let ro = &self.m.ops[roi as usize];
                                    for k in 0..ro.n_out as usize {
                                        def_stage.insert(self.m.output(ro, k), s_idx);
                                    }
                                }
                            }
                        }
                    }
                }
                SimdStage::Barrier(oi) => {
                    let o = &self.m.ops[*oi as usize];
                    for k in 0..o.n_out as usize {
                        let y = self.m.output(o, k);
                        def_stage.insert(y, s_idx);
                        live_tiles.insert(y);
                    }
                }
            }
        }

        // Values consumed by post-body TargetAdd flushes need stack tiles.
        for &(v, _) in &plan.target_adds {
            if def_stage.contains_key(&v) || v == iv_val {
                live_tiles.insert(v);
            }
        }
        // Values consumed across stage boundaries (or IV if used non-affinely) need stack tiles.
        let mut inps: Vec<u32> = Vec::new();
        for (s_idx, st) in stages.iter().enumerate() {
            inps.clear();
            match st {
                SimdStage::Run(run_ops) => {
                    for &oi in run_ops {
                        self.collect_simd_val_inputs(oi, plan, &mut inps);
                    }
                }
                SimdStage::Barrier(oi) => {
                    self.collect_simd_val_inputs(*oi, plan, &mut inps);
                }
            }
            for &v in &inps {
                if v == iv_val {
                    live_tiles.insert(v);
                } else if let Some(&ds) = def_stage.get(&v) {
                    if ds != s_idx {
                        live_tiles.insert(v);
                    }
                }
            }
        }
        (stages, live_tiles)
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_block_simd_stages(
        &mut self,
        stages: &[SimdStage],
        plan: &BlockSimdPlan,
        val_slots: &HashMap<u32, cranelift_codegen::ir::StackSlot>,
        cell_slots: &HashMap<i64, cranelift_codegen::ir::StackSlot>,
        shadow_slots: &[cranelift_codegen::ir::StackSlot],
        shadow_any_taken: &[Option<Variable>],
        shadow_mask_slots: &[Option<cranelift_codegen::ir::StackSlot>],
        shadow_idx: &HashMap<(u32, u8), usize>,
        scratch_a: cranelift_codegen::ir::StackSlot,
        scratch_b: cranelift_codegen::ir::StackSlot,
        base_iv: Value,
        cold_replay: Block,
        block_n: i64,
    ) -> Result<(), Fail> {
        for st in stages {
            match st {
                SimdStage::Run(run_ops) => {
                    self.emit_block_simd_fused_run(
                        run_ops,
                        plan,
                        val_slots,
                        cell_slots,
                        shadow_slots,
                        shadow_any_taken,
                        shadow_mask_slots,
                        shadow_idx,
                        base_iv,
                        block_n,
                    )?;
                }
                SimdStage::Barrier(oi) => {
                    self.emit_block_simd_barrier(
                        *oi,
                        plan,
                        val_slots,
                        cell_slots,
                        shadow_slots,
                        shadow_any_taken,
                        shadow_mask_slots,
                        shadow_idx,
                        scratch_a,
                        scratch_b,
                        base_iv,
                        cold_replay,
                        block_n,
                    )?;
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_block_simd_fused_run(
        &mut self,
        run_ops: &[u32],
        plan: &BlockSimdPlan,
        val_slots: &HashMap<u32, cranelift_codegen::ir::StackSlot>,
        cell_slots: &HashMap<i64, cranelift_codegen::ir::StackSlot>,
        shadow_slots: &[cranelift_codegen::ir::StackSlot],
        shadow_any_taken: &[Option<Variable>],
        shadow_mask_slots: &[Option<cranelift_codegen::ir::StackSlot>],
        shadow_idx: &HashMap<(u32, u8), usize>,
        base_iv: Value,
        block_n: i64,
    ) -> Result<(), Fail> {
        // Precompute loop-invariant pointers and splatted constants/outer scalars.
        let mut outer_splats: HashMap<u32, Value> = HashMap::default();
        let mut val_ptrs: HashMap<u32, Value> = HashMap::default();
        let mut cell_ptrs: HashMap<i64, Value> = HashMap::default();
        let mut affine_extract_bases: HashMap<u32, Value> = HashMap::default();
        let mut affine_adj_idx_bases: HashMap<u32, Value> = HashMap::default();
        let mut adj_dst_ptrs: HashMap<(u32, u8), Value> = HashMap::default();
        let mut mask_ptrs: HashMap<(u32, u8), Value> = HashMap::default();
        let mut lp_seed_x2: Option<Value> = None;

        let mut inps: Vec<u32> = Vec::new();
        for &oi in run_ops {
            let o = self.m.ops[oi as usize];
            inps.clear();
            self.collect_simd_val_inputs(oi, plan, &mut inps);
            for &v in &inps {
                if let Some(&c) = plan.const_vals.get(&v) {
                    outer_splats.entry(v).or_insert_with(|| {
                        let s = self.fconst(c);
                        self.b.ins().splat(F64X2, s)
                    });
                } else if !plan.body_vals.contains(&v) {
                    outer_splats.entry(v).or_insert_with(|| {
                        let vm = self.vm(v);
                        let s = self.ld(vm, Ix::C(0));
                        self.b.ins().splat(F64X2, s)
                    });
                } else if let Some(&slot) = val_slots.get(&v) {
                    val_ptrs
                        .entry(v)
                        .or_insert_with(|| self.b.ins().stack_addr(PTR, slot, 0));
                }
            }
            for k in 0..o.n_out as usize {
                let y = self.m.output(&o, k);
                if let Some(&slot) = val_slots.get(&y) {
                    val_ptrs
                        .entry(y)
                        .or_insert_with(|| self.b.ins().stack_addr(PTR, slot, 0));
                }
            }
            if o.kind == op::IF && o.n_out > 0 {
                for r_idx in 0..2 {
                    let r = self.m.region_of(&o, r_idx);
                    for &roi in &self.m.regions[r as usize].ops {
                        let ro = &self.m.ops[roi as usize];
                        for k in 0..ro.n_out as usize {
                            let y = self.m.output(ro, k);
                            if let Some(&slot) = val_slots.get(&y) {
                                val_ptrs
                                    .entry(y)
                                    .or_insert_with(|| self.b.ins().stack_addr(PTR, slot, 0));
                            }
                        }
                    }
                }
            }
            match o.kind {
                op::EXTRACT => {
                    let base = self.m.input(&o, 0);
                    let idx = self.m.input(&o, 1);
                    let (off, wrapped) = plan.affine_iv[&idx];
                    let bm = self.vm(base);
                    let first = self.affine_first(base_iv, off, wrapped);
                    let (src_ptr, disp0) = self.addr(bm, Ix::D(first));
                    let src_base = if disp0 == 0 {
                        src_ptr
                    } else {
                        self.b.ins().iadd_imm_s(src_ptr, disp0 as i64)
                    };
                    affine_extract_bases.insert(oi, src_base);
                }
                op::ADJ_ZERO | op::ADJ_READ => {
                    let off = self.adj_offset(self.m.input(&o, 0)).unwrap();
                    let slot = cell_slots[&off];
                    cell_ptrs
                        .entry(off)
                        .or_insert_with(|| self.b.ins().stack_addr(PTR, slot, 0));
                }
                op::ADJ_ACCUM => match o.sub {
                    adj::WHOLE | adj::ASSIGN | adj::LP | adj::SELECT_ROUTE | adj::UNARY_RULE => {
                        let dst = self.m.input(&o, 0);
                        let cp = self.block_simd_cell_ptr(
                            oi,
                            0,
                            dst,
                            cell_slots,
                            shadow_slots,
                            shadow_idx,
                        );
                        adj_dst_ptrs.insert((oi, 0), cp);
                        if o.sub == adj::LP && lp_seed_x2.is_none() {
                            let seed =
                                self.b
                                    .ins()
                                    .load(F64, mem(), self.frame, self.o.lp_adj as i32);
                            lp_seed_x2 = Some(self.b.ins().splat(F64X2, seed));
                        }
                        if o.sub == adj::SELECT_ROUTE {
                            if let Some(ms) =
                                shadow_idx.get(&(oi, 0)).and_then(|&k| shadow_mask_slots[k])
                            {
                                mask_ptrs.insert((oi, 0), self.b.ins().stack_addr(PTR, ms, 0));
                            }
                        }
                    }
                    adj::INDEX => {
                        let dst = self.m.input(&o, 0);
                        let idx = self.m.input(&o, 2);
                        let c = self.cell(oi, &o, dst)?;
                        let (off, wrapped) = plan.affine_iv[&idx];
                        let first = self.affine_first(base_iv, off, wrapped);
                        let (dst_p, disp0) = self.addr(c, Ix::D(first));
                        let dst_base = if disp0 == 0 {
                            dst_p
                        } else {
                            self.b.ins().iadd_imm_s(dst_p, disp0 as i64)
                        };
                        affine_adj_idx_bases.insert(oi, dst_base);
                    }
                    adj::BINARY_RULE => {
                        let act_a = (o.aux >> 16) & 1 != 0;
                        let act_b = (o.aux >> 17) & 1 != 0;
                        if act_a {
                            let cp = self.block_simd_cell_ptr(
                                oi,
                                0,
                                self.m.input(&o, 0),
                                cell_slots,
                                shadow_slots,
                                shadow_idx,
                            );
                            adj_dst_ptrs.insert((oi, 0), cp);
                        }
                        if act_b {
                            let cp = self.block_simd_cell_ptr(
                                oi,
                                1,
                                self.m.input(&o, 1),
                                cell_slots,
                                shadow_slots,
                                shadow_idx,
                            );
                            adj_dst_ptrs.insert((oi, 1), cp);
                        }
                    }
                    adj::TERNARY_RULE => {
                        for k in 0..3u8 {
                            if (o.aux >> (16 + k)) & 1 != 0 {
                                let cp = self.block_simd_cell_ptr(
                                    oi,
                                    k,
                                    self.m.input(&o, k as usize),
                                    cell_slots,
                                    shadow_slots,
                                    shadow_idx,
                                );
                                adj_dst_ptrs.insert((oi, k), cp);
                            }
                        }
                    }
                    _ => {}
                },
                _ => {}
            }
        }

        let zero_v = self.fconst(0.0);
        let zero_x2 = self.b.ins().splat(F64X2, zero_v);
        let nz_v = self.fconst(-0.0);
        let nz_x2 = self.b.ins().splat(F64X2, nz_v);
        let one_v = self.fconst(1.0);
        let one_x2 = self.b.ins().splat(F64X2, one_v);
        let two_v = self.fconst(2.0);
        let two_x2 = self.b.ins().splat(F64X2, two_v);
        let inf_v = self.fconst(f64::INFINITY);
        let inf_x2 = self.b.ins().splat(F64X2, inf_v);
        let consts = FusedSimdConsts {
            zero_x2,
            nz_x2,
            one_x2,
            two_x2,
            inf_x2,
            lp_seed_x2,
        };
        let nbytes = self.iconst(block_n * 8);
        self.step_loop(nbytes, 32, &mut |l, boff| {
            let Ix::D(boff) = boff else { unreachable!() };
            for disp in [0i32, 16i32] {
                let mut reg_vals: HashMap<u32, Value> = HashMap::default();
                l.emit_fused_simd_lane_ops(
                    run_ops,
                    boff,
                    disp,
                    &mut reg_vals,
                    &outer_splats,
                    &val_ptrs,
                    &cell_ptrs,
                    &affine_extract_bases,
                    &affine_adj_idx_bases,
                    &adj_dst_ptrs,
                    &mask_ptrs,
                    shadow_any_taken,
                    shadow_idx,
                    &consts,
                );
            }
            Ok(())
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_fused_simd_lane_ops(
        &mut self,
        ops: &[u32],
        boff: Value,
        disp: i32,
        reg_vals: &mut HashMap<u32, Value>,
        outer_splats: &HashMap<u32, Value>,
        val_ptrs: &HashMap<u32, Value>,
        cell_ptrs: &HashMap<i64, Value>,
        affine_extract_bases: &HashMap<u32, Value>,
        affine_adj_idx_bases: &HashMap<u32, Value>,
        adj_dst_ptrs: &HashMap<(u32, u8), Value>,
        mask_ptrs: &HashMap<(u32, u8), Value>,
        shadow_any_taken: &[Option<Variable>],
        shadow_idx: &HashMap<(u32, u8), usize>,
        c: &FusedSimdConsts,
    ) {
        let get_x2 = |l: &mut Self, v: u32, reg_vals: &HashMap<u32, Value>| -> Value {
            if let Some(&rv) = reg_vals.get(&v) {
                rv
            } else if let Some(&sv) = outer_splats.get(&v) {
                sv
            } else {
                let sp = l.b.ins().iadd(val_ptrs[&v], boff);
                l.b.ins().load(F64X2, mem().with_aligned(true), sp, disp)
            }
        };
        let put_x2 = |l: &mut Self, y: u32, yv: Value, reg_vals: &mut HashMap<u32, Value>| {
            reg_vals.insert(y, yv);
            if let Some(&dp_base) = val_ptrs.get(&y) {
                let dp = l.b.ins().iadd(dp_base, boff);
                l.b.ins().store(mem().with_aligned(true), yv, dp, disp);
            }
        };

        for &oi in ops {
            let o = self.m.ops[oi as usize];
            match o.kind {
                op::CONST | op::YIELD | op::TARGET_ADD => {}
                op::UNARY => {
                    let x = self.m.input(&o, 0);
                    let y = self.m.output(&o, 0);
                    let xv = get_x2(self, x, reg_vals);
                    let yv = match o.sub {
                        un::NEG => self.b.ins().fneg(xv),
                        un::INEG => self.simd_i32_neg(xv),
                        un::FABS => self.b.ins().fabs(xv),
                        un::SQRT => self.b.ins().sqrt(xv),
                        un::SQUARE => self.b.ins().fmul(xv, xv),
                        un::INV => self.b.ins().fdiv(c.one_x2, xv),
                        un::NOT => {
                            let m = self.b.ins().fcmp(FloatCC::Equal, xv, c.zero_x2);
                            self.simd_bitselect(m, c.one_x2, c.zero_x2)
                        }
                        _ => unreachable!(),
                    };
                    put_x2(self, y, yv, reg_vals);
                }
                op::BINARY => {
                    let a = self.m.input(&o, 0);
                    let b = self.m.input(&o, 1);
                    let y = self.m.output(&o, 0);
                    let av = get_x2(self, a, reg_vals);
                    let bv = get_x2(self, b, reg_vals);
                    let yv = match o.sub {
                        bin::ADD => self.b.ins().fadd(av, bv),
                        bin::SUB => self.b.ins().fsub(av, bv),
                        bin::MUL => self.b.ins().fmul(av, bv),
                        bin::IADD | bin::ISUB | bin::IMUL => self.simd_i32_binary(o.sub, av, bv),
                        bin::DIV => self.b.ins().fdiv(av, bv),
                        bin::AND => {
                            let ma = self.b.ins().fcmp(FloatCC::NotEqual, av, c.zero_x2);
                            let mb = self.b.ins().fcmp(FloatCC::NotEqual, bv, c.zero_x2);
                            let m = self.b.ins().band(ma, mb);
                            self.simd_bitselect(m, c.one_x2, c.zero_x2)
                        }
                        bin::OR => {
                            let ma = self.b.ins().fcmp(FloatCC::NotEqual, av, c.zero_x2);
                            let mb = self.b.ins().fcmp(FloatCC::NotEqual, bv, c.zero_x2);
                            let m = self.b.ins().bor(ma, mb);
                            self.simd_bitselect(m, c.one_x2, c.zero_x2)
                        }
                        _ => unreachable!(),
                    };
                    put_x2(self, y, yv, reg_vals);
                }
                op::TERNARY => {
                    let a = self.m.input(&o, 0);
                    let b = self.m.input(&o, 1);
                    let cc = self.m.input(&o, 2);
                    let y = self.m.output(&o, 0);
                    let mut av = get_x2(self, a, reg_vals);
                    let bv = get_x2(self, b, reg_vals);
                    let mut cv = get_x2(self, cc, reg_vals);
                    let contracted = o.aux & FMA_CONTRACTED != 0;
                    if contracted && (o.aux & FMA_NEG_PRODUCT != 0) {
                        av = self.b.ins().fneg(av);
                    }
                    if contracted && (o.aux & FMA_NEG_ADDEND != 0) {
                        cv = self.b.ins().fneg(cv);
                    }
                    let yv = if self.native_fma {
                        self.b.ins().fma(av, bv, cv)
                    } else {
                        let p = self.b.ins().fmul(av, bv);
                        self.b.ins().fadd(p, cv)
                    };
                    put_x2(self, y, yv, reg_vals);
                }
                op::CMP => {
                    let a = self.m.input(&o, 0);
                    let b = self.m.input(&o, 1);
                    let y = self.m.output(&o, 0);
                    let av = get_x2(self, a, reg_vals);
                    let bv = get_x2(self, b, reg_vals);
                    let cc = match o.sub {
                        cmp::LT => FloatCC::LessThan,
                        cmp::LE => FloatCC::LessThanOrEqual,
                        cmp::GT => FloatCC::GreaterThan,
                        cmp::GE => FloatCC::GreaterThanOrEqual,
                        cmp::EQ => FloatCC::Equal,
                        _ => FloatCC::NotEqual,
                    };
                    let m = self.b.ins().fcmp(cc, av, bv);
                    let yv = self.simd_bitselect(m, c.one_x2, c.zero_x2);
                    put_x2(self, y, yv, reg_vals);
                }
                op::SELECT => {
                    let cond = self.m.input(&o, 0);
                    let t = self.m.input(&o, 1);
                    let f = self.m.input(&o, 2);
                    let y = self.m.output(&o, 0);
                    let cv = get_x2(self, cond, reg_vals);
                    let tv = get_x2(self, t, reg_vals);
                    let fv = get_x2(self, f, reg_vals);
                    let m = self.b.ins().fcmp(FloatCC::NotEqual, cv, c.zero_x2);
                    let yv = self.simd_bitselect(m, tv, fv);
                    put_x2(self, y, yv, reg_vals);
                }
                op::CAST => {
                    let x = self.m.input(&o, 0);
                    let y = self.m.output(&o, 0);
                    let xv = get_x2(self, x, reg_vals);
                    let yv = match o.sub {
                        CAST_TO_F64 => xv,
                        CAST_TO_I1 => {
                            let m = self.b.ins().fcmp(FloatCC::NotEqual, xv, c.zero_x2);
                            self.simd_bitselect(m, c.one_x2, c.zero_x2)
                        }
                        _ => unreachable!(),
                    };
                    put_x2(self, y, yv, reg_vals);
                }
                op::EXTRACT => {
                    let y = self.m.output(&o, 0);
                    let sp = self.b.ins().iadd(affine_extract_bases[&oi], boff);
                    let yv = self
                        .b
                        .ins()
                        .load(F64X2, mem().with_aligned(false), sp, disp);
                    put_x2(self, y, yv, reg_vals);
                }
                op::IF => {
                    // Pure value-producing If: evaluate both arms in registers and bitselect yields.
                    let cond = self.m.input(&o, 0);
                    let rt = self.m.region_of(&o, 0);
                    let re = self.m.region_of(&o, 1);
                    let tops = self.m.regions[rt as usize].ops.clone();
                    let eops = self.m.regions[re as usize].ops.clone();
                    self.emit_fused_simd_lane_ops(
                        &tops,
                        boff,
                        disp,
                        reg_vals,
                        outer_splats,
                        val_ptrs,
                        cell_ptrs,
                        affine_extract_bases,
                        affine_adj_idx_bases,
                        adj_dst_ptrs,
                        mask_ptrs,
                        shadow_any_taken,
                        shadow_idx,
                        c,
                    );
                    self.emit_fused_simd_lane_ops(
                        &eops,
                        boff,
                        disp,
                        reg_vals,
                        outer_splats,
                        val_ptrs,
                        cell_ptrs,
                        affine_extract_bases,
                        affine_adj_idx_bases,
                        adj_dst_ptrs,
                        mask_ptrs,
                        shadow_any_taken,
                        shadow_idx,
                        c,
                    );
                    let yt = self.m.ops[*tops.last().unwrap() as usize];
                    let ye = self.m.ops[*eops.last().unwrap() as usize];
                    let cv = get_x2(self, cond, reg_vals);
                    let m = self.b.ins().fcmp(FloatCC::NotEqual, cv, c.zero_x2);
                    for k in 0..o.n_out as usize {
                        let tval = get_x2(self, self.m.input(&yt, k), reg_vals);
                        let eval = get_x2(self, self.m.input(&ye, k), reg_vals);
                        let yv = self.simd_bitselect(m, tval, eval);
                        put_x2(self, self.m.output(&o, k), yv, reg_vals);
                    }
                }
                op::ADJ_ZERO => {
                    let off = self.adj_offset(self.m.input(&o, 0)).unwrap();
                    let p = self.b.ins().iadd(cell_ptrs[&off], boff);
                    self.b
                        .ins()
                        .store(mem().with_aligned(true), c.zero_x2, p, disp);
                }
                op::ADJ_READ => {
                    let off = self.adj_offset(self.m.input(&o, 0)).unwrap();
                    let y = self.m.output(&o, 0);
                    let sp = self.b.ins().iadd(cell_ptrs[&off], boff);
                    let yv = self.b.ins().load(F64X2, mem().with_aligned(true), sp, disp);
                    put_x2(self, y, yv, reg_vals);
                }
                op::ADJ_ACCUM => match o.sub {
                    adj::WHOLE | adj::ASSIGN => {
                        let val = self.m.input(&o, 1);
                        let vv = get_x2(self, val, reg_vals);
                        let p = self.b.ins().iadd(adj_dst_ptrs[&(oi, 0)], boff);
                        let out = if o.sub == adj::ASSIGN {
                            vv
                        } else {
                            let cur = self.b.ins().load(F64X2, mem().with_aligned(true), p, disp);
                            self.b.ins().fadd(cur, vv)
                        };
                        self.b.ins().store(mem().with_aligned(true), out, p, disp);
                    }
                    adj::LP => {
                        let p = self.b.ins().iadd(adj_dst_ptrs[&(oi, 0)], boff);
                        let cur = self.b.ins().load(F64X2, mem().with_aligned(true), p, disp);
                        let out = self.b.ins().fadd(cur, c.lp_seed_x2.unwrap());
                        self.b.ins().store(mem().with_aligned(true), out, p, disp);
                    }
                    adj::SELECT_ROUTE => {
                        let cond = self.m.input(&o, 1);
                        let seed = self.m.input(&o, 2);
                        let cv = get_x2(self, cond, reg_vals);
                        let sv = get_x2(self, seed, reg_vals);
                        let cc = if o.aux != 0 {
                            FloatCC::NotEqual
                        } else {
                            FloatCC::Equal
                        };
                        let m = self.b.ins().fcmp(cc, cv, c.zero_x2);
                        let d = self.simd_bitselect(m, sv, c.nz_x2);
                        let p = self.b.ins().iadd(adj_dst_ptrs[&(oi, 0)], boff);
                        let cur = self.b.ins().load(F64X2, mem().with_aligned(true), p, disp);
                        let out = self.b.ins().fadd(cur, d);
                        self.b.ins().store(mem().with_aligned(true), out, p, disp);
                        if let Some(av) =
                            shadow_idx.get(&(oi, 0)).and_then(|&k| shadow_any_taken[k])
                        {
                            let cur_a = self.b.use_var(av);
                            let next_a = self.b.ins().bor(cur_a, m);
                            self.b.def_var(av, next_a);
                        }
                        if let Some(&mp) = mask_ptrs.get(&(oi, 0)) {
                            let ma = self.b.ins().iadd(mp, boff);
                            self.b.ins().store(mem().with_aligned(true), m, ma, disp);
                        }
                    }
                    adj::INDEX => {
                        let val = self.m.input(&o, 1);
                        let vv = get_x2(self, val, reg_vals);
                        let dp = self.b.ins().iadd(affine_adj_idx_bases[&oi], boff);
                        let cur = self
                            .b
                            .ins()
                            .load(F64X2, mem().with_aligned(false), dp, disp);
                        let out = self.b.ins().fadd(cur, vv);
                        self.b.ins().store(mem().with_aligned(false), out, dp, disp);
                    }
                    adj::UNARY_RULE => {
                        let uop = (o.aux & 0xFFFF) as u16;
                        if matches!(
                            uop,
                            un::FLOOR
                                | un::CEIL
                                | un::TRUNC
                                | un::ROUND
                                | un::INEG
                                | un::NOT
                                | un::IABS
                        ) {
                            continue;
                        }
                        let (x, y, seed) = (
                            self.m.input(&o, 1),
                            self.m.input(&o, 2),
                            self.m.input(&o, 3),
                        );
                        let t = get_x2(self, seed, reg_vals);
                        let p = self.b.ins().iadd(adj_dst_ptrs[&(oi, 0)], boff);
                        let cur = self.b.ins().load(F64X2, mem().with_aligned(true), p, disp);
                        let next = match uop {
                            un::NEG => self.b.ins().fsub(cur, t),
                            un::EXP => {
                                let yv = get_x2(self, y, reg_vals);
                                let d = self.b.ins().fmul(t, yv);
                                self.b.ins().fadd(cur, d)
                            }
                            un::LOG => {
                                let xv = get_x2(self, x, reg_vals);
                                let d = self.b.ins().fdiv(t, xv);
                                self.b.ins().fadd(cur, d)
                            }
                            un::LOG1P => {
                                let xv = get_x2(self, x, reg_vals);
                                let den = self.b.ins().fadd(c.one_x2, xv);
                                let d = self.b.ins().fdiv(t, den);
                                self.b.ins().fadd(cur, d)
                            }
                            un::LOG1M => {
                                let xv = get_x2(self, x, reg_vals);
                                let den = self.b.ins().fsub(xv, c.one_x2);
                                let d = self.b.ins().fdiv(t, den);
                                self.b.ins().fadd(cur, d)
                            }
                            un::SQRT => {
                                let yv = get_x2(self, y, reg_vals);
                                let nz = self.b.ins().fcmp(FloatCC::NotEqual, yv, c.zero_x2);
                                let den = self.b.ins().fmul(c.two_x2, yv);
                                let q = self.b.ins().fdiv(t, den);
                                let d = self.simd_bitselect(nz, q, c.zero_x2);
                                self.b.ins().fadd(cur, d)
                            }
                            un::SQUARE => {
                                let xv = get_x2(self, x, reg_vals);
                                let t2 = self.b.ins().fmul(t, c.two_x2);
                                let d = self.b.ins().fmul(t2, xv);
                                self.b.ins().fadd(cur, d)
                            }
                            un::INV => {
                                let xv = get_x2(self, x, reg_vals);
                                let x2 = self.b.ins().fmul(xv, xv);
                                let ax2 = self.b.ins().fabs(x2);
                                let fin = self.b.ins().fcmp(FloatCC::LessThan, ax2, c.inf_x2);
                                let nz = self.b.ins().fcmp(FloatCC::NotEqual, x2, c.zero_x2);
                                let ok = self.b.ins().band(fin, nz);
                                let q1 = self.b.ins().fdiv(t, x2);
                                let tx = self.b.ins().fdiv(t, xv);
                                let q2 = self.b.ins().fdiv(tx, xv);
                                let q = self.simd_bitselect(ok, q1, q2);
                                let d = self.b.ins().fneg(q);
                                self.b.ins().fadd(cur, d)
                            }
                            un::FABS => {
                                let xv = get_x2(self, x, reg_vals);
                                let nan = self.b.ins().fcmp(FloatCC::Unordered, xv, xv);
                                let pos = self.b.ins().fcmp(FloatCC::GreaterThan, xv, c.zero_x2);
                                let neg = self.b.ins().fcmp(FloatCC::LessThan, xv, c.zero_x2);
                                let nt = self.b.ins().fneg(t);
                                let d = self.simd_bitselect(neg, nt, c.zero_x2);
                                let d = self.simd_bitselect(pos, t, d);
                                let sum = self.b.ins().fadd(cur, d);
                                self.simd_bitselect(nan, xv, sum)
                            }
                            _ => unreachable!(),
                        };
                        self.b.ins().store(mem().with_aligned(true), next, p, disp);
                    }
                    adj::BINARY_RULE => {
                        let bop = (o.aux & 0xFFFF) as u16;
                        if !matches!(bop, bin::ADD | bin::SUB | bin::MUL | bin::DIV) {
                            continue;
                        }
                        let (a, b, y, seed) = (
                            self.m.input(&o, 2),
                            self.m.input(&o, 3),
                            self.m.input(&o, 4),
                            self.m.input(&o, 5),
                        );
                        let t = get_x2(self, seed, reg_vals);
                        let av = get_x2(self, a, reg_vals);
                        let bv = get_x2(self, b, reg_vals);
                        let (pa, pb) = match bop {
                            bin::ADD => (t, t),
                            bin::SUB => (t, self.b.ins().fneg(t)),
                            bin::MUL => (self.b.ins().fmul(t, bv), self.b.ins().fmul(t, av)),
                            bin::DIV => {
                                let da_ = self.b.ins().fdiv(t, bv);
                                let db_ = if o.law == DIV_SAFE_GROUPING {
                                    let yv = get_x2(self, y, reg_vals);
                                    let ny = self.b.ins().fneg(yv);
                                    self.b.ins().fmul(ny, da_)
                                } else {
                                    let b2 = self.b.ins().fmul(bv, bv);
                                    let ab2 = self.b.ins().fabs(b2);
                                    let fin = self.b.ins().fcmp(FloatCC::LessThan, ab2, c.inf_x2);
                                    let nz = self.b.ins().fcmp(FloatCC::NotEqual, b2, c.zero_x2);
                                    let ok = self.b.ins().band(fin, nz);
                                    let ua = self.b.ins().fmul(t, av);
                                    let nua = self.b.ins().fneg(ua);
                                    let p1 = self.b.ins().fdiv(nua, b2);
                                    let nda = self.b.ins().fneg(da_);
                                    let ab = self.b.ins().fdiv(av, bv);
                                    let p2 = self.b.ins().fmul(nda, ab);
                                    self.simd_bitselect(ok, p1, p2)
                                };
                                (da_, db_)
                            }
                            _ => unreachable!(),
                        };
                        if let Some(&cp) = adj_dst_ptrs.get(&(oi, 0)) {
                            let p = self.b.ins().iadd(cp, boff);
                            let cur = self.b.ins().load(F64X2, mem().with_aligned(true), p, disp);
                            let out = self.b.ins().fadd(cur, pa);
                            self.b.ins().store(mem().with_aligned(true), out, p, disp);
                        }
                        if let Some(&cp) = adj_dst_ptrs.get(&(oi, 1)) {
                            let p = self.b.ins().iadd(cp, boff);
                            let cur = self.b.ins().load(F64X2, mem().with_aligned(true), p, disp);
                            let out = if bop == bin::SUB {
                                self.b.ins().fsub(cur, t)
                            } else {
                                self.b.ins().fadd(cur, pb)
                            };
                            self.b.ins().store(mem().with_aligned(true), out, p, disp);
                        }
                    }
                    adj::TERNARY_RULE => {
                        let (a, b, seed) = (
                            self.m.input(&o, 3),
                            self.m.input(&o, 4),
                            self.m.input(&o, 7),
                        );
                        let neg_p = o.aux & RULE_NEG_PRODUCT != 0;
                        let neg_c = o.aux & RULE_NEG_ADDEND != 0;
                        let t = get_x2(self, seed, reg_vals);
                        let tp = if neg_p { self.b.ins().fneg(t) } else { t };
                        if let Some(&cp) = adj_dst_ptrs.get(&(oi, 0)) {
                            let bv = get_x2(self, b, reg_vals);
                            let d = self.b.ins().fmul(tp, bv);
                            let p = self.b.ins().iadd(cp, boff);
                            let cur = self.b.ins().load(F64X2, mem().with_aligned(true), p, disp);
                            let out = self.b.ins().fadd(cur, d);
                            self.b.ins().store(mem().with_aligned(true), out, p, disp);
                        }
                        if let Some(&cp) = adj_dst_ptrs.get(&(oi, 1)) {
                            let av = get_x2(self, a, reg_vals);
                            let d = self.b.ins().fmul(tp, av);
                            let p = self.b.ins().iadd(cp, boff);
                            let cur = self.b.ins().load(F64X2, mem().with_aligned(true), p, disp);
                            let out = self.b.ins().fadd(cur, d);
                            self.b.ins().store(mem().with_aligned(true), out, p, disp);
                        }
                        if let Some(&cp) = adj_dst_ptrs.get(&(oi, 2)) {
                            let p = self.b.ins().iadd(cp, boff);
                            let cur = self.b.ins().load(F64X2, mem().with_aligned(true), p, disp);
                            let out = if neg_c {
                                self.b.ins().fsub(cur, t)
                            } else {
                                self.b.ins().fadd(cur, t)
                            };
                            self.b.ins().store(mem().with_aligned(true), out, p, disp);
                        }
                    }
                    _ => unreachable!(),
                },
                _ => unreachable!(),
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_block_simd_barrier(
        &mut self,
        oi: u32,
        plan: &BlockSimdPlan,
        val_slots: &HashMap<u32, cranelift_codegen::ir::StackSlot>,
        cell_slots: &HashMap<i64, cranelift_codegen::ir::StackSlot>,
        shadow_slots: &[cranelift_codegen::ir::StackSlot],
        _shadow_any_taken: &[Option<Variable>],
        _shadow_mask_slots: &[Option<cranelift_codegen::ir::StackSlot>],
        shadow_idx: &HashMap<(u32, u8), usize>,
        scratch_a: cranelift_codegen::ir::StackSlot,
        scratch_b: cranelift_codegen::ir::StackSlot,
        _base_iv: Value,
        cold_replay: Block,
        block_n: i64,
    ) -> Result<(), Fail> {
        let n512 = self.iconst(block_n * 8);
        let o = self.m.ops[oi as usize];
        match o.kind {
            op::UNARY => {
                let x = self.m.input(&o, 0);
                let y = self.m.output(&o, 0);
                let dst_ptr = self.b.ins().stack_addr(PTR, val_slots[&y], 0);
                if !plan.body_vals.contains(&x) {
                    let vm = self.vm(x);
                    let xs = self.ld(vm, Ix::C(0));
                    let ys = match o.sub {
                        un::LOG => self.call_un(fns::LOG, xs),
                        un::EXP => self.call_un(fns::EXP, xs),
                        un::LOG1P => self.call_un(fns::LOG1P, xs),
                        un::LGAMMA => self.call_un(fns::LGAMMA, xs),
                        un::ERFC => self.call_un(fns::ERFC, xs),
                        _ => {
                            let code = o.sub as i64 | ((o.aux as i64 & 0xFFFF) << 16);
                            self.call_value(fns::UNARY_VALUE, code, &[xs])
                        }
                    };
                    let yv = self.b.ins().splat(F64X2, ys);
                    self.step_loop(n512, 32, &mut |l, boff| {
                        let Ix::D(boff) = boff else { unreachable!() };
                        let dp = l.b.ins().iadd(dst_ptr, boff);
                        l.b.ins().store(mem().with_aligned(true), yv, dp, 0);
                        l.b.ins().store(mem().with_aligned(true), yv, dp, 16);
                        Ok(())
                    })?;
                } else {
                    let src_ptr =
                        self.block_simd_materialize(x, plan, val_slots, scratch_a, block_n)?;
                    let fid = match o.sub {
                        un::LOG => fns::BLOCK_LOG,
                        un::EXP => fns::BLOCK_EXP,
                        un::LOG1P => fns::BLOCK_LOG1P,
                        un::LOG1M => fns::BLOCK_LOG1M,
                        un::LGAMMA => fns::BLOCK_LGAMMA,
                        un::DIGAMMA => fns::BLOCK_DIGAMMA,
                        un::ERFC => fns::BLOCK_ERFC,
                        un::LOG1P_EXP => fns::BLOCK_LOG1P_EXP,
                        _ => fns::BLOCK_INV_LOGIT,
                    };
                    let f = self.fn_ptr(fid);
                    let nb = self.b.ins().iconst(I32, block_n);
                    self.b
                        .ins()
                        .call_indirect(self.sigs.block_un, f, &[src_ptr, dst_ptr, nb]);
                }
            }
            op::BINARY => {
                debug_assert!(o.sub == bin::POW || o.sub == bin::LBETA);
                let a = self.m.input(&o, 0);
                let b = self.m.input(&o, 1);
                let y = self.m.output(&o, 0);
                let dst_ptr = self.b.ins().stack_addr(PTR, val_slots[&y], 0);
                let pa = self.block_simd_materialize(a, plan, val_slots, scratch_a, block_n)?;
                let pb = self.block_simd_materialize(b, plan, val_slots, scratch_b, block_n)?;
                let fid = if o.sub == bin::POW {
                    fns::BLOCK_POW
                } else {
                    fns::BLOCK_LBETA
                };
                let f = self.fn_ptr(fid);
                let nb = self.b.ins().iconst(I32, block_n);
                self.b
                    .ins()
                    .call_indirect(self.sigs.block_bin, f, &[pa, pb, dst_ptr, nb]);
            }
            op::CAST => {
                debug_assert_eq!(o.sub, CAST_TO_I32);
                let x = self.m.input(&o, 0);
                let y = self.m.output(&o, 0);
                let dst_ptr = self.b.ins().stack_addr(PTR, val_slots[&y], 0);
                let src = self.block_simd_vec_src(x, plan, val_slots);
                let lo_c = self.fconst(i32::MIN as f64);
                let hi_c = self.fconst(i32::MAX as f64);
                let vlo = self.b.ins().splat(F64X2, lo_c);
                let vhi = self.b.ins().splat(F64X2, hi_c);
                let iz = self.iconst(0);
                let bad_acc = self.b.declare_var(types::I64X2);
                let viz = self.b.ins().splat(types::I64X2, iz);
                self.b.def_var(bad_acc, viz);
                self.step_loop(n512, 32, &mut |l, boff| {
                    let Ix::D(boff) = boff else { unreachable!() };
                    for disp in [0i32, 16i32] {
                        let xv = l.block_simd_load_x2(src, boff, disp);
                        let ge = l.b.ins().fcmp(FloatCC::GreaterThanOrEqual, xv, vlo);
                        let le = l.b.ins().fcmp(FloatCC::LessThanOrEqual, xv, vhi);
                        let ok = l.b.ins().band(ge, le);
                        let bad = l.b.ins().bnot(ok);
                        let a = l.b.use_var(bad_acc);
                        let a = l.b.ins().bor(a, bad);
                        l.b.def_var(bad_acc, a);
                        let tr = l.b.ins().trunc(xv);
                        let dp = l.b.ins().iadd(dst_ptr, boff);
                        l.b.ins().store(mem().with_aligned(true), tr, dp, disp);
                    }
                    Ok(())
                })?;
                let a = self.b.use_var(bad_acc);
                let lo_m = self.b.ins().extractlane(a, 0);
                let hi_m = self.b.ins().extractlane(a, 1);
                let any = self.b.ins().bor(lo_m, hi_m);
                let failed = self.b.ins().icmp_imm_s(IntCC::NotEqual, any, 0);
                let ok_blk = self.b.create_block();
                self.b.ins().brif(failed, cold_replay, &[], ok_blk, &[]);
                self.b.switch_to_block(ok_blk);
            }
            op::EXTRACT => {
                // Indirect gather: 2 lanes per iteration with bounds check -> cold_replay.
                let base = self.m.input(&o, 0);
                let idx = self.m.input(&o, 1);
                let y = self.m.output(&o, 0);
                let dst_ptr = self.b.ins().stack_addr(PTR, val_slots[&y], 0);
                let bm = self.vm(base);
                let blen = self.len(base);
                let blen_f = self.fconst(blen as f64);
                let zero_f = self.fconst(0.0);
                let (base_p, base_d) = self.addr(bm, Ix::C(0));
                let base_addr = if base_d == 0 {
                    base_p
                } else {
                    self.b.ins().iadd_imm_s(base_p, base_d as i64)
                };
                self.step_loop(n512, 16, &mut |l, boff| {
                    let Ix::D(boff) = boff else { unreachable!() };
                    let boff1 = l.b.ins().iadd_imm_s(boff, 8);
                    let mut vals = [zero_f; 2];
                    for (k, bo) in [boff, boff1].into_iter().enumerate() {
                        let raw = l.block_simd_load_scalar(idx, bo, plan, val_slots);
                        let ge0 = l.b.ins().fcmp(FloatCC::GreaterThanOrEqual, raw, zero_f);
                        let lt_n = l.b.ins().fcmp(FloatCC::LessThan, raw, blen_f);
                        let ok_rng = l.b.ins().band(ge0, lt_n);
                        let ok_blk = l.b.create_block();
                        l.b.ins().brif(ok_rng, ok_blk, &[], cold_replay, &[]);
                        l.b.switch_to_block(ok_blk);
                        let ii = l.b.ins().fcvt_to_sint_sat(I64, raw);
                        let back = l.b.ins().fcvt_from_sint(F64, ii);
                        let is_int = l.b.ins().fcmp(FloatCC::Equal, raw, back);
                        let load_blk = l.b.create_block();
                        l.b.ins().brif(is_int, load_blk, &[], cold_replay, &[]);
                        l.b.switch_to_block(load_blk);
                        let byte_i = l.b.ins().ishl_imm_s(ii, 3);
                        let ep = l.b.ins().iadd(base_addr, byte_i);
                        vals[k] = l.b.ins().load(F64, mem().with_aligned(false), ep, 0);
                    }
                    let vec = l.b.ins().splat(F64X2, vals[0]);
                    let vec = l.b.ins().insertlane(vec, vals[1], 1);
                    let dp = l.b.ins().iadd(dst_ptr, boff);
                    l.b.ins().store(mem().with_aligned(true), vec, dp, 0);
                    Ok(())
                })?;
            }
            op::CHECK_INDEX => {
                let x = self.m.input(&o, 0);
                let y = self.m.output(&o, 0);
                let size = o.aux as i64;
                let size_f = self.fconst(size as f64);
                let one_f = self.fconst(1.0);
                let dst_ptr = self.b.ins().stack_addr(PTR, val_slots[&y], 0);
                self.step_loop(n512, 8, &mut |l, boff| {
                    let Ix::D(boff) = boff else { unreachable!() };
                    let raw = l.block_simd_load_scalar(x, boff, plan, val_slots);
                    let ge1 = l.b.ins().fcmp(FloatCC::GreaterThanOrEqual, raw, one_f);
                    let le_n = l.b.ins().fcmp(FloatCC::LessThanOrEqual, raw, size_f);
                    let ok_rng = l.b.ins().band(ge1, le_n);
                    let ok1 = l.b.create_block();
                    l.b.ins().brif(ok_rng, ok1, &[], cold_replay, &[]);
                    l.b.switch_to_block(ok1);
                    let ii = l.b.ins().fcvt_to_sint_sat(I64, raw);
                    let back = l.b.ins().fcvt_from_sint(F64, ii);
                    let is_int = l.b.ins().fcmp(FloatCC::Equal, raw, back);
                    let ok2 = l.b.create_block();
                    l.b.ins().brif(is_int, ok2, &[], cold_replay, &[]);
                    l.b.switch_to_block(ok2);
                    let dp = l.b.ins().iadd(dst_ptr, boff);
                    l.b.ins().store(mem().with_aligned(true), raw, dp, 0);
                    Ok(())
                })?;
            }
            op::IF => {
                let cond = self.m.input(&o, 0);
                let reject_on_true = plan.reject_ifs[&oi];
                let sc = self.block_simd_vec_src(cond, plan, val_slots);
                let zero_v = self.fconst(0.0);
                let zero_x2 = self.b.ins().splat(F64X2, zero_v);
                let iz = self.iconst(0);
                let acc_v = self.b.declare_var(types::I64X2);
                let viz = self.b.ins().splat(types::I64X2, iz);
                self.b.def_var(acc_v, viz);
                let cc = if reject_on_true {
                    FloatCC::NotEqual
                } else {
                    FloatCC::Equal
                };
                self.step_loop(n512, 32, &mut |l, boff| {
                    let Ix::D(boff) = boff else { unreachable!() };
                    let c0 = l.block_simd_load_x2(sc, boff, 0);
                    let c1 = l.block_simd_load_x2(sc, boff, 16);
                    let m0 = l.b.ins().fcmp(cc, c0, zero_x2);
                    let m1 = l.b.ins().fcmp(cc, c1, zero_x2);
                    let m01 = l.b.ins().bor(m0, m1);
                    let a = l.b.use_var(acc_v);
                    let a = l.b.ins().bor(a, m01);
                    l.b.def_var(acc_v, a);
                    Ok(())
                })?;
                let a = self.b.use_var(acc_v);
                let lo_m = self.b.ins().extractlane(a, 0);
                let hi_m = self.b.ins().extractlane(a, 1);
                let any = self.b.ins().bor(lo_m, hi_m);
                let failed = self.b.ins().icmp_imm_s(IntCC::NotEqual, any, 0);
                let ok = self.b.create_block();
                self.b.ins().brif(failed, cold_replay, &[], ok, &[]);
                self.b.switch_to_block(ok);
            }
            op::ADJ_ACCUM if o.sub == adj::INDEX => {
                // Indirect scatter-add in exact lane order 0..64. If `idx` was
                // already bounds-checked by an earlier Extract on a base with
                // len <= len(dst), skip pre-validation; otherwise pre-validate
                // all 64 lanes into scratch_a before writing outer memory.
                let (dst, val, idx) = (
                    self.m.input(&o, 0),
                    self.m.input(&o, 1),
                    self.m.input(&o, 2),
                );
                let c = self.cell(oi, &o, dst)?;
                let (base_p, base_d) = self.addr(c, Ix::C(0));
                let base_addr = if base_d == 0 {
                    base_p
                } else {
                    self.b.ins().iadd_imm_s(base_p, base_d as i64)
                };
                if plan.proven_indirect_adj_idx.contains(&oi) {
                    self.step_loop(n512, 8, &mut |l, boff| {
                        let Ix::D(boff) = boff else { unreachable!() };
                        let raw = l.block_simd_load_scalar(idx, boff, plan, val_slots);
                        let ii = l.b.ins().fcvt_to_sint_sat(I64, raw);
                        let byte_i = l.b.ins().ishl_imm_s(ii, 3);
                        let ep = l.b.ins().iadd(base_addr, byte_i);
                        let v = l.block_simd_load_scalar(val, boff, plan, val_slots);
                        let cur = l.b.ins().load(F64, mem().with_aligned(false), ep, 0);
                        let next = l.b.ins().fadd(cur, v);
                        l.b.ins().store(mem().with_aligned(false), next, ep, 0);
                        Ok(())
                    })?;
                } else {
                    let dlen = self.len(dst);
                    let dlen_f = self.fconst(dlen as f64);
                    let zero_f = self.fconst(0.0);
                    let idx_buf = self.b.ins().stack_addr(PTR, scratch_a, 0);
                    self.step_loop(n512, 8, &mut |l, boff| {
                        let Ix::D(boff) = boff else { unreachable!() };
                        let raw = l.block_simd_load_scalar(idx, boff, plan, val_slots);
                        let ge0 = l.b.ins().fcmp(FloatCC::GreaterThanOrEqual, raw, zero_f);
                        let lt_n = l.b.ins().fcmp(FloatCC::LessThan, raw, dlen_f);
                        let ok_rng = l.b.ins().band(ge0, lt_n);
                        let ok_blk = l.b.create_block();
                        l.b.ins().brif(ok_rng, ok_blk, &[], cold_replay, &[]);
                        l.b.switch_to_block(ok_blk);
                        let ii = l.b.ins().fcvt_to_sint_sat(I64, raw);
                        let back = l.b.ins().fcvt_from_sint(F64, ii);
                        let is_int = l.b.ins().fcmp(FloatCC::Equal, raw, back);
                        let ok_int = l.b.create_block();
                        l.b.ins().brif(is_int, ok_int, &[], cold_replay, &[]);
                        l.b.switch_to_block(ok_int);
                        let ip = l.b.ins().iadd(idx_buf, boff);
                        l.b.ins().store(mem().with_aligned(true), ii, ip, 0);
                        Ok(())
                    })?;
                    self.step_loop(n512, 8, &mut |l, boff| {
                        let Ix::D(boff) = boff else { unreachable!() };
                        let ip = l.b.ins().iadd(idx_buf, boff);
                        let ii = l.b.ins().load(I64, mem().with_aligned(true), ip, 0);
                        let byte_i = l.b.ins().ishl_imm_s(ii, 3);
                        let ep = l.b.ins().iadd(base_addr, byte_i);
                        let v = l.block_simd_load_scalar(val, boff, plan, val_slots);
                        let cur = l.b.ins().load(F64, mem().with_aligned(false), ep, 0);
                        let next = l.b.ins().fadd(cur, v);
                        l.b.ins().store(mem().with_aligned(false), next, ep, 0);
                        Ok(())
                    })?;
                }
            }
            op::ADJ_ACCUM => {
                debug_assert_eq!(o.sub, adj::UNARY_RULE);
                let (dst, x, _y, seed) = (
                    self.m.input(&o, 0),
                    self.m.input(&o, 1),
                    self.m.input(&o, 2),
                    self.m.input(&o, 3),
                );
                let uop = (o.aux & 0xFFFF) as u16;
                let cp = self.block_simd_cell_ptr(oi, 0, dst, cell_slots, shadow_slots, shadow_idx);
                let src_ptr =
                    self.block_simd_materialize(x, plan, val_slots, scratch_b, block_n)?;
                let slope_ptr = self.b.ins().stack_addr(PTR, scratch_a, 0);
                let fid = if uop == un::LGAMMA {
                    fns::BLOCK_DIGAMMA
                } else {
                    fns::BLOCK_INV_LOGIT
                };
                let f = self.fn_ptr(fid);
                let nb = self.b.ins().iconst(I32, block_n);
                self.b
                    .ins()
                    .call_indirect(self.sigs.block_un, f, &[src_ptr, slope_ptr, nb]);
                let ss = self.block_simd_vec_src(seed, plan, val_slots);
                self.step_loop(n512, 32, &mut |l, boff| {
                    let Ix::D(boff) = boff else { unreachable!() };
                    for disp in [0i32, 16i32] {
                        let t = l.block_simd_load_x2(ss, boff, disp);
                        let sp = l.b.ins().iadd(slope_ptr, boff);
                        let sl = l.b.ins().load(F64X2, mem().with_aligned(true), sp, disp);
                        let d = l.b.ins().fmul(t, sl);
                        let p = l.b.ins().iadd(cp, boff);
                        let cur = l.b.ins().load(F64X2, mem().with_aligned(true), p, disp);
                        let next = l.b.ins().fadd(cur, d);
                        l.b.ins().store(mem().with_aligned(true), next, p, disp);
                    }
                    Ok(())
                })?;
            }
            _ => unreachable!(),
        }
        Ok(())
    }

    /// Decides whether a `FOR_BLOCK` body runs as SIMD blocks. The decision
    /// must equal the interpreter's `block_simd_eligible`
    /// (runtime/src/stanlir_interp.cpp), which picks `stdlib::block_*` math
    /// for full blocks under the same rules, so that both engines give the
    /// same bits. Both engines unconditionally require `FMA_CONTRACTED` on
    /// `TernaryOp::Fma` (both top-level and inside pure `If` arms) so chunk
    /// eligibility is identical across all architectures and compiler flags.
    fn analyze_block_simd(&self, body: u32, iv_val: u32) -> Option<BlockSimdPlan> {
        let ops = &self.m.regions[body as usize].ops;
        if ops.is_empty() || ops.len() > 256 {
            return None;
        }
        if self.len(iv_val) != 1 {
            return None;
        }
        let mut plan = BlockSimdPlan::default();
        let mut body_vals: HashSet<u32> = HashSet::default();
        body_vals.insert(iv_val);
        plan.affine_iv.insert(iv_val, (0, false));

        // First pass: collect body-defined values, canonical body-local cell
        // offsets, and check for outer AdjRead.
        let mut body_defined: HashSet<u32> = HashSet::default();
        let mut body_cell_offs: HashSet<i64> = HashSet::default();
        let mut iv_used_non_affine = false;
        let mut seen_direct_outer_write = false;
        let mut work_count = 0usize;
        let mut shadow_comp_off: HashMap<i64, Option<i64>> = HashMap::default();
        let mut index_ranges: Vec<(i64, i64, Option<i64>)> = Vec::new();
        let mut checked_idx: Vec<(u32, i64)> = Vec::new();

        // An affine offset constant must be an exact i32: the scalar loop
        // converts it to i32, and i32 addition is exact modulo 2^32, so an
        // in-bounds (non-negative, < 2^31) affine index equals the scalar one.
        let is_exact_int = |c: f64| -> Option<i64> {
            if c.is_finite() && c == c.trunc() && c >= i32::MIN as f64 && c <= i32::MAX as f64 {
                Some(c as i64)
            } else {
                None
            }
        };

        let check_pure_region = |r: u32,
                                 body_vals: &mut HashSet<u32>,
                                 const_vals: &mut HashMap<u32, f64>,
                                 val_tiles: &mut Vec<u32>,
                                 iv_used_non_affine: &mut bool|
         -> bool {
            let rops = &self.m.regions[r as usize].ops;
            if rops.is_empty() || rops.len() > 32 {
                return false;
            }
            for (idx, &oi) in rops.iter().enumerate() {
                let o = &self.m.ops[oi as usize];
                for k in 0..o.n_in as usize {
                    if self.m.input(o, k) == iv_val {
                        *iv_used_non_affine = true;
                    }
                }
                if o.kind == op::YIELD {
                    return idx + 1 == rops.len();
                }
                if o.flags & OP_FLAG_MAY_THROW != 0 {
                    return false;
                }
                match o.kind {
                    op::CONST => {
                        if o.n_out != 1 || self.len(self.m.output(o, 0)) != 1 {
                            return false;
                        }
                        let y = self.m.output(o, 0);
                        body_vals.insert(y);
                        const_vals.insert(y, self.m.pool[o.aux as usize]);
                    }
                    op::UNARY => {
                        if o.n_in != 1 || o.n_out != 1 {
                            return false;
                        }
                        let (x, y) = (self.m.input(o, 0), self.m.output(o, 0));
                        if self.len(x) != 1 || self.len(y) != 1 {
                            return false;
                        }
                        if !matches!(
                            o.sub,
                            un::NEG
                                | un::FABS
                                | un::SQRT
                                | un::SQUARE
                                | un::INV
                                | un::INEG
                                | un::NOT
                        ) {
                            return false;
                        }
                        body_vals.insert(y);
                        val_tiles.push(y);
                    }
                    op::BINARY => {
                        if o.n_in != 2 || o.n_out != 1 {
                            return false;
                        }
                        let (a, b, y) =
                            (self.m.input(o, 0), self.m.input(o, 1), self.m.output(o, 0));
                        if self.len(a) != 1 || self.len(b) != 1 || self.len(y) != 1 {
                            return false;
                        }
                        if !matches!(
                            o.sub,
                            bin::ADD
                                | bin::SUB
                                | bin::MUL
                                | bin::DIV
                                | bin::IADD
                                | bin::ISUB
                                | bin::IMUL
                                | bin::AND
                                | bin::OR
                        ) {
                            return false;
                        }
                        body_vals.insert(y);
                        val_tiles.push(y);
                    }
                    op::TERNARY => {
                        if o.n_in != 3
                            || o.n_out != 1
                            || o.sub != TERNARY_FMA
                            || o.aux & FMA_CONTRACTED == 0
                        {
                            return false;
                        }
                        let y = self.m.output(o, 0);
                        if (0..3).any(|k| self.len(self.m.input(o, k)) != 1) || self.len(y) != 1 {
                            return false;
                        }
                        body_vals.insert(y);
                        val_tiles.push(y);
                    }
                    op::CMP => {
                        if o.n_in != 2 || o.n_out != 1 || o.sub > cmp::NE {
                            return false;
                        }
                        let y = self.m.output(o, 0);
                        if self.len(self.m.input(o, 0)) != 1
                            || self.len(self.m.input(o, 1)) != 1
                            || self.len(y) != 1
                        {
                            return false;
                        }
                        body_vals.insert(y);
                        val_tiles.push(y);
                    }
                    op::SELECT => {
                        if o.n_in != 3 || o.n_out != 1 {
                            return false;
                        }
                        let y = self.m.output(o, 0);
                        if (0..3).any(|k| self.len(self.m.input(o, k)) != 1) || self.len(y) != 1 {
                            return false;
                        }
                        body_vals.insert(y);
                        val_tiles.push(y);
                    }
                    op::CAST => {
                        if o.n_in != 1 || o.n_out != 1 {
                            return false;
                        }
                        let y = self.m.output(o, 0);
                        // CAST_TO_I32 can throw on NaN/out-of-range, so never
                        // speculatively execute it inside a pure If arm.
                        if self.len(self.m.input(o, 0)) != 1
                            || self.len(y) != 1
                            || !matches!(o.sub, CAST_TO_F64 | CAST_TO_I1)
                        {
                            return false;
                        }
                        body_vals.insert(y);
                        val_tiles.push(y);
                    }
                    _ => return false,
                }
            }
            false
        };

        let is_empty_region = |r: u32| -> bool {
            let rops = &self.m.regions[r as usize].ops;
            rops.is_empty()
                || (rops.len() == 1
                    && self.m.ops[rops[0] as usize].kind == op::YIELD
                    && self.m.ops[rops[0] as usize].n_in == 0)
        };
        let is_reject_only_region = |r: u32| -> bool {
            let rops = &self.m.regions[r as usize].ops;
            let mut has_reject = false;
            for &oi in rops {
                let o = &self.m.ops[oi as usize];
                match o.kind {
                    op::REJECT => has_reject = true,
                    op::CONST => {}
                    op::YIELD if o.n_in == 0 => {}
                    _ => return false,
                }
            }
            has_reject
        };

        // Pre-scan body_defined, body_cell_offs, and outer AdjRead.
        for &oi in ops {
            let o = &self.m.ops[oi as usize];
            for k in 0..o.n_out as usize {
                let y = self.m.output(o, k);
                if self.len(y) != 1 {
                    return None;
                }
                body_defined.insert(y);
                if self.has_cell(y) {
                    body_cell_offs.insert(self.adj_offset(y)?);
                }
            }
            if o.kind == op::IF && o.n_regions == 2 && o.n_out > 0 {
                for r_idx in 0..2 {
                    let r = self.m.region_of(o, r_idx);
                    for &roi in &self.m.regions[r as usize].ops {
                        let ro = &self.m.ops[roi as usize];
                        for k in 0..ro.n_out as usize {
                            let y = self.m.output(ro, k);
                            if self.len(y) != 1 {
                                return None;
                            }
                            body_defined.insert(y);
                            if self.has_cell(y) {
                                body_cell_offs.insert(self.adj_offset(y)?);
                            }
                        }
                    }
                }
            }
        }
        for &oi in ops {
            let o = &self.m.ops[oi as usize];
            if o.kind == op::ADJ_ZERO && o.n_in == 1 {
                let v = self.m.input(o, 0);
                if self.len(v) != 1 || !body_defined.contains(&v) {
                    return None;
                }
                body_cell_offs.insert(self.adj_offset(v)?);
            }
            if o.kind == op::ADJ_READ && o.n_in == 1 {
                let v = self.m.input(o, 0);
                let off = self.adj_offset(v)?;
                if !body_cell_offs.contains(&off) {
                    return None;
                }
            }
        }
        plan.cell_tiles = body_cell_offs.iter().copied().collect();
        plan.cell_tiles.sort_unstable();

        // Main validation pass.
        for &oi in ops {
            let o = &self.m.ops[oi as usize];
            match o.kind {
                op::CONST => {
                    if o.n_out != 1 {
                        return None;
                    }
                    let y = self.m.output(o, 0);
                    body_vals.insert(y);
                    plan.const_vals.insert(y, self.m.pool[o.aux as usize]);
                }
                op::YIELD => {
                    if o.n_in != 0 {
                        return None;
                    }
                }
                op::UNARY => {
                    if o.n_in != 1 || o.n_out != 1 || o.flags & OP_FLAG_MAY_THROW != 0 {
                        return None;
                    }
                    let (x, y) = (self.m.input(o, 0), self.m.output(o, 0));
                    if self.len(x) != 1 || self.len(y) != 1 {
                        return None;
                    }
                    let ok = match o.sub {
                        un::NEG
                        | un::FABS
                        | un::SQRT
                        | un::SQUARE
                        | un::INV
                        | un::INEG
                        | un::NOT
                        | un::LOG
                        | un::EXP
                        | un::LOG1M
                        | un::LGAMMA
                        | un::DIGAMMA
                        | un::ERFC
                        | un::LOG1P_EXP
                        | un::INV_LOGIT => true,
                        un::LOG1P => o.aux == 0,
                        _ => false,
                    };
                    if !ok {
                        return None;
                    }
                    if matches!(
                        o.sub,
                        un::LOG
                            | un::EXP
                            | un::LOG1P
                            | un::LOG1M
                            | un::LGAMMA
                            | un::DIGAMMA
                            | un::ERFC
                            | un::LOG1P_EXP
                            | un::INV_LOGIT
                    ) {
                        plan.has_block_callout = true;
                    }
                    if x == iv_val {
                        iv_used_non_affine = true;
                    }
                    body_vals.insert(y);
                    plan.val_tiles.push(y);
                    work_count += 1;
                }
                op::BINARY => {
                    if o.n_in != 2 || o.n_out != 1 || o.flags & OP_FLAG_MAY_THROW != 0 {
                        return None;
                    }
                    let (a, b, y) = (self.m.input(o, 0), self.m.input(o, 1), self.m.output(o, 0));
                    if self.len(a) != 1 || self.len(b) != 1 || self.len(y) != 1 {
                        return None;
                    }
                    if !matches!(
                        o.sub,
                        bin::ADD
                            | bin::SUB
                            | bin::MUL
                            | bin::DIV
                            | bin::IADD
                            | bin::ISUB
                            | bin::IMUL
                            | bin::AND
                            | bin::OR
                            | bin::POW
                            | bin::LBETA
                    ) {
                        return None;
                    }
                    if o.sub == bin::POW || o.sub == bin::LBETA {
                        plan.has_block_callout = true;
                    }
                    // Track affine IV offsets for contiguous Extract / AdjAccum::Index.
                    // Offsets wrap in i32 matching IAdd/ISub semantics; runtime checks
                    // verify the IV range fits in i32 and the wrapped first index plus
                    // block/loop length stays in-bounds without mid-block wrap.
                    let mut is_aff = false;
                    if o.sub == bin::IADD {
                        if let (Some(&(off, _)), Some(&c)) =
                            (plan.affine_iv.get(&a), plan.const_vals.get(&b))
                        {
                            if let Some(ci) = is_exact_int(c) {
                                plan.affine_iv
                                    .insert(y, (off.wrapping_add(ci as i32), true));
                                is_aff = true;
                            }
                        } else if let (Some(&c), Some(&(off, _))) =
                            (plan.const_vals.get(&a), plan.affine_iv.get(&b))
                        {
                            if let Some(ci) = is_exact_int(c) {
                                plan.affine_iv
                                    .insert(y, ((ci as i32).wrapping_add(off), true));
                                is_aff = true;
                            }
                        }
                    } else if o.sub == bin::ISUB {
                        if let (Some(&(off, _)), Some(&c)) =
                            (plan.affine_iv.get(&a), plan.const_vals.get(&b))
                        {
                            if let Some(ci) = is_exact_int(c) {
                                plan.affine_iv
                                    .insert(y, (off.wrapping_sub(ci as i32), true));
                                is_aff = true;
                            }
                        }
                    }
                    if !is_aff && (a == iv_val || b == iv_val) {
                        iv_used_non_affine = true;
                    }
                    if a == iv_val || b == iv_val {
                        iv_used_non_affine = true;
                    }
                    body_vals.insert(y);
                    plan.val_tiles.push(y);
                    work_count += 1;
                }
                op::TERNARY => {
                    if o.n_in != 3
                        || o.n_out != 1
                        || o.sub != TERNARY_FMA
                        || o.aux & FMA_CONTRACTED == 0
                    {
                        return None;
                    }
                    let y = self.m.output(o, 0);
                    for k in 0..3 {
                        let inp = self.m.input(o, k);
                        if self.len(inp) != 1 {
                            return None;
                        }
                        if inp == iv_val {
                            iv_used_non_affine = true;
                        }
                    }
                    body_vals.insert(y);
                    plan.val_tiles.push(y);
                    work_count += 1;
                }
                op::CMP => {
                    if o.n_in != 2 || o.n_out != 1 || o.sub > cmp::NE {
                        return None;
                    }
                    let (a, b, y) = (self.m.input(o, 0), self.m.input(o, 1), self.m.output(o, 0));
                    if self.len(a) != 1 || self.len(b) != 1 || self.len(y) != 1 {
                        return None;
                    }
                    if a == iv_val || b == iv_val {
                        iv_used_non_affine = true;
                    }
                    body_vals.insert(y);
                    plan.val_tiles.push(y);
                    work_count += 1;
                }
                op::SELECT => {
                    if o.n_in != 3 || o.n_out != 1 {
                        return None;
                    }
                    let y = self.m.output(o, 0);
                    for k in 0..3 {
                        let inp = self.m.input(o, k);
                        if self.len(inp) != 1 {
                            return None;
                        }
                        if inp == iv_val {
                            iv_used_non_affine = true;
                        }
                    }
                    body_vals.insert(y);
                    plan.val_tiles.push(y);
                    work_count += 1;
                }
                op::CAST => {
                    if o.n_in != 1 || o.n_out != 1 {
                        return None;
                    }
                    if o.sub == CAST_TO_I32 {
                        if seen_direct_outer_write {
                            return None;
                        }
                        plan.has_in_body_throw = true;
                    }
                    let (x, y) = (self.m.input(o, 0), self.m.output(o, 0));
                    if self.len(x) != 1
                        || self.len(y) != 1
                        || !(matches!(o.sub, CAST_TO_F64 | CAST_TO_I1)
                            || (o.sub == CAST_TO_I32 && self.native_round))
                    {
                        return None;
                    }
                    if x == iv_val {
                        iv_used_non_affine = true;
                    }
                    body_vals.insert(y);
                    plan.val_tiles.push(y);
                    work_count += 1;
                }
                op::EXTRACT => {
                    if seen_direct_outer_write || o.n_in != 2 || o.n_out != 1 {
                        return None;
                    }
                    let (base, idx, y) =
                        (self.m.input(o, 0), self.m.input(o, 1), self.m.output(o, 0));
                    if body_vals.contains(&base) || self.len(idx) != 1 || self.len(y) != 1 {
                        return None;
                    }
                    // Contiguous accesses are checked in i64 against the length,
                    // which must keep every in-bounds index inside i32.
                    if self.len(base) > i32::MAX as i64 {
                        return None;
                    }
                    checked_idx.push((idx, self.len(base)));
                    if let Some(&(off, wrapped)) = plan.affine_iv.get(&idx) {
                        plan.contig_checks.push((base, off, wrapped));
                    } else {
                        plan.has_indirect_extract = true;
                        if idx == iv_val {
                            iv_used_non_affine = true;
                        }
                    }
                    body_vals.insert(y);
                    plan.val_tiles.push(y);
                    work_count += 1;
                }
                op::CHECK_INDEX => {
                    if seen_direct_outer_write || o.n_in != 1 || o.n_out != 1 {
                        return None;
                    }
                    plan.has_check_index = true;
                    let (x, y) = (self.m.input(o, 0), self.m.output(o, 0));
                    if self.len(x) != 1 || self.len(y) != 1 {
                        return None;
                    }
                    if x == iv_val {
                        iv_used_non_affine = true;
                    }
                    body_vals.insert(y);
                    plan.val_tiles.push(y);
                }
                op::IF => {
                    // A branch bit pushed per trip is a tape effect that the
                    // SIMD schedules do not reproduce.
                    if o.n_in != 1 || o.n_regions != 2 || o.law & IF_PUSH_BIT != 0 {
                        return None;
                    }
                    let cond = self.m.input(o, 0);
                    if self.len(cond) != 1 {
                        return None;
                    }
                    if cond == iv_val {
                        iv_used_non_affine = true;
                    }
                    let rt = self.m.region_of(o, 0);
                    let re = self.m.region_of(o, 1);
                    if o.n_out == 0 {
                        if seen_direct_outer_write {
                            return None;
                        }
                        if is_reject_only_region(rt) && is_empty_region(re) {
                            plan.reject_ifs.insert(oi, true);
                            plan.has_in_body_throw = true;
                        } else if is_empty_region(rt) && is_reject_only_region(re) {
                            plan.reject_ifs.insert(oi, false);
                            plan.has_in_body_throw = true;
                        } else {
                            return None;
                        }
                    } else {
                        if !check_pure_region(
                            rt,
                            &mut body_vals,
                            &mut plan.const_vals,
                            &mut plan.val_tiles,
                            &mut iv_used_non_affine,
                        ) || !check_pure_region(
                            re,
                            &mut body_vals,
                            &mut plan.const_vals,
                            &mut plan.val_tiles,
                            &mut iv_used_non_affine,
                        ) {
                            return None;
                        }
                        for k in 0..o.n_out as usize {
                            let y = self.m.output(o, k);
                            body_vals.insert(y);
                            plan.val_tiles.push(y);
                        }
                        work_count += 1;
                    }
                }
                op::TARGET_ADD => {
                    if o.n_in != 1 {
                        return None;
                    }
                    let v = self.m.input(o, 0);
                    if self.len(v) != 1 {
                        return None;
                    }
                    if v == iv_val {
                        iv_used_non_affine = true;
                    }
                    plan.target_adds.push((v, o.flags & K_COMPENSATED != 0));
                    work_count += 1;
                }
                op::ADJ_ZERO => {
                    if o.n_in != 1 {
                        return None;
                    }
                    let v = self.m.input(o, 0);
                    let off = self.adj_offset(v)?;
                    if !body_defined.contains(&v) || !body_cell_offs.contains(&off) {
                        return None;
                    }
                    plan.uses_adj = true;
                }
                op::ADJ_READ => {
                    if o.n_in != 1 || o.n_out != 1 {
                        return None;
                    }
                    let off = self.adj_offset(self.m.input(o, 0))?;
                    if !body_cell_offs.contains(&off) {
                        return None;
                    }
                    let y = self.m.output(o, 0);
                    body_vals.insert(y);
                    plan.val_tiles.push(y);
                    plan.uses_adj = true;
                }
                op::ADJ_ACCUM => {
                    // An overwriting write (kAdjOverwrite) stores instead of
                    // adding; the SIMD schedules only add.
                    if o.flags & OP_FLAG_ADJ_OVERWRITE != 0 {
                        return None;
                    }
                    plan.uses_adj = true;
                    work_count += 1;
                    let comp = o.flags & K_COMPENSATED != 0;
                    let is_assign = o.sub == adj::ASSIGN;
                    let mut register_dst = |dst: u32, occ: u8| -> bool {
                        let Some(off) = self.adj_offset(dst) else {
                            return false;
                        };
                        if body_cell_offs.contains(&off) {
                            return body_defined.contains(&dst);
                        }
                        if is_assign || self.len(dst) != 1 {
                            return false;
                        }
                        if comp {
                            let coff = self.comp_offset(dst);
                            if let Some(&prev) = shadow_comp_off.get(&off) {
                                if prev != coff {
                                    return false;
                                }
                            } else {
                                shadow_comp_off.insert(off, coff);
                            }
                        }
                        plan.shadow_writes.push(ShadowWrite {
                            op_idx: oi,
                            occ,
                            dst,
                            adj_off: off,
                            compensated: comp,
                        });
                        true
                    };
                    match o.sub {
                        adj::WHOLE | adj::ASSIGN => {
                            if o.n_in != 2 || self.len(self.m.input(o, 1)) != 1 {
                                return None;
                            }
                            if self.m.input(o, 1) == iv_val {
                                iv_used_non_affine = true;
                            }
                            if !register_dst(self.m.input(o, 0), 0) {
                                return None;
                            }
                        }
                        adj::LP => {
                            if o.n_in != 1 || !register_dst(self.m.input(o, 0), 0) {
                                return None;
                            }
                        }
                        adj::SELECT_ROUTE => {
                            if o.n_in != 3
                                || self.len(self.m.input(o, 1)) != 1
                                || self.len(self.m.input(o, 2)) != 1
                            {
                                return None;
                            }
                            if self.m.input(o, 1) == iv_val || self.m.input(o, 2) == iv_val {
                                iv_used_non_affine = true;
                            }
                            if !register_dst(self.m.input(o, 0), 0) {
                                return None;
                            }
                        }
                        adj::INDEX => {
                            if o.n_in != 3 || comp {
                                return None;
                            }
                            // AdjAccum::Index operand order: (dst, val, idx).
                            let (dst, val, idx) =
                                (self.m.input(o, 0), self.m.input(o, 1), self.m.input(o, 2));
                            let dst_off = self.adj_offset(dst)?;
                            if self.len(dst) <= 1
                                || self.len(dst) > i32::MAX as i64
                                || self.len(idx) != 1
                                || self.len(val) != 1
                            {
                                return None;
                            }
                            if val == iv_val {
                                iv_used_non_affine = true;
                            }
                            if let Some(&(off, wrapped)) = plan.affine_iv.get(&idx) {
                                plan.contig_checks.push((dst, off, wrapped));
                                index_ranges.push((dst_off, self.len(dst), Some(off as i64)));
                            } else {
                                let idx_proven = checked_idx
                                    .iter()
                                    .any(|&(iv, blen)| iv == idx && blen <= self.len(dst));
                                // Pre-validation of indirect indices may jump to cold_replay;
                                // disallow after any direct outer write unless already checked.
                                if seen_direct_outer_write && !idx_proven {
                                    return None;
                                }
                                if idx_proven {
                                    plan.proven_indirect_adj_idx.insert(oi);
                                }
                                if idx == iv_val {
                                    iv_used_non_affine = true;
                                }
                                plan.has_indirect_adj_index = true;
                                index_ranges.push((dst_off, self.len(dst), None));
                            }
                            seen_direct_outer_write = true;
                            plan.has_adj_index = true;
                        }
                        adj::UNARY_RULE => {
                            if o.n_in < 4 {
                                return None;
                            }
                            let uop = (o.aux & 0xFFFF) as u16;
                            if !matches!(
                                uop,
                                un::NEG
                                    | un::EXP
                                    | un::LOG
                                    | un::LOG1P
                                    | un::LOG1M
                                    | un::LGAMMA
                                    | un::LOG1P_EXP
                                    | un::SQRT
                                    | un::SQUARE
                                    | un::INV
                                    | un::FABS
                                    | un::FLOOR
                                    | un::CEIL
                                    | un::TRUNC
                                    | un::ROUND
                                    | un::INEG
                                    | un::NOT
                                    | un::IABS
                            ) {
                                return None;
                            }
                            if matches!(uop, un::LGAMMA | un::LOG1P_EXP) {
                                plan.has_block_callout = true;
                            }
                            for k in 1..4 {
                                let inp = self.m.input(o, k);
                                if self.len(inp) != 1 {
                                    return None;
                                }
                                if inp == iv_val {
                                    iv_used_non_affine = true;
                                }
                            }
                            if !register_dst(self.m.input(o, 0), 0) {
                                return None;
                            }
                        }
                        adj::BINARY_RULE => {
                            if o.n_in < 6 {
                                return None;
                            }
                            let bop = (o.aux & 0xFFFF) as u16;
                            if !matches!(bop, bin::ADD | bin::SUB | bin::MUL | bin::DIV) {
                                return None;
                            }
                            for k in 2..6 {
                                let inp = self.m.input(o, k);
                                if self.len(inp) != 1 {
                                    return None;
                                }
                                if inp == iv_val {
                                    iv_used_non_affine = true;
                                }
                            }
                            let act_a = (o.aux >> 16) & 1 != 0;
                            let act_b = (o.aux >> 17) & 1 != 0;
                            if act_a && !register_dst(self.m.input(o, 0), 0) {
                                return None;
                            }
                            if act_b && !register_dst(self.m.input(o, 1), 1) {
                                return None;
                            }
                        }
                        adj::TERNARY_RULE => {
                            if o.n_in < 8 || (o.aux & 0xFFFF) as u16 != TERNARY_FMA {
                                return None;
                            }
                            for k in 3..8 {
                                let inp = self.m.input(o, k);
                                if self.len(inp) != 1 {
                                    return None;
                                }
                                if inp == iv_val {
                                    iv_used_non_affine = true;
                                }
                            }
                            let act_a = (o.aux >> 16) & 1 != 0;
                            let act_b = (o.aux >> 17) & 1 != 0;
                            let act_c = (o.aux >> 18) & 1 != 0;
                            if act_a && !register_dst(self.m.input(o, 0), 0) {
                                return None;
                            }
                            if act_b && !register_dst(self.m.input(o, 1), 1) {
                                return None;
                            }
                            if act_c && !register_dst(self.m.input(o, 2), 2) {
                                return None;
                            }
                        }
                        _ => return None,
                    }
                }
                _ => return None,
            }
        }

        // Reject if any indexed outer destination overlaps a body-local cell,
        // a scalar shadow cell, or another indexed destination with a different
        // effective offset (which would create a cross-lane dependency).
        for (idx_a, &(ioff, ilen, iaff)) in index_ranges.iter().enumerate() {
            let iend = ioff + ilen;
            if body_cell_offs.iter().any(|&b| b >= ioff && b < iend) {
                return None;
            }
            if plan
                .shadow_writes
                .iter()
                .any(|sw| sw.adj_off >= ioff && sw.adj_off < iend)
            {
                return None;
            }
            for &(joff, jlen, jaff) in &index_ranges[idx_a + 1..] {
                let jend = joff + jlen;
                let same_eff = match (iaff, jaff) {
                    (Some(a), Some(b)) => ioff + a == joff + b,
                    _ => false,
                };
                if ioff < jend && joff < iend && !same_eff {
                    return None;
                }
            }
        }

        if work_count == 0 {
            return None;
        }
        if iv_used_non_affine {
            plan.val_tiles.push(iv_val);
        }
        // Stack budget (<= MAX_STACK_BUF / 2): the value tiles other than the
        // IV, one for the IV whether or not it is used, the body-local cells,
        // the shadows and two scratch tiles. The interpreter counts the same.
        let n_vals = plan.val_tiles.iter().filter(|&&v| v != iv_val).count();
        let n_tiles = n_vals + 1 + plan.cell_tiles.len() + plan.shadow_writes.len() + 2;
        if (n_tiles as i64) * 512 > MAX_STACK_BUF / 2 {
            return None;
        }
        plan.body_vals = body_vals;
        Some(plan)
    }
}

#[derive(Clone, Copy)]
enum BlockVecSrc {
    Ptr(Value),
    Splat(Value),
}

enum SimdStage {
    Run(Vec<u32>),
    Barrier(u32),
}

struct FusedSimdConsts {
    zero_x2: Value,
    nz_x2: Value,
    one_x2: Value,
    two_x2: Value,
    inf_x2: Value,
    lp_seed_x2: Option<Value>,
}

struct ShadowWrite {
    op_idx: u32,
    occ: u8,
    dst: u32,
    adj_off: i64,
    compensated: bool,
}

#[derive(Default)]
struct BlockSimdPlan {
    val_tiles: Vec<u32>,
    body_vals: HashSet<u32>,
    cell_tiles: Vec<i64>,
    const_vals: HashMap<u32, f64>,
    affine_iv: HashMap<u32, (i32, bool)>,
    contig_checks: Vec<(u32, i32, bool)>,
    reject_ifs: HashMap<u32, bool>,
    target_adds: Vec<(u32, bool)>,
    shadow_writes: Vec<ShadowWrite>,
    uses_adj: bool,
    has_block_callout: bool,
    has_indirect_extract: bool,
    has_check_index: bool,
    has_adj_index: bool,
    has_indirect_adj_index: bool,
    proven_indirect_adj_idx: HashSet<u32>,
    has_in_body_throw: bool,
}

/// The element of an operand of `l` elements that lane `i` reads.
fn bix(l: i64, i: Ix) -> Ix {
    if l == 1 {
        Ix::C(0)
    } else {
        i
    }
}
