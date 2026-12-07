//! Lowering of post-AD StanLIR functions to Cranelift, and compilation to
//! one position-independent code buffer with no relocations.
//!
//! The semantics are those of `Exec` in runtime/src/stanlir_interp.cpp, op
//! by op. Every value lives in `IrFrame::vals` at its `val_offset`, as in
//! the interpreter: Bwd reads what Fwd wrote, kernels get pointers into the
//! slots, and an in-place Insert shares its input's storage. Generated code
//! loads and stores those slots in the interpreter's order and rounds every
//! operation as the interpreter does: no fused multiply-add (except the
//! explicit Fma op on aarch64, which std::fma computes exactly), no
//! reassociation, and libm functions through the frame's callout table.
//!
//! An interpreter `throw` becomes one of two things. One that depends only
//! on the module (an arity or size mismatch) rejects the compile with
//! STANLI_JIT_ERR_BAD_IR, so the runtime keeps the interpreter. One that
//! depends on values calls the callout that stores the same exception
//! (FN_REJECT for std::domain_error, FN_INDEX_ERR, FN_DIV_ZERO) and returns
//! STANLI_JIT_ERR_RUNTIME. Internal invariant failures that the interpreter
//! raises as std::logic_error at run time (tape underflow, no data bound)
//! use FN_REJECT with the same text, so their exception type differs; they
//! cannot happen for IR that build_reverse_ad produced.

use crate::slr1::{op, Fail, FrameOffsets, Module, Op, NONE};
use crate::{fns, Options, ERR_BAD_IR, ERR_INTERNAL, ERR_RELOC, ERR_TOO_LARGE, ERR_UNSUPPORTED};
use crate::{FLAG_VERIFY_IR, NO_ENTRY};
use cranelift_codegen::control::ControlPlane;
use cranelift_codegen::ir::condcodes::{FloatCC, IntCC};
use cranelift_codegen::ir::immediates::Ieee64;
use cranelift_codegen::ir::{
    types, AbiParam, Block, Function, InstBuilder, MemFlagsData, SigRef, Signature, StackSlotData,
    StackSlotKind, Type, UserFuncName, Value,
};
use cranelift_codegen::isa::{CallConv, OwnedTargetIsa};
use cranelift_codegen::settings::{self, Configurable};
use cranelift_codegen::Context;
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext, Variable};

const PTR: Type = types::I64;
const F64: Type = types::F64;
const I64: Type = types::I64;
const I32: Type = types::I32;

/// Containers up to this many elements are unrolled; longer ones loop.
const UNROLL: i64 = 4;
/// Constants up to this many elements become immediates; longer ones are
/// copied from `IrFrame::pool`.
const CONST_IMMEDIATE: i64 = 16;
/// Entry points start on this alignment in the code buffer.
const ENTRY_ALIGN: usize = 16;
/// Deepest region nesting that the recursive lowering accepts.
const MAX_DEPTH: u32 = 200;
/// Largest stack buffer (bytes) for a message or a parallel assignment.
const MAX_STACK_BUF: i64 = 1 << 20;
/// Largest code buffer that a compile may return.
const MAX_CODE: usize = 256 << 20;
/// `sum_grouped` sums at most this many elements in order (kPlainSumMax).
const PLAIN_SUM_MAX: i64 = 32;

// Laws (stanlir.hpp).
const FOR_REVERSE: u8 = 1 << 0;
const LOOP_PUSH_TRIP: u8 = 1 << 1;
const IF_PUSH_BIT: u8 = 1 << 1;
const INSERT_SAVE_OLD: u8 = 1 << 0;
const DESCENDING: u8 = 1 << 0;
const DIV_SAFE_GROUPING: u8 = 1;

// UnaryOp.
mod un {
    pub const NEG: u16 = 0;
    pub const EXP: u16 = 1;
    pub const LOG: u16 = 2;
    pub const LOG1P: u16 = 3;
    pub const EXPM1: u16 = 4;
    pub const SIN: u16 = 5;
    pub const COS: u16 = 6;
    pub const TAN: u16 = 7;
    pub const SQRT: u16 = 8;
    pub const SQUARE: u16 = 9;
    pub const FABS: u16 = 10;
    pub const TANH: u16 = 11;
    pub const SINH: u16 = 12;
    pub const COSH: u16 = 13;
    pub const ATAN: u16 = 14;
    pub const ASIN: u16 = 15;
    pub const ACOS: u16 = 16;
    pub const LGAMMA: u16 = 17;
    pub const ERF: u16 = 18;
    pub const ERFC: u16 = 19;
    pub const FLOOR: u16 = 20;
    pub const CEIL: u16 = 21;
    pub const TRUNC: u16 = 22;
    pub const ROUND: u16 = 23;
    pub const INV: u16 = 24;
    pub const INV_LOGIT: u16 = 25;
    pub const LOGIT: u16 = 26;
    pub const INEG: u16 = 27;
    pub const NOT: u16 = 28;
    pub const COUNT: u16 = 29;
}

// BinaryOp.
mod bin {
    pub const ADD: u16 = 0;
    pub const SUB: u16 = 1;
    pub const MUL: u16 = 2;
    pub const DIV: u16 = 3;
    pub const POW: u16 = 4;
    pub const FMAX: u16 = 5;
    pub const FMIN: u16 = 6;
    pub const ATAN2: u16 = 7;
    pub const HYPOT: u16 = 8;
    pub const IADD: u16 = 9;
    pub const ISUB: u16 = 10;
    pub const IMUL: u16 = 11;
    pub const IDIV: u16 = 12;
    pub const IMOD: u16 = 13;
    pub const AND: u16 = 14;
    pub const OR: u16 = 15;
    // 16: TripCount, the last op that the match in `binary` reaches.
    pub const COUNT: u16 = 17;
}

// AdjMode.
mod adj {
    pub const WHOLE: u16 = 0;
    pub const ASSIGN: u16 = 1;
    pub const INDEX: u16 = 2;
    pub const SLICE: u16 = 3;
    pub const SCATTER: u16 = 4;
    pub const GATHER_FROM: u16 = 5;
    pub const INSERT_PULL: u16 = 6;
    pub const LP: u16 = 7;
    pub const SELECT_ROUTE: u16 = 8;
    pub const UNARY_RULE: u16 = 9;
    pub const BINARY_RULE: u16 = 10;
    pub const TERNARY_RULE: u16 = 11;
    pub const REDUCE_RULE: u16 = 12;
}

// ReduceOp, CastOp, KernelCall.
const REDUCE_SUM: u16 = 0;
const REDUCE_MAX: u16 = 1;
const REDUCE_MIN: u16 = 2;
const REDUCE_LOG_SUM_EXP: u16 = 3;
const CAST_TO_F64: u16 = 0;
const CAST_TO_I32: u16 = 1;
const CAST_TO_I1: u16 = 2;
const CALL_FORWARD_SAVE_SCRATCH: u16 = 1;
const CALL_BACKWARD_POP: u16 = 2;
const CALL_BACKWARD_READ: u16 = 3;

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
    pub entry_offset: [u64; 4],
}

// ---- ISA -------------------------------------------------------------------

struct Target {
    isa: OwnedTargetIsa,
    /// floor/ceil/trunc use the native instruction; otherwise the callout.
    native_round: bool,
    /// The Fma op has a native, exactly rounded instruction.
    native_fma: bool,
}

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
    #[allow(unused_mut)]
    let mut native_round = true;
    #[cfg(target_arch = "x86_64")]
    {
        // The baseline is SSE2. Enable SSE3-4.2 only when this CPU has
        // them; never AVX or FMA, so results never depend on the host.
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
        for name in ["has_avx", "has_avx2", "has_fma"] {
            ib.set(name, "false")
                .map_err(|e| cg(format!("setting {name}: {e}")))?;
        }
        // Without SSE4.1, Cranelift lowers rounding to a libcall.
        native_round = has[2].1;
    }
    let isa = ib
        .finish(flags)
        .map_err(|e| cg(format!("building the ISA: {e}")))?;
    Ok(Target {
        isa,
        native_round,
        native_fma: cfg!(target_arch = "aarch64"),
    })
}

// ---- driver ----------------------------------------------------------------

/// Validates, lowers and compiles every present entry function.
pub fn compile(m: &Module, opt: &Options) -> Result<Compiled, Fail> {
    let target = make_isa(opt)?;
    let mut code: Vec<u8> = Vec::new();
    let mut entry_offset = [NO_ENTRY; 4];
    for k in 0..4 {
        let fi = m.entries[k];
        if fi == NONE {
            continue;
        }
        if let Some(j) = (0..k).find(|&j| m.entries[j] == fi) {
            entry_offset[k] = entry_offset[j];
            continue;
        }
        let bytes = compile_fn(m, fi, &target)
            .map_err(|(rc, msg)| (rc, format!("function {fi} (entry {k}): {msg}")))?;
        while !code.len().is_multiple_of(ENTRY_ALIGN) {
            code.push(0);
        }
        entry_offset[k] = code.len() as u64;
        code.extend_from_slice(&bytes);
        if code.len() > MAX_CODE {
            return Err((
                ERR_TOO_LARGE,
                format!("generated code exceeds {MAX_CODE} bytes"),
            ));
        }
    }
    Ok(Compiled { code, entry_offset })
}

struct Sigs {
    un: SigRef,
    bin: SigRef,
    kernel: SigRef,
    grow: SigRef,
    msg: SigRef,
    div0: SigRef,
    index: SigRef,
}

fn compile_fn(m: &Module, fi: u32, target: &Target) -> Result<Vec<u8>, Fail> {
    let isa = &*target.isa;
    let cc: CallConv = isa.default_call_conv();
    let mut sig = Signature::new(cc);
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
        let sigs = Sigs {
            un: b.import_signature(mk(&[F64], F64)),
            bin: b.import_signature(mk(&[F64, F64], F64)),
            kernel: b.import_signature(mk(&[PTR, PTR, PTR], I32)),
            grow: b.import_signature(mk(&[PTR, I32, I64], I32)),
            msg: b.import_signature(mk(&[PTR, PTR, PTR], I32)),
            div0: b.import_signature(mk(&[PTR], I32)),
            index: b.import_signature(mk(&[PTR, I64, I64], I32)),
        };
        let entry = b.create_block();
        b.append_block_params_for_function_params(entry);
        let frame = b.block_params(entry)[0];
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
            fail,
            uses_adj: false,
        };
        l.b.switch_to_block(start);
        l.region(f.body)?;
        let ok = l.b.ins().iconst(I32, 0);
        l.b.ins().return_(&[ok]);

        l.b.switch_to_block(l.fail);
        let one = l.b.ins().iconst(I32, 1);
        l.b.ins().return_(&[one]);

        // The entry checks that the frame has room for what the module
        // addresses, then starts the body.
        l.b.switch_to_block(checks);
        l.check_frame(
            m.n_vals,
            l.o.n_vals,
            b"StanLIR: the frame has fewer value slots than the module",
        );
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

/// Doubles at `base + 8 * off`.
#[derive(Clone, Copy)]
struct Mem {
    base: Value,
    off: i64,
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
    fail: Block,
    uses_adj: bool,
}

type Body<'c, 'a, 'b> = dyn FnMut(&mut Lower<'a, 'b>, Ix) -> Result<(), Fail> + 'c;

impl<'a, 'b> Lower<'a, 'b> {
    // ---- frame and memory ----

    fn field(&mut self, off: u32) -> Value {
        self.b.ins().load(PTR, fixed(), self.frame, off as i32)
    }
    fn load_i64(&mut self, off: u32) -> Value {
        self.b.ins().load(I64, mem(), self.frame, off as i32)
    }
    fn store_i64(&mut self, x: Value, off: u32) {
        self.b.ins().store(mem(), x, self.frame, off as i32);
    }
    fn len(&self, v: u32) -> i64 {
        self.m.ty(v).len
    }
    fn vm(&mut self, v: u32) -> Mem {
        let base = self.field(self.o.vals);
        Mem {
            base,
            off: self.m.ty(v).off,
        }
    }
    /// Pointer to the first slot of value `v`.
    fn vptr(&mut self, v: u32) -> Value {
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
        Ok(Mem { base, off: at })
    }
    fn cell_ptr(&mut self, oi: u32, o: &Op, v: u32) -> Result<Value, Fail> {
        let c = self.cell(oi, o, v)?;
        Ok(self.b.ins().iadd_imm_s(c.base, c.off * 8))
    }
    fn addr(&mut self, m: Mem, i: Ix) -> (Value, i32) {
        let (base, bytes) = match i {
            Ix::C(c) => (m.base, (m.off + c) * 8),
            Ix::D(v) => {
                let sh = self.b.ins().ishl_imm_s(v, 3);
                (self.b.ins().iadd(m.base, sh), m.off * 8)
            }
        };
        match i32::try_from(bytes) {
            Ok(b) => (base, b),
            Err(_) => (self.b.ins().iadd_imm_s(base, bytes), 0),
        }
    }
    fn ld(&mut self, m: Mem, i: Ix) -> Value {
        let (p, k) = self.addr(m, i);
        self.b.ins().load(F64, mem(), p, k)
    }
    fn st(&mut self, m: Mem, i: Ix, x: Value) {
        let (p, k) = self.addr(m, i);
        self.b.ins().store(mem(), x, p, k);
    }
    /// `m[i] += x`, as one load, add and store.
    fn acc(&mut self, m: Mem, i: Ix, x: Value) {
        let c = self.ld(m, i);
        let s = self.b.ins().fadd(c, x);
        self.st(m, i, s);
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

    /// for i in 0..n (n an i64 value; nothing when n <= 0).
    fn count_loop(&mut self, n: Value, body: &mut Body<'_, 'a, 'b>) -> Result<(), Fail> {
        let var: Variable = self.b.declare_var(I64);
        let zero = self.iconst(0);
        self.b.def_var(var, zero);
        let header = self.b.create_block();
        let bodyb = self.b.create_block();
        let exit = self.b.create_block();
        self.b.ins().jump(header, &[]);
        self.b.switch_to_block(header);
        let i = self.b.use_var(var);
        let go = self.b.ins().icmp(IntCC::SignedLessThan, i, n);
        self.b.ins().brif(go, bodyb, &[], exit, &[]);
        self.b.switch_to_block(bodyb);
        body(self, Ix::D(i))?;
        let next = self.b.ins().iadd_imm_s(i, 1);
        self.b.def_var(var, next);
        self.b.ins().jump(header, &[]);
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
        self.each(len, &mut |l, i| {
            let x = l.ld(src, i);
            l.st(dst, i, x);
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
        let cont = self.b.create_block();
        self.b.ins().brif(status, self.fail, &[], cont, &[]);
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
    fn checked_index(&mut self, raw: Value, size: i64) -> Result<Value, Fail> {
        let lo = self.fconst(-9.0e15);
        let hi = self.fconst(9.0e15);
        let a = self.b.ins().fcmp(FloatCC::GreaterThanOrEqual, raw, lo);
        let c = self.b.ins().fcmp(FloatCC::LessThanOrEqual, raw, hi);
        let i = self.as_i64(raw);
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
            let f = l.fn_ptr(fns::INDEX_ERR);
            let n = l.iconst(size);
            let frame = l.frame;
            l.b.ins().call_indirect(l.sigs.index, f, &[frame, i, n]);
            l.b.ins().jump(l.fail, &[]);
            Ok(())
        })?;
        Ok(i)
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
            let vm = self.vm(v);
            let raw = self.ld(vm, Ix::C(0));
            return Ok(Ix::D(self.checked_index(raw, t.len)?));
        }
        if count != t.rank as usize {
            return bad(
                oi,
                o,
                format!("{count} indices into a rank-{} value", t.rank),
            );
        }
        let mut flat: Option<Value> = None;
        let mut stride: i64 = 1;
        for j in 0..count {
            let d = if t.layout == 0 { j } else { count - 1 - j };
            let v = self.m.input(o, first + d);
            if self.len(v) < 1 {
                return bad(oi, o, "an empty index");
            }
            let vm = self.vm(v);
            let raw = self.ld(vm, Ix::C(0));
            let i = self.checked_index(raw, t.dims[d] as i64)?;
            let term = if stride == 1 {
                i
            } else {
                self.b.ins().imul_imm_s(i, stride)
            };
            flat = Some(match flat {
                None => term,
                Some(f) => self.b.ins().iadd(f, term),
            });
            stride *= t.dims[d] as i64;
        }
        Ok(match flat {
            None => Ix::C(0),
            Some(f) => Ix::D(f),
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
            let f = l.fn_ptr(fns::TAPE_GROW);
            let w = l.b.ins().iconst(I32, which as i64);
            let frame = l.frame;
            let c = l.b.ins().call_indirect(l.sigs.grow, f, &[frame, w, need]);
            let st = l.b.inst_results(c)[0];
            l.check(st);
            Ok(())
        })
    }

    /// TapeArena::push_f64 of `len` doubles at `src`.
    fn push_f64(&mut self, src: Mem, len: i64) -> Result<(), Fail> {
        let top = self.load_i64(self.o.tape_f64_top);
        let need = self.b.ins().iadd_imm_s(top, len);
        self.reserve(0, need)?;
        let data = self.field_mut(self.o.tape_f64);
        let sh = self.b.ins().ishl_imm_s(top, 3);
        let base = self.b.ins().iadd(data, sh);
        self.copy(Mem { base, off: 0 }, src, len)?;
        self.store_i64(need, self.o.tape_f64_top);
        Ok(())
    }
    /// A frame pointer field that callouts may change (the tape storage).
    fn field_mut(&mut self, off: u32) -> Value {
        self.b.ins().load(PTR, mem(), self.frame, off as i32)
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
        let ranges = |vs: &[u32]| -> Vec<(i64, i64)> {
            vs.iter()
                .map(|&v| (self.m.ty(v).off, self.m.ty(v).len))
                .filter(|r| r.1 > 0)
                .collect()
        };
        let s = ranges(src);
        let d = ranges(dst);
        let total = |r: &[(i64, i64)]| r.iter().map(|x| x.1).sum::<i64>();
        if total(&s) != total(&d) {
            return bad(
                oi,
                o,
                format!("assigns {} elements to {} elements", total(&s), total(&d)),
            );
        }
        // Split both lists at every boundary: (src, dst, len) segments.
        let mut segs = Vec::new();
        let (mut i, mut j, mut si, mut dj) = (0usize, 0usize, 0i64, 0i64);
        while i < s.len() && j < d.len() {
            let n = (s[i].1 - si).min(d[j].1 - dj);
            segs.push((s[i].0 + si, d[j].0 + dj, n));
            si += n;
            dj += n;
            if si == s[i].1 {
                i += 1;
                si = 0;
            }
            if dj == d[j].1 {
                j += 1;
                dj = 0;
            }
        }
        // Copying a slot onto itself changes nothing, even in parallel.
        segs.retain(|&(a, b, _)| a != b);
        let overlaps = |a: (i64, i64), b: (i64, i64)| a.0 < b.0 + b.1 && b.0 < a.0 + a.1;
        let hazard = segs.iter().any(|&(_, dst0, n)| {
            segs.iter()
                .any(|&(src0, _, k)| overlaps((dst0, n), (src0, k)))
        });
        let vals = self.field(self.o.vals);
        if !hazard {
            for (a, b, n) in segs {
                self.copy(Mem { base: vals, off: b }, Mem { base: vals, off: a }, n)?;
            }
            return Ok(());
        }
        let n_tmp: i64 = segs.iter().map(|x| x.2).sum();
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
        for &(a, _, n) in &segs {
            self.copy(Mem { base: tmp, off: at }, Mem { base: vals, off: a }, n)?;
            at += n;
        }
        at = 0;
        for &(_, b, n) in &segs {
            self.copy(Mem { base: vals, off: b }, Mem { base: tmp, off: at }, n)?;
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
        let mut y = None;
        for &oi in &self.m.regions[ri].ops {
            let o = self.m.ops[oi as usize];
            if o.kind == op::YIELD {
                y = Some(oi);
                break;
            }
            self.op(oi, &o)?;
        }
        self.depth -= 1;
        self.on_stack[ri] = false;
        Ok(y)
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
                let ym = self.vm(y);
                if n <= CONST_IMMEDIATE {
                    for k in 0..n {
                        let x = self.fconst(self.m.pool[(at + k) as usize]);
                        self.st(ym, Ix::C(k), x);
                    }
                } else {
                    let pool = self.field(self.o.pool);
                    self.copy(
                        ym,
                        Mem {
                            base: pool,
                            off: at,
                        },
                        n,
                    )?;
                }
            }
            op::ARG => {
                need(0, 1)?;
                let y = self.m.output(o, 0);
                let data = self.field(self.o.data);
                let null = self.b.ins().icmp_imm_s(IntCC::Equal, data, 0);
                self.raise_if(null, b"StanLIR: no data bound")?;
                let ym = self.vm(y);
                self.copy(
                    ym,
                    Mem {
                        base: data,
                        off: o.aux as i64,
                    },
                    self.len(y),
                )?;
            }
            op::UNARY => self.unary(oi, o)?,
            op::BINARY => self.binary(oi, o)?,
            op::TERNARY => {
                need(3, 1)?;
                if o.sub != 0 {
                    return bad(oi, o, format!("unknown ternary op {}", o.sub));
                }
                if !self.native_fma {
                    return unsupported(
                        oi,
                        o,
                        "Fma needs a fused multiply-add instruction; this target's \
                         baseline has none and std::fma has no callout",
                    );
                }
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
                    let x = l.ld(am, bix(la, i));
                    let z = l.ld(bm, bix(lb, i));
                    let w = l.ld(cm, bix(lc, i));
                    let r = l.b.ins().fma(x, z, w);
                    l.st(ym, i, r);
                    Ok(())
                })?;
            }
            op::CMP => {
                need(2, 1)?;
                let cc = match o.sub {
                    0 => FloatCC::LessThan,
                    1 => FloatCC::LessThanOrEqual,
                    2 => FloatCC::GreaterThan,
                    3 => FloatCC::GreaterThanOrEqual,
                    4 => FloatCC::Equal,
                    5 => FloatCC::NotEqual,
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
                let n = self.len(y);
                if self.len(idx) < n {
                    return bad(oi, o, "fewer indices than outputs");
                }
                let size = self.len(x);
                let (xm, im, ym) = (self.vm(x), self.vm(idx), self.vm(y));
                self.each(n, &mut |l, i| {
                    let raw = l.ld(im, i);
                    let k = l.checked_index(raw, size)?;
                    let v = l.ld(xm, Ix::D(k));
                    l.st(ym, i, v);
                    Ok(())
                })?;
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
                self.each(n_idx, &mut |l, k| {
                    let n = if desc { l.rev(n_idx, k) } else { k };
                    let raw = l.ld(im, n);
                    let at = l.checked_index(raw, size)?;
                    let x = l.ld(vm, bix(lv, n));
                    l.acc(ym, Ix::D(at), x);
                    Ok(())
                })?;
            }
            op::BROADCAST => {
                need(1, 1)?;
                let (x, y) = (self.m.input(o, 0), self.m.output(o, 0));
                if self.len(x) < 1 {
                    return bad(oi, o, "broadcast of an empty value");
                }
                let (xm, ym) = (self.vm(x), self.vm(y));
                let v = self.ld(xm, Ix::C(0));
                self.each(self.len(y), &mut |l, i| {
                    l.st(ym, i, v);
                    Ok(())
                })?;
            }
            op::RESHAPE | op::COPY => {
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
                    let vals = self.field(self.o.vals);
                    self.copy(
                        Mem {
                            base: vals,
                            off: at,
                        },
                        xm,
                        self.len(x),
                    )?;
                    at += self.len(x);
                }
            }
            op::REDUCE => self.reduce(oi, o)?,
            op::CALL_KERNEL | op::RNG => self.kernel(oi, o)?,
            op::FOR => self.lower_for(oi, o)?,
            op::WHILE => self.lower_while(oi, o)?,
            op::IF => self.lower_if(oi, o)?,
            op::YIELD => {}
            op::TARGET_ADD => {
                need(1, 0)?;
                let x = self.m.input(o, 0);
                let xm = self.vm(x);
                let s = self.b.declare_var(F64);
                let zero = self.fconst(0.0);
                self.b.def_var(s, zero);
                self.each(self.len(x), &mut |l, i| {
                    let v = l.ld(xm, i);
                    let cur = l.b.use_var(s);
                    let next = l.b.ins().fadd(cur, v);
                    l.b.def_var(s, next);
                    Ok(())
                })?;
                let sum = self.b.use_var(s);
                let lp = self.b.ins().load(F64, mem(), self.frame, self.o.lp as i32);
                let lp = self.b.ins().fadd(lp, sum);
                self.b.ins().store(mem(), lp, self.frame, self.o.lp as i32);
            }
            op::REJECT => {
                let text = self.message_text(oi, o)?;
                self.raise(&text)?;
                // Ops after an unconditional reject are unreachable.
                let dead = self.b.create_block();
                self.b.switch_to_block(dead);
            }
            op::FATAL_ERROR => {
                return unsupported(
                    oi,
                    o,
                    "fatal_error has no callout that raises stanli::FatalError",
                )
            }
            op::PRINT => {
                let text = self.message_text(oi, o)?;
                let (p, n) = self.message(&text)?;
                let f = self.fn_ptr(fns::PRINT);
                let frame = self.frame;
                let c = self.b.ins().call_indirect(self.sigs.msg, f, &[frame, p, n]);
                let st = self.b.inst_results(c)[0];
                self.check(st);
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
                    self.copy(ym, Mem { base, off: at }, self.len(y))?;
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
            op::ADJ_ACCUM => self.adj_accum(oi, o)?,
            op::ADJ_ZERO => {
                need(1, 0)?;
                let v = self.m.input(o, 0);
                let c = self.cell(oi, o, v)?;
                let lv = self.len(v);
                let zero = self.fconst(0.0);
                if o.n_in == 1 {
                    self.each(lv, &mut |l, i| {
                        l.st(c, i, zero);
                        Ok(())
                    })?;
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

    fn message_text(&self, oi: u32, o: &Op) -> Result<Vec<u8>, Fail> {
        let Some(text) = self.m.messages.get(o.aux as usize) else {
            return bad(oi, o, format!("message {} does not exist", o.aux));
        };
        if o.n_in > 0 {
            return unsupported(
                oi,
                o,
                "a message with values needs the runtime's ostream formatting, \
                 which has no callout",
            );
        }
        Ok(text.clone())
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
            un::INV_LOGIT => return unsupported(oi, o, "inv_logit (stan::math) has no callout"),
            un::LOGIT => return unsupported(oi, o, "logit (stan::math) has no callout"),
            s if s >= un::COUNT => return bad(oi, o, format!("unknown unary op {s}")),
            _ => {}
        }
        let (xm, ym) = (self.vm(x), self.vm(y));
        self.each(n, &mut |l, i| {
            let v = l.ld(xm, i);
            let r = if let Some(id) = callout {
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
        match sub {
            bin::FMAX | bin::FMIN => {
                return unsupported(
                    oi,
                    o,
                    "std::fmax/fmin have no callout, and libms differ on signed zeros",
                )
            }
            bin::ATAN2 => return unsupported(oi, o, "atan2 has no callout"),
            bin::HYPOT => return unsupported(oi, o, "hypot has no callout"),
            s if s >= bin::COUNT => return bad(oi, o, format!("unknown binary op {s}")),
            _ => {}
        }
        let (la, lb) = (self.len(a), self.len(b));
        let (am, bm, ym) = (self.vm(a), self.vm(b), self.vm(y));
        self.each(n, &mut |l, i| {
            let x = l.ld(am, bix(la, i));
            let z = l.ld(bm, bix(lb, i));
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
                bin::IDIV | bin::IMOD => l.int_div(sub == bin::IMOD, x, z),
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

    /// int_arith Div/Mod: -1 wraps (0 - a, remainder 0), 0 raises
    /// stan::math::divide's error through FN_DIV_ZERO.
    fn int_div(&mut self, modulo: bool, x: Value, z: Value) -> Value {
        let p = self.b.ins().fcvt_to_sint_sat(I32, x);
        let q = self.b.ins().fcvt_to_sint_sat(I32, z);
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
        let f = self.fn_ptr(fns::DIV_ZERO);
        let frame = self.frame;
        self.b.ins().call_indirect(self.sigs.div0, f, &[frame]);
        self.b.ins().jump(self.fail, &[]);
        self.b.switch_to_block(divide);
        let v = if modulo {
            self.b.ins().srem(p, q)
        } else {
            self.b.ins().sdiv(p, q)
        };
        self.b.ins().jump(merge, &[v.into()]);
        self.b.switch_to_block(merge);
        self.b.ins().fcvt_from_sint(F64, r)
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
                let tm = Mem { base, off: 0 };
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
                let (p, k) = self.addr(xm, at);
                let base = self.b.ins().iadd_imm_s(p, k as i64);
                self.push_f64(Mem { base, off: 0 }, 1)?;
            }
            if !same {
                self.copy(ym, xm, size)?;
            }
            let val = self.ld(vm, Ix::C(0));
            self.st(ym, at, val);
        }
        Ok(())
    }

    fn reduce(&mut self, oi: u32, o: &Op) -> Result<(), Fail> {
        if o.n_in < 1 || o.n_out < 1 {
            return bad(oi, o, "needs 1 input and 1 output");
        }
        let (x, y) = (self.m.input(o, 0), self.m.output(o, 0));
        let n = self.len(x);
        let (xm, ym) = (self.vm(x), self.vm(y));
        let r = match o.sub {
            REDUCE_SUM => {
                // sum_grouped: in order up to kPlainSumMax; the other
                // groupings (Eigen packets, phases, pairwise, compensated)
                // would need their exact association order.
                if o.law != 0 || n > PLAIN_SUM_MAX {
                    return unsupported(
                        oi,
                        o,
                        format!(
                            "sum grouping {} over {n} elements is not the plain in-order sum",
                            o.law
                        ),
                    );
                }
                let s = self.b.declare_var(F64);
                let zero = self.fconst(0.0);
                self.b.def_var(s, zero);
                self.each(n, &mut |l, i| {
                    let v = l.ld(xm, i);
                    let cur = l.b.use_var(s);
                    let next = l.b.ins().fadd(cur, v);
                    l.b.def_var(s, next);
                    Ok(())
                })?;
                if n == 0 {
                    self.fconst(0.0)
                } else {
                    self.b.use_var(s)
                }
            }
            REDUCE_MAX | REDUCE_MIN => {
                let mx = o.sub == REDUCE_MAX;
                let r = self.b.declare_var(F64);
                let init = if n > 0 {
                    self.ld(xm, Ix::C(0))
                } else {
                    self.fconst(if mx { f64::NEG_INFINITY } else { f64::INFINITY })
                };
                self.b.def_var(r, init);
                if n > 1 {
                    let xs = Mem {
                        base: xm.base,
                        off: xm.off + 1,
                    };
                    self.each(n - 1, &mut |l, i| {
                        let v = l.ld(xs, i);
                        let cur = l.b.use_var(r);
                        let cc = if mx {
                            FloatCC::GreaterThan
                        } else {
                            FloatCC::LessThan
                        };
                        let c = l.b.ins().fcmp(cc, v, cur);
                        let next = l.b.ins().select(c, v, cur);
                        l.b.def_var(r, next);
                        Ok(())
                    })?;
                }
                self.b.use_var(r)
            }
            REDUCE_LOG_SUM_EXP => {
                return unsupported(oi, o, "log_sum_exp (stan::math) has no callout")
            }
            s => return bad(oi, o, format!("unknown reduction {s}")),
        };
        self.st(ym, Ix::C(0), r);
        Ok(())
    }

    // ---- kernels ----

    fn desc(&mut self, ctx: Value, at: u32, data: Value, len: i64) {
        self.b.ins().store(mem(), data, ctx, at as i32);
        let n = self.iconst(len);
        self.b.ins().store(mem(), n, ctx, at as i32 + 8);
    }

    fn kernel(&mut self, oi: u32, o: &Op) -> Result<(), Fail> {
        let site_ix = o.aux as usize;
        let Some(site) = self.m.sites.get(site_ix) else {
            return bad(oi, o, format!("kernel site {site_ix} does not exist"));
        };
        let (variant, unit_seed, len) = (site.variant, site.unit_seed, site.scratch_len);
        let call = o.sub;
        if call > CALL_BACKWARD_READ {
            return bad(oi, o, format!("unknown kernel call {call}"));
        }
        let backward = call == CALL_BACKWARD_POP || call == CALL_BACKWARD_READ;
        let o_ = self.o;
        // KernelCtx& ctx = frame.ctxs[site]. The interpreter resets it to
        // KernelCtx{} and sets the site's fields. Generated code stores every
        // field that the frame offsets name, except idata, n_idata and udata:
        // the runtime installs those site constants in ctxs[site] once (SLR1
        // does not carry udata). Fields without an offset keep the values
        // that the runtime gave them.
        let ctxs = self.field(o_.ctxs);
        let ctx = self
            .b
            .ins()
            .iadd_imm_s(ctxs, site_ix as i64 * o_.ctx_size as i64);
        let v8 = self.b.ins().iconst(types::I8, variant as i64);
        self.b.ins().store(mem(), v8, ctx, o_.ctx_variant as i32);
        let u8v = self.b.ins().iconst(types::I8, (unit_seed != 0) as i64);
        self.b.ins().store(mem(), u8v, ctx, o_.ctx_unit_seed as i32);
        let es = self.field(o_.eval_state);
        self.b.ins().store(mem(), es, ctx, o_.ctx_eval_state as i32);
        let null = self.iconst(0);
        let fzero = self.fconst(0.0);
        let mut ins: Vec<(Value, i64)> = Vec::new();
        let mut in_adj: Vec<(Value, i64)> = Vec::new();
        let (out, out2, out_adj_vec, out_adj, out2_adj);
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
                ins.push((self.vptr(v), self.len(v)));
            }
            let y = self.m.output(o, 0);
            out = (self.vptr(y), self.len(y));
            out2 = if o.n_out > 1 {
                let y2 = self.m.output(o, 1);
                (self.vptr(y2), self.len(y2))
            } else {
                (null, 0)
            };
            out_adj_vec = (null, 0);
            out_adj = fzero;
            out2_adj = fzero;
        } else {
            // orig inputs (n), primal inputs (n), orig outputs (k), primal
            // outputs (k), with n = law.
            let n = o.law as usize;
            if n > 6 {
                return bad(oi, o, "a kernel takes at most 6 inputs");
            }
            let rest = (o.n_in as usize).checked_sub(2 * n).unwrap_or(1);
            if !rest.is_multiple_of(2) || rest < 2 {
                return bad(oi, o, "backward operands are not 2n + 2k");
            }
            let k_out = rest / 2;
            for k in 0..n {
                let (orig, val) = (self.m.input(o, k), self.m.input(o, n + k));
                ins.push((self.vptr(val), self.len(val)));
                let p = if self.has_cell(orig) {
                    self.cell_ptr(oi, o, orig)?
                } else {
                    null
                };
                in_adj.push((p, self.len(orig)));
            }
            let (out0, val0) = (self.m.input(o, 2 * n), self.m.input(o, 2 * n + k_out));
            out = (self.vptr(val0), self.len(val0));
            if self.has_cell(out0) {
                let c = self.cell(oi, o, out0)?;
                let p = self.b.ins().iadd_imm_s(c.base, c.off * 8);
                out_adj_vec = (p, self.len(out0));
                out_adj = if self.len(out0) > 0 {
                    self.ld(c, Ix::C(0))
                } else {
                    return bad(oi, o, "an empty output with an adjoint");
                };
            } else {
                out_adj_vec = (null, self.len(out0));
                out_adj = fzero;
            }
            if k_out > 1 {
                let (out1, val1) = (
                    self.m.input(o, 2 * n + 1),
                    self.m.input(o, 2 * n + k_out + 1),
                );
                out2 = (self.vptr(val1), self.len(val1));
                out2_adj = if self.has_cell(out1) && self.len(out1) > 0 {
                    let c = self.cell(oi, o, out1)?;
                    self.ld(c, Ix::C(0))
                } else {
                    fzero
                };
            } else {
                out2 = (null, 0);
                out2_adj = fzero;
            }
        }
        for k in 0..6 {
            let (p, n) = ins.get(k).copied().unwrap_or((null, 0));
            self.desc(ctx, o_.ctx_in + 16 * k as u32, p, n);
            let (p, n) = in_adj.get(k).copied().unwrap_or((null, 0));
            self.desc(ctx, o_.ctx_in_adj + 16 * k as u32, p, n);
        }
        let n_in = self.b.ins().iconst(I32, ins.len() as i64);
        self.b.ins().store(mem(), n_in, ctx, o_.ctx_n_in as i32);
        self.desc(ctx, o_.ctx_out, out.0, out.1);
        self.desc(ctx, o_.ctx_out2, out2.0, out2.1);
        self.desc(ctx, o_.ctx_out_adj_vec, out_adj_vec.0, out_adj_vec.1);
        self.b
            .ins()
            .store(mem(), out_adj, ctx, o_.ctx_out_adj as i32);
        self.b
            .ins()
            .store(mem(), out2_adj, ctx, o_.ctx_out2_adj as i32);
        self.b.ins().store(mem(), null, ctx, o_.ctx_scratch as i32);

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
                let pos_off = if call == CALL_BACKWARD_READ {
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
                self.b
                    .ins()
                    .store(mem(), scratch, ctx, o_.ctx_scratch as i32);
                let p = self.b.ins().iadd_imm_s(pos, -(len + 1));
                let p = self.b.ins().isub(p, pad);
                self.store_i64(p, pos_off);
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
        let f = self.fn_ptr(fns::CALL_KERNEL);
        let frame = self.frame;
        let c = self
            .b
            .ins()
            .call_indirect(self.sigs.kernel, f, &[ctx, kfn, frame]);
        let st = self.b.inst_results(c)[0];
        self.check(st);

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

    fn lower_for(&mut self, oi: u32, o: &Op) -> Result<(), Fail> {
        if o.n_regions < 1 || o.n_in < 1 {
            return bad(oi, o, "needs a body and a trip count or bounds");
        }
        let body = self.m.region_of(o, 0);
        if o.law & FOR_REVERSE != 0 {
            let tm = self.vm(self.m.input(o, 0));
            let tv = self.ld(tm, Ix::C(0));
            let trip = self.as_i64(tv);
            return self.count_loop(trip, &mut |l, _| {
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
        let lm = self.vm(self.m.input(o, 0));
        let hm = self.vm(self.m.input(o, 1));
        let lv = self.ld(lm, Ix::C(0));
        let hv = self.ld(hm, Ix::C(0));
        let lo = self.as_i64(lv);
        let hi = self.as_i64(hv);
        let d = self.b.ins().isub(hi, lo);
        let t = self.b.ins().iadd_imm_s(d, 1);
        let zero = self.iconst(0);
        let pos = self.b.ins().icmp(IntCC::SignedGreaterThan, t, zero);
        let trip = self.b.ins().select(pos, t, zero);
        self.assign(oi, o, &init, &carried)?;
        let iv = self.vm(args[0]);
        self.count_loop(trip, &mut |l, t| {
            let Ix::D(t) = t else { unreachable!() };
            let i = l.b.ins().iadd(lo, t);
            let fi = l.i_to_f(i);
            l.st(iv, Ix::C(0), fi);
            let y = l.region(body)?;
            let ys = l.yield_of(oi, o, y, 0, carried.len())?;
            l.assign(oi, o, &ys, &carried)
        })?;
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
        let count = self.b.declare_var(I64);
        let zero = self.iconst(0);
        self.b.def_var(count, zero);
        let header = self.b.create_block();
        let exit = self.b.create_block();
        let cont = self.b.create_block();
        let done = self.b.create_block();
        self.b.ins().jump(header, &[]);
        self.b.switch_to_block(header);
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
        self.b.ins().brif(stop, exit, &[], cont, &[]);

        self.b.switch_to_block(exit);
        let outs = self.outs(o);
        let fwd = self.yield_of(oi, o, y, 1, outs.len())?;
        self.assign(oi, o, &fwd, &outs)?;
        self.b.ins().jump(done, &[]);

        self.b.switch_to_block(cont);
        let fwd = self.yield_of(oi, o, y, 1, a_args.len())?;
        self.assign(oi, o, &fwd, &a_args)?;
        let y2 = self.region(after)?;
        let back = self.yield_of(oi, o, y2, 0, b_args.len())?;
        self.assign(oi, o, &back, &b_args)?;
        let c = self.b.use_var(count);
        let c1 = self.b.ins().iadd_imm_s(c, 1);
        self.b.def_var(count, c1);
        self.b.ins().jump(header, &[]);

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
        self.b.ins().brif(c, then_b, &[], else_b, &[]);
        let outs = self.outs(o);
        for (blk, k) in [(then_b, 0), (else_b, 1)] {
            self.b.switch_to_block(blk);
            let y = self.region(self.m.region_of(o, k))?;
            if !outs.is_empty() {
                let ys = self.yield_of(oi, o, y, 0, outs.len())?;
                self.assign(oi, o, &ys, &outs)?;
            }
            self.b.ins().jump(merge, &[]);
        }
        self.b.switch_to_block(merge);
        if o.law & IF_PUSH_BIT != 0 {
            self.push_bit(c)?;
        }
        Ok(())
    }

    // ---- adjoints ----

    fn adj_accum(&mut self, oi: u32, o: &Op) -> Result<(), Fail> {
        let need = |n: u16| -> Result<(), Fail> {
            if o.n_in < n {
                return bad(oi, o, format!("adjoint mode {} needs {n} operands", o.sub));
            }
            Ok(())
        };
        match o.sub {
            adj::WHOLE => {
                need(2)?;
                let (dst, src) = (self.m.input(o, 0), self.m.input(o, 1));
                let c = self.cell(oi, o, dst)?;
                let s = self.vm(src);
                let (ld, ls) = (self.len(dst), self.len(src));
                if ld == ls {
                    self.each(ld, &mut |l, i| {
                        let x = l.ld(s, i);
                        l.acc(c, i, x);
                        Ok(())
                    })?;
                } else if ld == 1 {
                    self.each(ls, &mut |l, i| {
                        let x = l.ld(s, i);
                        l.acc(c, Ix::C(0), x);
                        Ok(())
                    })?;
                } else if ls == 1 {
                    self.each(ld, &mut |l, i| {
                        let x = l.ld(s, Ix::C(0));
                        l.acc(c, i, x);
                        Ok(())
                    })?;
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
                let s = Mem {
                    base: s.base,
                    off: s.off + o.aux as i64,
                };
                self.each(ld, &mut |l, i| {
                    let x = l.ld(s, i);
                    l.acc(c, i, x);
                    Ok(())
                })?;
            }
            adj::SCATTER => {
                need(3)?;
                let (dst, src, idx) = (self.m.input(o, 0), self.m.input(o, 1), self.m.input(o, 2));
                let (n_idx, ls, size) = (self.len(idx), self.len(src), self.len(dst));
                if ls != 1 && ls < n_idx {
                    return bad(oi, o, "source shorter than the indices");
                }
                let c = self.cell(oi, o, dst)?;
                let (sm, im) = (self.vm(src), self.vm(idx));
                let desc = o.law & DESCENDING != 0;
                self.each(n_idx, &mut |l, k| {
                    let n = if desc { l.rev(n_idx, k) } else { k };
                    let raw = l.ld(im, n);
                    let at = l.checked_index(raw, size)?;
                    let x = l.ld(sm, bix(ls, n));
                    l.acc(c, Ix::D(at), x);
                    Ok(())
                })?;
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
                if o.n_in == 3 && self.m.ty(self.m.input(o, 2)).rank >= 1 {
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
                let t = self
                    .b
                    .ins()
                    .load(F64, mem(), self.frame, self.o.lp_adj as i32);
                self.each(self.len(dst), &mut |l, i| {
                    l.acc(c, i, t);
                    Ok(())
                })?;
            }
            adj::SELECT_ROUTE => {
                need(3)?;
                let (dst, cnd, seed) = (self.m.input(o, 0), self.m.input(o, 1), self.m.input(o, 2));
                let (lc, ld, n) = (self.len(cnd), self.len(dst), self.len(seed));
                self.bcast(oi, o, &[cnd, dst], n)?;
                let cd = self.cell(oi, o, dst)?;
                let (cm, sm) = (self.vm(cnd), self.vm(seed));
                let want = o.aux != 0;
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
            adj::UNARY_RULE => self.unary_rule(oi, o)?,
            adj::BINARY_RULE => self.binary_rule(oi, o)?,
            adj::TERNARY_RULE => {
                need(8)?;
                if o.aux & 0xFFFF != 0 {
                    return bad(oi, o, "unknown ternary op");
                }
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
                self.each(n, &mut |l, i| {
                    let t = l.ld(sm, i);
                    let (ia, ib) = (bix(la, i), bix(lb, i));
                    if let Some(ca) = cells[0] {
                        let bv = l.ld(bm, ib);
                        let x = l.b.ins().fmul(t, bv);
                        l.acc(ca, ia, x);
                    }
                    if let Some(cb) = cells[1] {
                        let av = l.ld(am, ia);
                        let x = l.b.ins().fmul(t, av);
                        l.acc(cb, ib, x);
                    }
                    if let Some(cc) = cells[2] {
                        l.acc(cc, bix(lc, i), t);
                    }
                    Ok(())
                })?;
            }
            adj::REDUCE_RULE => {
                need(4)?;
                let (dst, x, y) = (self.m.input(o, 0), self.m.input(o, 1), self.m.input(o, 2));
                let n = self.len(dst);
                let c = self.cell(oi, o, dst)?;
                let tm = self.vm(self.m.input(o, 3));
                let t = self.ld(tm, Ix::C(0));
                match o.aux as u16 {
                    REDUCE_SUM if o.aux <= 0xFFFF => {
                        self.each(n, &mut |l, i| {
                            l.acc(c, i, t);
                            Ok(())
                        })?;
                    }
                    REDUCE_MAX | REDUCE_MIN if o.aux <= 0xFFFF => {
                        if self.len(x) < n {
                            return bad(oi, o, "input shorter than the cell");
                        }
                        let (xm, ym) = (self.vm(x), self.vm(y));
                        let r = self.ld(ym, Ix::C(0));
                        let r_nan = self.is_nan(r);
                        // The first k with x[k] == r, or both NaN.
                        let done = self.b.create_block();
                        let nv = self.iconst(n);
                        let var = self.b.declare_var(I64);
                        let zero = self.iconst(0);
                        self.b.def_var(var, zero);
                        let header = self.b.create_block();
                        let body = self.b.create_block();
                        let hit = self.b.create_block();
                        let next = self.b.create_block();
                        self.b.ins().jump(header, &[]);
                        self.b.switch_to_block(header);
                        let k = self.b.use_var(var);
                        let go = self.b.ins().icmp(IntCC::SignedLessThan, k, nv);
                        self.b.ins().brif(go, body, &[], done, &[]);
                        self.b.switch_to_block(body);
                        let xv = self.ld(xm, Ix::D(k));
                        let eq = self.b.ins().fcmp(FloatCC::Equal, xv, r);
                        let x_nan = self.is_nan(xv);
                        let both = self.b.ins().band(x_nan, r_nan);
                        let m = self.b.ins().bor(eq, both);
                        self.b.ins().brif(m, hit, &[], next, &[]);
                        self.b.switch_to_block(hit);
                        self.acc(c, Ix::D(k), t);
                        self.b.ins().jump(done, &[]);
                        self.b.switch_to_block(next);
                        let k1 = self.b.ins().iadd_imm_s(k, 1);
                        self.b.def_var(var, k1);
                        self.b.ins().jump(header, &[]);
                        self.b.switch_to_block(done);
                    }
                    REDUCE_LOG_SUM_EXP if o.aux <= 0xFFFF => {
                        if self.len(x) < n {
                            return bad(oi, o, "input shorter than the cell");
                        }
                        let (xm, ym) = (self.vm(x), self.vm(y));
                        self.each(n, &mut |l, i| {
                            let xv = l.ld(xm, i);
                            let yv = l.ld(ym, Ix::C(0));
                            let d = l.b.ins().fsub(xv, yv);
                            let e = l.call_un(fns::EXP, d);
                            let v = l.b.ins().fmul(t, e);
                            l.acc(c, i, v);
                            Ok(())
                        })?;
                    }
                    _ => return bad(oi, o, format!("unknown reduction {}", o.aux)),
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
        let op_ = o.aux;
        if op_ >= un::COUNT as u32 {
            return bad(oi, o, format!("unknown unary op {op_}"));
        }
        let op_ = op_ as u16;
        match op_ {
            un::LGAMMA => {
                return unsupported(
                    oi,
                    o,
                    "the lgamma pullback needs digamma, which has no callout",
                )
            }
            un::INV_LOGIT => {
                return unsupported(
                    oi,
                    o,
                    "the inv_logit pullback needs logistic_slope, which has no callout",
                )
            }
            un::FLOOR | un::CEIL | un::TRUNC | un::ROUND | un::INEG | un::NOT => return Ok(()),
            _ => {}
        }
        let n = self.len(seed);
        for v in [dst, x, y] {
            if self.len(v) < n {
                return bad(oi, o, "operand shorter than the seed");
            }
        }
        let c = self.cell(oi, o, dst)?;
        let (xm, ym, sm) = (self.vm(x), self.vm(y), self.vm(seed));
        // kTwoOverSqrtPi (1.12837916709551257390) rounds to this double.
        const TWO_OVER_SQRT_PI: f64 = std::f64::consts::FRAC_2_SQRT_PI;
        self.each(n, &mut |l, i| {
            let t = l.ld(sm, i);
            let xv = l.ld(xm, i);
            match op_ {
                un::NEG => l.dec(c, i, t),
                un::EXP => {
                    let yv = l.ld(ym, i);
                    let v = l.b.ins().fmul(t, yv);
                    l.acc(c, i, v);
                }
                un::LOG => {
                    let v = l.b.ins().fdiv(t, xv);
                    l.acc(c, i, v);
                }
                un::LOG1P => {
                    let one = l.fconst(1.0);
                    let d = l.b.ins().fadd(one, xv);
                    let v = l.b.ins().fdiv(t, d);
                    l.acc(c, i, v);
                }
                un::EXPM1 => {
                    let yv = l.ld(ym, i);
                    let one = l.fconst(1.0);
                    let d = l.b.ins().fadd(yv, one);
                    let v = l.b.ins().fmul(t, d);
                    l.acc(c, i, v);
                }
                un::SIN => {
                    let cs = l.call_un(fns::COS, xv);
                    let v = l.b.ins().fmul(t, cs);
                    l.acc(c, i, v);
                }
                un::COS => {
                    let s = l.call_un(fns::SIN, xv);
                    let ns = l.b.ins().fneg(s);
                    let v = l.b.ins().fmul(t, ns);
                    l.acc(c, i, v);
                }
                un::TAN => {
                    let yv = l.ld(ym, i);
                    let yy = l.b.ins().fmul(yv, yv);
                    let one = l.fconst(1.0);
                    let d = l.b.ins().fadd(one, yy);
                    let v = l.b.ins().fmul(t, d);
                    l.acc(c, i, v);
                }
                un::SQRT => {
                    let yv = l.ld(ym, i);
                    let nz = l.nonzero(yv);
                    l.cold_if(nz, false, |l| {
                        let two = l.fconst(2.0);
                        let d = l.b.ins().fmul(two, yv);
                        let v = l.b.ins().fdiv(t, d);
                        l.acc(c, i, v);
                        Ok(())
                    })?;
                }
                un::SQUARE => {
                    let two = l.fconst(2.0);
                    let t2 = l.b.ins().fmul(t, two);
                    let v = l.b.ins().fmul(t2, xv);
                    l.acc(c, i, v);
                }
                un::FABS => {
                    // fabs_rule: NaN poisons the cell; zero drops the seed.
                    let nan = l.is_nan(xv);
                    let z = l.fconst(0.0);
                    let pos = l.b.ins().fcmp(FloatCC::GreaterThan, xv, z);
                    let neg = l.b.ins().fcmp(FloatCC::LessThan, xv, z);
                    let cur = l.ld(c, i);
                    let plus = l.b.ins().fadd(cur, t);
                    let minus = l.b.ins().fsub(cur, t);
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
                    l.acc(c, i, v);
                }
                un::SINH => {
                    let ch = l.call_un(fns::COSH, xv);
                    let v = l.b.ins().fmul(t, ch);
                    l.acc(c, i, v);
                }
                un::COSH => {
                    let sh = l.call_un(fns::SINH, xv);
                    let v = l.b.ins().fmul(t, sh);
                    l.acc(c, i, v);
                }
                un::ATAN => {
                    let xx = l.b.ins().fmul(xv, xv);
                    let one = l.fconst(1.0);
                    let d = l.b.ins().fadd(one, xx);
                    let v = l.b.ins().fdiv(t, d);
                    l.acc(c, i, v);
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
                    l.acc(c, i, v);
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
                    l.acc(c, i, v);
                }
                un::INV => {
                    let nt = l.b.ins().fneg(t);
                    let xx = l.b.ins().fmul(xv, xv);
                    let v = l.b.ins().fdiv(nt, xx);
                    l.acc(c, i, v);
                }
                un::LOGIT => {
                    let xx = l.b.ins().fmul(xv, xv);
                    let d = l.b.ins().fsub(xv, xx);
                    let v = l.b.ins().fdiv(t, d);
                    l.acc(c, i, v);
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
        if !matches!(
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
        ) {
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
        let (am, bm, ym, sm) = (self.vm(a), self.vm(b), self.vm(y), self.vm(seed));
        self.each(n, &mut |l, i| {
            let (ia, ib) = (bix(la, i), bix(lb, i));
            let av = l.ld(am, ia);
            let bv = l.ld(bm, ib);
            let t = l.ld(sm, i);
            // `ra += x` for an inactive side writes a local sink: skip it.
            let add_a = |l: &mut Self, x: Value| {
                if let Some(c) = ca {
                    l.acc(c, ia, x);
                }
            };
            let add_b = |l: &mut Self, x: Value| {
                if let Some(c) = cb {
                    l.acc(c, ib, x);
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
                        l.dec(c, ib, t);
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
                        // div_partials: da = u / b; db = -out * da.
                        let yv = l.ld(ym, i);
                        let ret = l.b.ins().fdiv(t, bv);
                        let ny = l.b.ins().fneg(yv);
                        (ret, l.b.ins().fmul(ny, ret))
                    } else {
                        // div_partials_replay.
                        let da_ = l.b.ins().fdiv(t, bv);
                        let b2 = l.b.ins().fmul(bv, bv);
                        let ab2 = l.b.ins().fabs(b2);
                        let inf = l.fconst(f64::INFINITY);
                        let fin = l.b.ins().fcmp(FloatCC::LessThan, ab2, inf);
                        let z = l.fconst(0.0);
                        let nz = l.b.ins().fcmp(FloatCC::NotEqual, b2, z);
                        let ok = l.b.ins().band(fin, nz);
                        let ua = l.b.ins().fmul(t, av);
                        let nua = l.b.ins().fneg(ua);
                        let p1 = l.b.ins().fdiv(nua, b2);
                        let ub = l.b.ins().fdiv(t, bv);
                        let nub = l.b.ins().fneg(ub);
                        let ab = l.b.ins().fdiv(av, bv);
                        let p2 = l.b.ins().fmul(nub, ab);
                        (da_, l.b.ins().select(ok, p1, p2))
                    };
                    add_a(l, pa);
                    add_b(l, pb);
                }
                bin::POW => l.pow_rule(law, t, av, bv, ym, i, ca, ia, cb, ib),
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
            self.acc(c, ia, p);
        }
        self.b.ins().jump(done, &[]);

        self.b.switch_to_block(nzb);
        let yv = self.ld(ym, i);
        let m = self.b.ins().fmul(t, yv);
        if let Some(c) = ca {
            let mb = self.b.ins().fmul(m, bv);
            let x = self.b.ins().fdiv(mb, av);
            self.acc(c, ia, x);
        }
        if let Some(c) = cb {
            let lg = self.call_un(fns::LOG, av);
            let x = self.b.ins().fmul(m, lg);
            self.acc(c, ib, x);
        }
        self.b.ins().jump(done, &[]);
        self.b.switch_to_block(done);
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
