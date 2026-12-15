//! Block kernels: straight-line 4-lane vector code over a run of lanes,
//! register allocation onto `ymm0..ymm15`, and the machine code of a leaf
//! function that runs it.
//!
//! A [`Kernel`] is a list of [`Inst`] over virtual registers, each 4 lanes
//! of `f64`. The generated function takes one pointer, to an argument
//! block laid out as [`Layout`] says, and runs the list once per 4 lanes,
//! from byte offset 0 to `nbytes` of every pointer argument:
//!
//! ```text
//! for off in (0..nbytes).step_by(32) { insts(lanes at off) }
//! ```
//!
//! Lanes go two groups of 4 per loop trip (8 lanes, 64 bytes). Reduction
//! accumulators (`Inst::AccAdd`) keep one register per group, so lane `k`
//! of the run adds into accumulator lane `k % 8`. That is the lane order of
//! Cranelift's four `F64X2` accumulators in `block_simd.rs`, so the sums
//! have the same bits (up to the payload of a NaN; see `mod.rs`). A kernel
//! with an `AccAdd` needs `nbytes % 64 == 0`; any other kernel takes a
//! multiple of 32.
//!
//! Register allocation is linear scan over each group's straight-line code.
//! Three registers are scratch for operands that are not in a register
//! (spilled values, constants and scalars that are not pinned). Accumulators,
//! the lane index and the most-used loop invariants are pinned for the whole
//! function while enough registers stay free for temporaries; the rest live
//! on the stack.
//!
//! Every lane operation is one IEEE-754 operation with the same rounding as
//! the `F64X2` code it replaces. Only `Inst::Fma` fuses, and the caller
//! emits it only where Cranelift's lowering would.
//!
//! A kernel that does not fit is refused with [`TooBig`], and the caller
//! keeps the `F64X2` code. That happens when an argument or accumulator
//! count passes its cap, when allocation runs out of registers, and when
//! the stack frame would pass [`MAX_FRAME`]. The function has no stack
//! probes, so its frame must stay within one 4 KiB page below the
//! caller's stack pointer (the Windows guard page rule).

use super::enc::{Alu, Asm, CmpPred, Cond, Gpr, Label, Mem, Ymm};
use super::enc::{R10, R11, R12, R13, R14, R15, R8, R9, RAX, RBP, RBX, RCX, RDI, RDX, RSI, RSP};
use std::collections::HashMap;

/// A virtual register: 4 lanes of `f64` (or of a 64-bit lane mask).
pub type VReg = u32;

/// A splatted constant.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum KConst {
    Zero,
    NegZero,
    One,
    Two,
    Inf,
    I32Min,
    I32Max,
    /// Every bit set (a true lane mask).
    AllOnes,
    /// `[0, 1, 2, 3]`: the lane index within a group.
    Lanes,
    Four,
    Eight,
}

impl KConst {
    fn lanes(self) -> [f64; 4] {
        let s = |x: f64| [x; 4];
        match self {
            KConst::Zero => s(0.0),
            KConst::NegZero => s(-0.0),
            KConst::One => s(1.0),
            KConst::Two => s(2.0),
            KConst::Inf => s(f64::INFINITY),
            KConst::I32Min => s(i32::MIN as f64),
            KConst::I32Max => s(i32::MAX as f64),
            KConst::AllOnes => s(f64::from_bits(u64::MAX)),
            KConst::Lanes => [0.0, 1.0, 2.0, 3.0],
            KConst::Four => s(4.0),
            KConst::Eight => s(8.0),
        }
    }
}

/// An operand.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Src {
    V(VReg),
    /// Scalar argument `k`, splatted.
    Scalar(u16),
    Const(KConst),
    /// The lane index: the `f64` iteration value of each lane
    /// (argument `iv_base` plus the lane's position in the run).
    Iv,
}

/// One kernel instruction. Lane `j` of every operand is lane `j` of the run.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Inst {
    /// `dst = ptr[lanes]` (unaligned).
    Load {
        dst: VReg,
        ptr: u16,
    },
    /// `ptr[lanes] = src` (unaligned).
    Store {
        ptr: u16,
        src: Src,
    },
    Alu {
        op: Alu,
        dst: VReg,
        a: Src,
        b: Src,
    },
    Sqrt {
        dst: VReg,
        a: Src,
    },
    /// Round toward zero.
    Trunc {
        dst: VReg,
        a: Src,
    },
    /// `dst = a * b + c`, rounded once.
    Fma {
        dst: VReg,
        a: Src,
        b: Src,
        c: Src,
    },
    /// `dst = a pred b`: all ones where true, else zero.
    Cmp {
        pred: CmpPred,
        dst: VReg,
        a: Src,
        b: Src,
    },
    /// `dst = mask ? t : f` by the sign bit of each mask lane (masks are all
    /// ones or all zeros).
    Blend {
        dst: VReg,
        mask: Src,
        t: Src,
        f: Src,
    },
    /// Reduction accumulator `acc += v` (see the module comment for order).
    AccAdd {
        acc: u16,
        v: Src,
    },
    /// Mask accumulator `acc |= v`.
    AccOr {
        acc: u16,
        v: Src,
    },
}

impl Inst {
    fn dst(&self) -> Option<VReg> {
        match *self {
            Inst::Load { dst, .. }
            | Inst::Alu { dst, .. }
            | Inst::Sqrt { dst, .. }
            | Inst::Trunc { dst, .. }
            | Inst::Fma { dst, .. }
            | Inst::Cmp { dst, .. }
            | Inst::Blend { dst, .. } => Some(dst),
            Inst::Store { .. } | Inst::AccAdd { .. } | Inst::AccOr { .. } => None,
        }
    }

    fn srcs(&self) -> Vec<Src> {
        match *self {
            Inst::Load { .. } => vec![],
            Inst::Store { src, .. } => vec![src],
            Inst::Alu { a, b, .. } | Inst::Cmp { a, b, .. } => vec![a, b],
            Inst::Sqrt { a, .. } | Inst::Trunc { a, .. } => vec![a],
            Inst::Fma { a, b, c, .. } => vec![a, b, c],
            Inst::Blend { mask, t, f, .. } => vec![mask, t, f],
            Inst::AccAdd { v, .. } | Inst::AccOr { v, .. } => vec![v],
        }
    }
}

/// The most pointer arguments, scalar arguments, reduction accumulators or
/// mask accumulators that a kernel may count (each separately; `allocate`
/// also holds pointers to [`MAX_PTRS`]). Far more than any
/// kernel that fits the stack frame needs; it keeps every count and
/// argument offset well inside its integer type.
pub const MAX_COUNT: u16 = 4096;

/// A kernel: its instructions and the counts of its arguments.
#[derive(Clone, Debug, Default)]
pub struct Kernel {
    pub insts: Vec<Inst>,
    pub n_vregs: u32,
    pub n_ptrs: u16,
    pub n_scalars: u16,
    pub n_add: u16,
    pub n_or: u16,
    /// Set when a count would pass its cap. The count then stays at the
    /// cap, the index returned is not valid, and `allocate` refuses the
    /// kernel.
    pub over_capacity: bool,
}

/// The next index of a count capped at `cap`, or `None` at the cap.
fn bump(n: &mut u16, cap: u16) -> Option<u16> {
    if *n >= cap {
        return None;
    }
    *n += 1;
    Some(*n - 1)
}

impl Kernel {
    pub fn vreg(&mut self) -> VReg {
        match self.n_vregs.checked_add(1) {
            Some(n) if n < VReg::MAX => {
                self.n_vregs = n;
                n - 1
            }
            _ => {
                self.over_capacity = true;
                0
            }
        }
    }

    /// Takes the next index of the count that `field` selects. At the cap
    /// it marks the kernel over capacity and returns 0.
    fn next(&mut self, field: fn(&mut Kernel) -> &mut u16, cap: u16) -> u16 {
        match bump(field(self), cap) {
            Some(i) => i,
            None => {
                self.over_capacity = true;
                0
            }
        }
    }

    pub fn ptr(&mut self) -> u16 {
        self.next(|k| &mut k.n_ptrs, MAX_COUNT)
    }

    pub fn scalar(&mut self) -> u16 {
        self.next(|k| &mut k.n_scalars, MAX_COUNT)
    }

    pub fn acc_add(&mut self) -> u16 {
        self.next(|k| &mut k.n_add, MAX_COUNT)
    }

    pub fn acc_or(&mut self) -> u16 {
        self.next(|k| &mut k.n_or, MAX_COUNT)
    }

    /// Appends `inst` and returns its destination (or `VReg::MAX`).
    pub fn push(&mut self, inst: Inst) -> VReg {
        self.insts.push(inst);
        inst.dst().unwrap_or(VReg::MAX)
    }

    pub fn layout(&self) -> Layout {
        Layout {
            n_ptrs: self.n_ptrs,
            n_scalars: self.n_scalars,
            n_add: self.n_add,
            n_or: self.n_or,
        }
    }

    fn uses_iv(&self) -> bool {
        self.insts.iter().any(|i| i.srcs().contains(&Src::Iv))
    }
}

/// The argument block of a kernel function. All offsets are in bytes.
#[derive(Clone, Copy, Debug)]
pub struct Layout {
    n_ptrs: u16,
    n_scalars: u16,
    n_add: u16,
    n_or: u16,
}

impl Layout {
    /// Bytes to run (`u64`, a multiple of 32).
    pub const NBYTES: i32 = 0;
    /// The lane index of byte 0 (`f64`).
    pub const IV_BASE: i32 = 8;
    /// Pointer argument `p`.
    pub fn ptr(&self, p: u16) -> i32 {
        16 + 8 * p as i32
    }
    /// Scalar argument `k` (`f64`).
    pub fn scalar(&self, k: u16) -> i32 {
        self.ptr(self.n_ptrs) + 8 * k as i32
    }
    /// The 8 lanes of reduction accumulator `a` (out): lanes `0..4` from
    /// group 0, lanes `4..8` from group 1.
    pub fn add_out(&self, a: u16) -> i32 {
        self.scalar(self.n_scalars) + 64 * a as i32
    }
    /// Mask accumulator `o` (out): 2 lanes, the OR of its 4 lanes in pairs.
    pub fn or_out(&self, o: u16) -> i32 {
        self.add_out(self.n_add) + 16 * o as i32
    }
    pub fn size(&self) -> i32 {
        self.or_out(self.n_or)
    }
}

/// The calling convention of the generated function.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Abi {
    SysV,
    Win64,
}

impl Abi {
    fn arg0(self) -> Gpr {
        match self {
            Abi::SysV => RDI,
            Abi::Win64 => RCX,
        }
    }

    fn callee_saved_gpr(self, r: Gpr) -> bool {
        matches!(r, RBX | RBP | R12 | R13 | R14 | R15)
            || (self == Abi::Win64 && (r == RSI || r == RDI))
    }

    /// On Win64 the low 128 bits of xmm6..xmm15 are callee-saved.
    fn callee_saved_ymm(self, r: Ymm) -> bool {
        self == Abi::Win64 && r.0 >= 6
    }
}

/// Registers that hold pointer arguments, in the order they are taken.
/// r10 holds the argument block, rax the byte offset and r11 the bytes left.
const PTR_REGS: [Gpr; 12] = [RCX, RDX, R8, R9, RSI, RDI, RBX, R12, R13, R14, R15, RBP];

/// The most pointer arguments a kernel can take.
pub const MAX_PTRS: usize = PTR_REGS.len();

/// Registers that load operands that are not in a register.
const SCRATCH: [Ymm; 3] = [Ymm(0), Ymm(1), Ymm(2)];

/// Registers left for temporaries before pinning stops.
const MIN_TEMPS: usize = 6;

/// A stack location of the generated function.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Slot {
    Spill(u32),
    /// Reduction accumulator `a`, group `h`.
    Add(u16, u8),
    Or(u16),
}

/// Machine instructions over physical registers, before encoding.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MInst {
    Alu {
        op: Alu,
        dst: Ymm,
        a: Ymm,
        b: Ymm,
    },
    Sqrt {
        dst: Ymm,
        a: Ymm,
    },
    Trunc {
        dst: Ymm,
        a: Ymm,
    },
    Cmp {
        pred: CmpPred,
        dst: Ymm,
        a: Ymm,
        b: Ymm,
    },
    Blend {
        dst: Ymm,
        f: Ymm,
        t: Ymm,
        mask: Ymm,
    },
    /// `dst = b * dst + c`.
    Fma213 {
        dst: Ymm,
        b: Ymm,
        c: Ymm,
    },
    Mov {
        dst: Ymm,
        src: Ymm,
    },
    /// `ptr[off + disp]`, where `off` is the running byte offset.
    Load {
        dst: Ymm,
        ptr: u16,
        disp: i32,
    },
    Store {
        ptr: u16,
        disp: i32,
        src: Ymm,
    },
    /// Splat of the `f64` at argument offset `off`.
    Bcast {
        dst: Ymm,
        off: i32,
    },
    Pool {
        dst: Ymm,
        c: KConst,
    },
    StoreSlot {
        slot: Slot,
        src: Ymm,
    },
    LoadSlot {
        dst: Ymm,
        slot: Slot,
    },
    /// 256 bits to argument offset `off`.
    StoreArg {
        off: i32,
        src: Ymm,
    },
    /// `dst.lo = (src.lo | src.hi)` (128 bits), then `dst.lo` to argument
    /// offset `off`. Clobbers `tmp`.
    StoreOrArg {
        off: i32,
        src: Ymm,
        tmp: Ymm,
    },
}

/// Where a pinned value lives.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Home {
    Reg(Ymm),
    Stack(Slot),
}

/// A kernel after register allocation.
#[derive(Clone, Debug)]
pub struct Program {
    pub abi: Abi,
    pub layout: Layout,
    pub n_ptrs: u16,
    pub init: Vec<MInst>,
    /// The loop body for groups 0 and 1.
    pub body: [Vec<MInst>; 2],
    /// After both groups: advance the lane index.
    pub step: Vec<MInst>,
    /// A lone group 0 for a final 4 lanes (kernels without `AccAdd`).
    pub tail: Option<Vec<MInst>>,
    pub fini: Vec<MInst>,
    pub n_spill: u32,
}

/// Register allocation failed: the kernel does not fit.
#[derive(Debug, PartialEq, Eq)]
pub struct TooBig(pub &'static str);

/// Allocates registers for `k`.
pub fn allocate(k: &Kernel, abi: Abi) -> Result<Program, TooBig> {
    if k.over_capacity {
        return Err(TooBig("too many arguments or accumulators"));
    }
    if k.n_ptrs as usize > MAX_PTRS {
        return Err(TooBig("too many pointer arguments"));
    }
    let uses_iv = k.uses_iv();
    let mut pool: Vec<Ymm> = (3..16).map(Ymm).collect();
    let take = |pool: &mut Vec<Ymm>| (pool.len() > MIN_TEMPS).then(|| pool.remove(0));
    let mut init = Vec::new();
    let iv = if uses_iv {
        let r = take(&mut pool).ok_or(TooBig("no register for the lane index"))?;
        init.push(MInst::Bcast {
            dst: r,
            off: Layout::IV_BASE,
        });
        init.push(MInst::Pool {
            dst: SCRATCH[0],
            c: KConst::Lanes,
        });
        init.push(MInst::Alu {
            op: Alu::Add,
            dst: r,
            a: r,
            b: SCRATCH[0],
        });
        Some(r)
    } else {
        None
    };
    // Accumulators: registers while enough stay free, then the stack.
    let mut add_home = Vec::new();
    for a in 0..k.n_add {
        let mut hs = [Home::Stack(Slot::Add(a, 0)), Home::Stack(Slot::Add(a, 1))];
        for home in hs.iter_mut() {
            if let Some(r) = take(&mut pool) {
                *home = Home::Reg(r);
            }
            match *home {
                Home::Reg(r) => init.push(MInst::Pool {
                    dst: r,
                    c: KConst::NegZero,
                }),
                Home::Stack(s) => {
                    init.push(MInst::Pool {
                        dst: SCRATCH[0],
                        c: KConst::NegZero,
                    });
                    init.push(MInst::StoreSlot {
                        slot: s,
                        src: SCRATCH[0],
                    });
                }
            }
        }
        add_home.push(hs);
    }
    let mut or_home = Vec::new();
    for o in 0..k.n_or {
        let home = match take(&mut pool) {
            Some(r) => {
                init.push(MInst::Alu {
                    op: Alu::Xor,
                    dst: r,
                    a: r,
                    b: r,
                });
                Home::Reg(r)
            }
            None => {
                init.push(MInst::Alu {
                    op: Alu::Xor,
                    dst: SCRATCH[0],
                    a: SCRATCH[0],
                    b: SCRATCH[0],
                });
                init.push(MInst::StoreSlot {
                    slot: Slot::Or(o),
                    src: SCRATCH[0],
                });
                Home::Stack(Slot::Or(o))
            }
        };
        or_home.push(home);
    }
    // Pin the most-used invariants.
    let mut counts: HashMap<Src, usize> = HashMap::new();
    for i in &k.insts {
        for s in i.srcs() {
            if matches!(s, Src::Scalar(_) | Src::Const(_)) {
                *counts.entry(s).or_default() += 1;
            }
        }
    }
    let mut inv: Vec<(Src, usize)> = counts.into_iter().collect();
    inv.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| src_key(a.0).cmp(&src_key(b.0))));
    let mut pinned: HashMap<Src, Ymm> = HashMap::new();
    for (s, _) in inv {
        let Some(r) = take(&mut pool) else { break };
        init.push(materialize(&k.layout(), s, r));
        pinned.insert(s, r);
    }
    let ctx = Ctx {
        k,
        pinned: &pinned,
        add_home: &add_home,
        or_home: &or_home,
        iv,
        temps: &pool,
    };
    let mut n_spill = 0;
    let b0 = ctx.group(0, &mut n_spill);
    let b1 = ctx.group(1, &mut n_spill);
    let tail = (k.n_add == 0).then(|| ctx.group(0, &mut n_spill));
    let mut step = Vec::new();
    if let Some(r) = iv {
        step.push(MInst::Pool {
            dst: SCRATCH[0],
            c: KConst::Eight,
        });
        step.push(MInst::Alu {
            op: Alu::Add,
            dst: r,
            a: r,
            b: SCRATCH[0],
        });
    }
    let layout = k.layout();
    let mut fini = Vec::new();
    for (a, hs) in add_home.iter().enumerate() {
        for (h, home) in hs.iter().enumerate() {
            let src = match *home {
                Home::Reg(r) => r,
                Home::Stack(s) => {
                    fini.push(MInst::LoadSlot {
                        dst: SCRATCH[0],
                        slot: s,
                    });
                    SCRATCH[0]
                }
            };
            fini.push(MInst::StoreArg {
                off: layout.add_out(a as u16) + 32 * h as i32,
                src,
            });
        }
    }
    for (o, home) in or_home.iter().enumerate() {
        let src = match *home {
            Home::Reg(r) => r,
            Home::Stack(s) => {
                fini.push(MInst::LoadSlot {
                    dst: SCRATCH[0],
                    slot: s,
                });
                SCRATCH[0]
            }
        };
        fini.push(MInst::StoreOrArg {
            off: layout.or_out(o as u16),
            src,
            tmp: SCRATCH[1],
        });
    }
    Ok(Program {
        abi,
        layout,
        n_ptrs: k.n_ptrs,
        init,
        body: [b0, b1],
        step,
        tail,
        fini,
        n_spill,
    })
}

fn src_key(s: Src) -> (u8, u32) {
    match s {
        Src::V(v) => (0, v),
        Src::Scalar(k) => (1, k as u32),
        Src::Const(c) => (2, c as u32),
        Src::Iv => (3, 0),
    }
}

fn materialize(l: &Layout, s: Src, dst: Ymm) -> MInst {
    match s {
        Src::Scalar(k) => MInst::Bcast {
            dst,
            off: l.scalar(k),
        },
        Src::Const(c) => MInst::Pool { dst, c },
        _ => unreachable!("only invariants are materialized"),
    }
}

struct Ctx<'k> {
    k: &'k Kernel,
    pinned: &'k HashMap<Src, Ymm>,
    add_home: &'k [[Home; 2]],
    or_home: &'k [Home],
    iv: Option<Ymm>,
    temps: &'k [Ymm],
}

impl Ctx<'_> {
    /// Linear scan over one group's copy of the instructions.
    fn group(&self, h: u8, n_spill: &mut u32) -> Vec<MInst> {
        let k = self.k;
        let disp = 32 * h as i32;
        // Use positions of each vreg, in order.
        let mut uses: HashMap<VReg, Vec<usize>> = HashMap::new();
        for (i, inst) in k.insts.iter().enumerate() {
            for s in inst.srcs() {
                if let Src::V(v) = s {
                    uses.entry(v).or_default().push(i);
                }
            }
        }
        let next_use = |v: VReg, after: usize| -> usize {
            uses.get(&v)
                .and_then(|u| u.iter().copied().find(|&p| p > after))
                .unwrap_or(usize::MAX)
        };
        let last_use = |v: VReg| uses.get(&v).and_then(|u| u.last().copied());
        let mut out = Vec::new();
        let mut reg_of: HashMap<VReg, Ymm> = HashMap::new();
        let mut owner: HashMap<Ymm, VReg> = HashMap::new();
        let mut spilled: HashMap<VReg, u32> = HashMap::new();
        let mut free: Vec<Ymm> = self.temps.iter().rev().copied().collect();
        let mut next_slot = 0u32;
        for (i, inst) in k.insts.iter().enumerate() {
            let srcs = inst.srcs();
            // Operands to registers.
            let mut resolved: Vec<(Src, Ymm)> = Vec::new();
            let mut scratch = SCRATCH.iter().copied();
            for &s in &srcs {
                if resolved.iter().any(|&(r, _)| r == s) {
                    continue;
                }
                let r = match s {
                    Src::V(v) => match reg_of.get(&v) {
                        Some(&r) => r,
                        None => {
                            let slot = *spilled.get(&v).expect("use of an undefined vreg");
                            let r = scratch.next().unwrap();
                            out.push(MInst::LoadSlot {
                                dst: r,
                                slot: Slot::Spill(slot),
                            });
                            r
                        }
                    },
                    Src::Iv => {
                        let iv = self.iv.expect("lane index not set up");
                        if h == 0 {
                            iv
                        } else {
                            let r = scratch.next().unwrap();
                            out.push(MInst::Pool {
                                dst: r,
                                c: KConst::Four,
                            });
                            out.push(MInst::Alu {
                                op: Alu::Add,
                                dst: r,
                                a: iv,
                                b: r,
                            });
                            r
                        }
                    }
                    _ => match self.pinned.get(&s) {
                        Some(&r) => r,
                        None => {
                            let r = scratch.next().unwrap();
                            out.push(materialize(&k.layout(), s, r));
                            r
                        }
                    },
                };
                resolved.push((s, r));
            }
            let reg = |s: Src| resolved.iter().find(|&&(x, _)| x == s).unwrap().1;
            // Values whose last use is here, other than the Fma addends
            // that must outlive the copy of `a` into `dst`.
            let mut dying: Vec<VReg> = Vec::new();
            let mut late: Vec<VReg> = Vec::new();
            for &s in &srcs {
                if let Src::V(v) = s {
                    if last_use(v) == Some(i) && !dying.contains(&v) && !late.contains(&v) {
                        let fma_late = matches!(inst, Inst::Fma { b, c, a, .. }
                            if (*b == s || *c == s) && *a != s);
                        if fma_late {
                            late.push(v);
                        } else {
                            dying.push(v);
                        }
                    }
                }
            }
            let release = |v: VReg,
                           reg_of: &mut HashMap<VReg, Ymm>,
                           owner: &mut HashMap<Ymm, VReg>,
                           free: &mut Vec<Ymm>| {
                if let Some(r) = reg_of.remove(&v) {
                    owner.remove(&r);
                    free.push(r);
                }
            };
            for &v in &dying {
                release(v, &mut reg_of, &mut owner, &mut free);
            }
            let dst = inst.dst().map(|d| {
                let r = match free.pop() {
                    Some(r) => r,
                    None => {
                        // Spill the live value used furthest ahead.
                        let in_use: Vec<VReg> = srcs
                            .iter()
                            .filter_map(|s| if let Src::V(v) = s { Some(*v) } else { None })
                            .collect();
                        let victim = owner
                            .iter()
                            .filter(|(_, v)| !in_use.contains(v))
                            .max_by_key(|&(r, v)| (next_use(*v, i), r.0))
                            .map(|(_, &v)| v)
                            .expect("a value to spill");
                        let r = reg_of[&victim];
                        if let std::collections::hash_map::Entry::Vacant(e) = spilled.entry(victim)
                        {
                            e.insert(next_slot);
                            out.push(MInst::StoreSlot {
                                slot: Slot::Spill(next_slot),
                                src: r,
                            });
                            next_slot += 1;
                        }
                        reg_of.remove(&victim);
                        owner.remove(&r);
                        r
                    }
                };
                reg_of.insert(d, r);
                owner.insert(r, d);
                r
            });
            match *inst {
                Inst::Load { ptr, .. } => out.push(MInst::Load {
                    dst: dst.unwrap(),
                    ptr,
                    disp,
                }),
                Inst::Store { ptr, src } => out.push(MInst::Store {
                    ptr,
                    disp,
                    src: reg(src),
                }),
                Inst::Alu { op, a, b, .. } => out.push(MInst::Alu {
                    op,
                    dst: dst.unwrap(),
                    a: reg(a),
                    b: reg(b),
                }),
                Inst::Sqrt { a, .. } => out.push(MInst::Sqrt {
                    dst: dst.unwrap(),
                    a: reg(a),
                }),
                Inst::Trunc { a, .. } => out.push(MInst::Trunc {
                    dst: dst.unwrap(),
                    a: reg(a),
                }),
                Inst::Cmp { pred, a, b, .. } => out.push(MInst::Cmp {
                    pred,
                    dst: dst.unwrap(),
                    a: reg(a),
                    b: reg(b),
                }),
                Inst::Blend { mask, t, f, .. } => out.push(MInst::Blend {
                    dst: dst.unwrap(),
                    f: reg(f),
                    t: reg(t),
                    mask: reg(mask),
                }),
                Inst::Fma { a, b, c, .. } => {
                    let d = dst.unwrap();
                    let (ra, rb, rc) = (reg(a), reg(b), reg(c));
                    debug_assert!(d != rb && d != rc || (d == ra));
                    if d != ra {
                        out.push(MInst::Mov { dst: d, src: ra });
                    }
                    // dst = b * a + c. Swapping the factors gives the same
                    // bits, except that a NaN payload can differ when both
                    // factors are NaNs (see `mod.rs`).
                    out.push(MInst::Fma213 {
                        dst: d,
                        b: rb,
                        c: rc,
                    });
                }
                Inst::AccAdd { acc, v } => match self.add_home[acc as usize][h as usize] {
                    Home::Reg(r) => out.push(MInst::Alu {
                        op: Alu::Add,
                        dst: r,
                        a: r,
                        b: reg(v),
                    }),
                    Home::Stack(s) => {
                        let t = scratch.next().unwrap();
                        out.push(MInst::LoadSlot { dst: t, slot: s });
                        out.push(MInst::Alu {
                            op: Alu::Add,
                            dst: t,
                            a: t,
                            b: reg(v),
                        });
                        out.push(MInst::StoreSlot { slot: s, src: t });
                    }
                },
                Inst::AccOr { acc, v } => match self.or_home[acc as usize] {
                    Home::Reg(r) => out.push(MInst::Alu {
                        op: Alu::Or,
                        dst: r,
                        a: r,
                        b: reg(v),
                    }),
                    Home::Stack(s) => {
                        let t = scratch.next().unwrap();
                        out.push(MInst::LoadSlot { dst: t, slot: s });
                        out.push(MInst::Alu {
                            op: Alu::Or,
                            dst: t,
                            a: t,
                            b: reg(v),
                        });
                        out.push(MInst::StoreSlot { slot: s, src: t });
                    }
                },
            }
            for &v in &late {
                release(v, &mut reg_of, &mut owner, &mut free);
            }
            // A value that nothing reads frees its register at once.
            if let Some(d) = inst.dst() {
                if last_use(d).is_none() {
                    release(d, &mut reg_of, &mut owner, &mut free);
                }
            }
        }
        *n_spill = (*n_spill).max(next_slot);
        out
    }
}

// ---- encoding --------------------------------------------------------------

/// The most bytes that the function may move `rsp` below its entry value
/// (pushes plus the frame). The code has no stack probes, so the lowest
/// byte it touches must lie within one 4 KiB page of the caller's stack
/// pointer: a Windows stack grows only through its single guard page. This
/// leaves 512 bytes of margin below 4096.
pub const MAX_FRAME: i32 = 3584;

/// The stack frame of a program: offsets from rsp after the prologue.
struct Frame {
    size: i32,
    spill: i32,
    add: i32,
    or: i32,
    xmm_save: i32,
    saved_xmm: Vec<Ymm>,
    saved_gpr: Vec<Gpr>,
}

impl Frame {
    fn new(p: &Program, used: &[bool; 16]) -> Frame {
        let l = &p.layout;
        let spill = 0;
        let add = spill + 32 * p.n_spill as i32;
        let or = add + 64 * l.n_add as i32;
        let xmm_save = or + 32 * l.n_or as i32;
        let saved_xmm: Vec<Ymm> = (0..16)
            .map(Ymm)
            .filter(|&r| used[r.0 as usize] && p.abi.callee_saved_ymm(r))
            .collect();
        let mut size = xmm_save + 16 * saved_xmm.len() as i32;
        let saved_gpr: Vec<Gpr> = PTR_REGS[..p.n_ptrs as usize]
            .iter()
            .copied()
            .filter(|&r| p.abi.callee_saved_gpr(r))
            .collect();
        // Keep rsp 16-byte aligned for tidiness (nothing here needs it).
        let entry_mis = (8 + 8 * saved_gpr.len() as i32) % 16;
        size += (16 - (entry_mis + size) % 16) % 16;
        Frame {
            size,
            spill,
            add,
            or,
            xmm_save,
            saved_xmm,
            saved_gpr,
        }
    }

    /// Bytes below the entry `rsp` (which points at the return address)
    /// that the function moves the stack: the pushes and the frame.
    fn depth(&self) -> i32 {
        8 * self.saved_gpr.len() as i32 + self.size
    }

    fn slot(&self, s: Slot) -> Mem {
        let off = match s {
            Slot::Spill(k) => self.spill + 32 * k as i32,
            Slot::Add(a, h) => self.add + 64 * a as i32 + 32 * h as i32,
            Slot::Or(o) => self.or + 32 * o as i32,
        };
        Mem::base(RSP, off)
    }
}

fn mi_regs(m: &MInst) -> Vec<Ymm> {
    match *m {
        MInst::Alu { dst, a, b, .. } | MInst::Cmp { dst, a, b, .. } => vec![dst, a, b],
        MInst::Sqrt { dst, a } | MInst::Trunc { dst, a } => vec![dst, a],
        MInst::Blend { dst, f, t, mask } => vec![dst, f, t, mask],
        MInst::Fma213 { dst, b, c } => vec![dst, b, c],
        MInst::Mov { dst, src } => vec![dst, src],
        MInst::Load { dst, .. }
        | MInst::Bcast { dst, .. }
        | MInst::Pool { dst, .. }
        | MInst::LoadSlot { dst, .. } => vec![dst],
        MInst::Store { src, .. } | MInst::StoreSlot { src, .. } | MInst::StoreArg { src, .. } => {
            vec![src]
        }
        MInst::StoreOrArg { src, tmp, .. } => vec![src, tmp],
    }
}

impl Program {
    fn all(&self) -> impl Iterator<Item = &MInst> {
        self.init
            .iter()
            .chain(self.body[0].iter())
            .chain(self.body[1].iter())
            .chain(self.step.iter())
            .chain(self.tail.iter().flatten())
            .chain(self.fini.iter())
    }

    /// The constants the program loads, each at its offset in the pool.
    fn pool(&self) -> (Vec<u8>, HashMap<KConst, usize>) {
        let mut cs: Vec<KConst> = self
            .all()
            .filter_map(|m| {
                if let MInst::Pool { c, .. } = m {
                    Some(*c)
                } else {
                    None
                }
            })
            .collect();
        cs.sort();
        cs.dedup();
        let mut bytes = Vec::new();
        let mut at = HashMap::new();
        for c in cs {
            at.insert(c, bytes.len());
            for x in c.lanes() {
                bytes.extend_from_slice(&x.to_le_bytes());
            }
        }
        (bytes, at)
    }

    fn frame(&self) -> Frame {
        let mut used = [false; 16];
        for m in self.all() {
            for r in mi_regs(m) {
                used[r.0 as usize] = true;
            }
        }
        Frame::new(self, &used)
    }

    /// The machine code of the function: `extern fn(args: *mut u8)` in this
    /// program's ABI. `Err` when its frame passes [`MAX_FRAME`].
    pub fn encode(&self) -> Result<Vec<u8>, TooBig> {
        // The other counts are capped at MAX_COUNT; this keeps the frame
        // sums in `Frame::new` from overflowing `i32`.
        if 32 * i64::from(self.n_spill) > i64::from(MAX_FRAME) {
            return Err(TooBig("stack frame larger than MAX_FRAME"));
        }
        let f = self.frame();
        if f.depth() > MAX_FRAME {
            return Err(TooBig("stack frame larger than MAX_FRAME"));
        }
        let (pool, pool_at) = self.pool();
        let mut a = Asm::new();
        for &r in &f.saved_gpr {
            a.push(r);
        }
        if f.size > 0 {
            a.sub_imm(RSP, f.size);
        }
        for (k, &r) in f.saved_xmm.iter().enumerate() {
            a.store_x(Mem::base(RSP, f.xmm_save + 16 * k as i32), r);
        }
        a.mov64(R10, self.abi.arg0());
        for p in 0..self.n_ptrs {
            a.mov_load64(PTR_REGS[p as usize], Mem::base(R10, self.layout.ptr(p)));
        }
        a.mov_load64(R11, Mem::base(R10, Layout::NBYTES));
        a.zero32(RAX);
        let emit = |a: &mut Asm, ms: &[MInst]| {
            for m in ms {
                emit_one(a, &f, &pool_at, m);
            }
        };
        emit(&mut a, &self.init);
        let top: Label = a.label();
        let after: Label = a.label();
        let done: Label = a.label();
        a.bind(top);
        a.cmp_imm(R11, 64);
        a.jcc(Cond::B, after);
        emit(&mut a, &self.body[0]);
        emit(&mut a, &self.body[1]);
        emit(&mut a, &self.step);
        a.add_imm(RAX, 64);
        a.sub_imm(R11, 64);
        a.jmp(top);
        a.bind(after);
        if let Some(t) = &self.tail {
            a.test64(R11);
            a.jcc(Cond::E, done);
            emit(&mut a, t);
        }
        a.bind(done);
        emit(&mut a, &self.fini);
        for (k, &r) in f.saved_xmm.iter().enumerate() {
            a.load_x(r, Mem::base(RSP, f.xmm_save + 16 * k as i32));
        }
        if f.size > 0 {
            a.add_imm(RSP, f.size);
        }
        for &r in f.saved_gpr.iter().rev() {
            a.pop(r);
        }
        a.vzeroupper();
        a.ret();
        Ok(a.finish(&pool))
    }
}

fn emit_one(a: &mut Asm, f: &Frame, pool_at: &HashMap<KConst, usize>, m: &MInst) {
    match *m {
        MInst::Alu { op, dst, a: x, b } => a.alu(op, dst, x, b),
        MInst::Sqrt { dst, a: x } => a.sqrt(dst, x),
        MInst::Trunc { dst, a: x } => a.trunc(dst, x),
        MInst::Cmp { pred, dst, a: x, b } => a.cmp(pred, dst, x, b),
        MInst::Blend {
            dst,
            f: fv,
            t,
            mask,
        } => a.blendv(dst, fv, t, mask),
        MInst::Fma213 { dst, b, c } => a.fmadd213(dst, b, c),
        MInst::Mov { dst, src } => a.mov(dst, src),
        MInst::Load { dst, ptr, disp } => {
            a.load(dst, Mem::indexed(PTR_REGS[ptr as usize], RAX, disp))
        }
        MInst::Store { ptr, disp, src } => {
            a.store(Mem::indexed(PTR_REGS[ptr as usize], RAX, disp), src)
        }
        MInst::Bcast { dst, off } => a.broadcast(dst, Mem::base(R10, off)),
        MInst::Pool { dst, c } => a.load_pool(dst, pool_at[&c]),
        MInst::StoreSlot { slot, src } => a.store(f.slot(slot), src),
        MInst::LoadSlot { dst, slot } => a.load(dst, f.slot(slot)),
        MInst::StoreArg { off, src } => a.store(Mem::base(R10, off), src),
        MInst::StoreOrArg { off, src, tmp } => {
            a.extract_hi(tmp, src);
            a.or_x(tmp, tmp, src);
            a.store_x(Mem::base(R10, off), tmp);
        }
    }
}
