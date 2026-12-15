//! `FOR_BLOCK` lane code as 256-bit AVX kernels (see `crate::x86_simd`).
//!
//! `block_simd.rs` lowers block bodies with `F64X2` vectors, two lanes at a
//! time. On a CPU with AVX2 and FMA two of its loops instead call a kernel:
//!
//! - the 64-lane inner loop of `lower_for_block_reg_fused`, whose values
//!   stay in registers and whose `TargetAdd`s and shadow writes go into
//!   reduction accumulators (`Mode::Reg`);
//! - the loop over a fused run of `emit_block_simd_fused_run`, whose values
//!   live in 64-lane stack tiles (`Mode::Tile`).
//!
//! `KernelBuilder` follows `emit_simd_lane_ops` op for op, with the same
//! storage rules as `RegFusedStorage` and `TileStageStorage`, and emits each
//! `F64X2` instruction as the same lane operation on 4 lanes, so finite,
//! `±0.0` and `±Inf` results have the same bits. A NaN can carry a
//! different payload when two NaNs meet, because Cranelift may swap the
//! operands of an add or multiply to fold a memory load; see
//! `crate::x86_simd`. Ops that it
//! does not cover (the 32-bit integer ones) make it decline, and the caller
//! keeps the `F64X2` loop. Checks that the `F64X2` loop makes as it goes
//! (`CAST_TO_I32` ranges, reject-ifs) go into one mask that the caller
//! tests after the kernel returns; the register path has no memory effect
//! that such a replay would repeat, and kernels with `ADJ_ACCUM::INDEX`
//! stores refuse those checks.

use super::*;
use crate::slr1::BlockSimdPlan;
use crate::x86_simd::enc::{Alu, CmpPred};
use crate::x86_simd::kernel::{Inst, KConst, Kernel, Layout, Src, MAX_PTRS};

/// What a kernel's pointer argument points at, at the first lane of the run.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum PtrArg {
    /// The array element that a contiguous `EXTRACT` reads.
    Extract(u32),
    /// The adjoint element that an `ADJ_ACCUM::INDEX` adds into.
    Index(u32),
    /// The tile of a body value.
    Val(u32),
    /// The tile of a body-local adjoint cell, by offset.
    Cell(i64),
    /// The destination tile of an `ADJ_ACCUM` (op, occurrence).
    Dst(u32, u8),
    /// The mask tile of a `SELECT_ROUTE` shadow write.
    Mask(u32, u8),
}

/// What a kernel's scalar argument holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum ScalarArg {
    /// A value defined outside the body (or a constant), splatted.
    Val(u32),
    /// The adjoint seed of the target (`lp_adj`).
    LpSeed,
}

/// The tiles that a fused run reads and writes (the keys of the pointer
/// maps of `emit_block_simd_fused_run`).
pub(super) struct Tiles<'s> {
    pub outer: &'s HashMap<u32, Value>,
    pub vals: &'s HashMap<u32, Value>,
    pub cells: &'s HashMap<i64, Value>,
    pub dsts: &'s HashMap<(u32, u8), Value>,
    pub masks: &'s HashMap<(u32, u8), Value>,
    pub shadow_any: &'s [Option<Variable>],
    pub shadow_idx: &'s HashMap<(u32, u8), usize>,
}

pub(super) enum Mode<'s> {
    Reg {
        iv_val: u32,
        op_to_sh: &'s HashMap<(u32, u8), (usize, bool)>,
    },
    Tile(Tiles<'s>),
}

/// A kernel and what its arguments and accumulators stand for.
pub(super) struct KernelPlan {
    pub k: Kernel,
    pub ptrs: Vec<PtrArg>,
    pub scalars: Vec<ScalarArg>,
    /// Reduction accumulator of each `TargetAdd`, in the order of
    /// `plan.target_adds` (`Mode::Reg`).
    pub targets: Vec<u16>,
    /// Reduction accumulator of each shadow write index `k` that the body
    /// writes (`Mode::Reg`).
    pub shadows: Vec<(usize, u16)>,
    /// Mask accumulator of each shadow index `k` whose any-taken mask the
    /// body updates.
    pub shadow_any: Vec<(usize, u16)>,
    /// The mask accumulator of failed checks, if any.
    pub fail: Option<u16>,
    /// The kernel's machine code (filled in once it is known to fit).
    pub code: Vec<u8>,
}

/// The rejection: the op that the kernel cannot run.
struct No;

struct KernelBuilder<'l, 's> {
    m: &'l Module,
    plan: &'l BlockSimdPlan,
    native_fma: bool,
    adj_off: &'l dyn Fn(u32) -> Option<i64>,
    mode: Mode<'s>,
    out: KernelPlan,
    vals: HashMap<u32, Src>,
    masks: HashMap<u32, Src>,
    ptr_of: HashMap<PtrArg, u16>,
    scalar_of: HashMap<ScalarArg, u16>,
    shadow_acc: HashMap<usize, u16>,
    any_acc: HashMap<usize, u16>,
    rcells: HashMap<i64, Src>,
    zero_cells: HashSet<i64>,
    has_check: bool,
    index_dsts: Vec<u32>,
}

/// A destination of an `ADJ_ACCUM`: op, occurrence and cell offset.
#[derive(Clone, Copy)]
struct Dst {
    oi: u32,
    occ: u8,
    off: i64,
}

type R<T> = Result<T, No>;

impl KernelBuilder<'_, '_> {
    fn ptr(&mut self, p: PtrArg) -> u16 {
        if let Some(&i) = self.ptr_of.get(&p) {
            return i;
        }
        let i = self.out.k.ptr();
        self.out.ptrs.push(p);
        self.ptr_of.insert(p, i);
        i
    }

    fn scalar(&mut self, s: ScalarArg) -> Src {
        if let Some(&i) = self.scalar_of.get(&s) {
            return Src::Scalar(i);
        }
        let i = self.out.k.scalar();
        self.out.scalars.push(s);
        self.scalar_of.insert(s, i);
        Src::Scalar(i)
    }

    fn emit(&mut self, i: Inst) -> Src {
        Src::V(self.out.k.push(i))
    }

    fn alu(&mut self, op: Alu, a: Src, b: Src) -> Src {
        let dst = self.out.k.vreg();
        self.emit(Inst::Alu { op, dst, a, b })
    }

    fn cmp(&mut self, pred: CmpPred, a: Src, b: Src) -> Src {
        let dst = self.out.k.vreg();
        self.emit(Inst::Cmp { pred, dst, a, b })
    }

    /// `simd_bitselect(mask, t, f)`.
    fn select(&mut self, mask: Src, t: Src, f: Src) -> Src {
        let dst = self.out.k.vreg();
        self.emit(Inst::Blend { dst, mask, t, f })
    }

    fn fneg(&mut self, x: Src) -> Src {
        self.alu(Alu::Xor, x, Src::Const(KConst::NegZero))
    }

    fn fabs(&mut self, x: Src) -> Src {
        self.alu(Alu::AndN, Src::Const(KConst::NegZero), x)
    }

    fn bnot(&mut self, m: Src) -> Src {
        self.alu(Alu::Xor, m, Src::Const(KConst::AllOnes))
    }

    fn load(&mut self, p: PtrArg) -> Src {
        let ptr = self.ptr(p);
        let dst = self.out.k.vreg();
        self.emit(Inst::Load { dst, ptr })
    }

    fn store(&mut self, p: PtrArg, src: Src) {
        let ptr = self.ptr(p);
        self.out.k.push(Inst::Store { ptr, src });
    }

    fn fail(&mut self, bad: Src) {
        let acc = match self.out.fail {
            Some(a) => a,
            None => {
                let a = self.out.k.acc_or();
                self.out.fail = Some(a);
                a
            }
        };
        self.has_check = true;
        self.out.k.push(Inst::AccOr { acc, v: bad });
    }

    // ---- storage (RegFusedStorage / TileStageStorage) --------------------

    fn get_val(&mut self, v: u32) -> R<Src> {
        if let Some(&s) = self.vals.get(&v) {
            return Ok(s);
        }
        match &self.mode {
            Mode::Reg { .. } => Ok(self.scalar(ScalarArg::Val(v))),
            Mode::Tile(t) => {
                if t.outer.contains_key(&v) {
                    Ok(self.scalar(ScalarArg::Val(v)))
                } else if t.vals.contains_key(&v) {
                    Ok(self.load(PtrArg::Val(v)))
                } else {
                    Err(No)
                }
            }
        }
    }

    fn put_val(&mut self, y: u32, s: Src) {
        self.vals.insert(y, s);
        if let Mode::Tile(t) = &self.mode {
            if t.vals.contains_key(&y) {
                self.store(PtrArg::Val(y), s);
            }
        }
    }

    fn tile(&self) -> Option<&Tiles<'_>> {
        match &self.mode {
            Mode::Tile(t) => Some(t),
            Mode::Reg { .. } => None,
        }
    }

    fn is_shadow(&self, d: Dst) -> bool {
        match &self.mode {
            Mode::Reg { op_to_sh, .. } => op_to_sh.contains_key(&(d.oi, d.occ)),
            Mode::Tile(t) => t.shadow_idx.contains_key(&(d.oi, d.occ)),
        }
    }

    fn zero_cell(&mut self, off: i64) -> R<()> {
        self.zero_cells.insert(off);
        if self.tile().is_some() {
            if !self.tile().unwrap().cells.contains_key(&off) {
                return Err(No);
            }
            self.store(PtrArg::Cell(off), Src::Const(KConst::Zero));
        } else {
            self.rcells.insert(off, Src::Const(KConst::Zero));
        }
        Ok(())
    }

    fn load_cell(&mut self, off: i64) -> R<Src> {
        if self.tile().is_some() {
            if !self.tile().unwrap().cells.contains_key(&off) {
                return Err(No);
            }
            Ok(self.load(PtrArg::Cell(off)))
        } else {
            Ok(*self.rcells.get(&off).unwrap_or(&Src::Const(KConst::Zero)))
        }
    }

    fn dst_tile(&self, d: Dst) -> R<PtrArg> {
        let t = self.tile().unwrap();
        if t.dsts.contains_key(&(d.oi, d.occ)) {
            Ok(PtrArg::Dst(d.oi, d.occ))
        } else {
            Err(No)
        }
    }

    fn write_cell(&mut self, d: Dst, val: Src) -> R<()> {
        self.zero_cells.remove(&d.off);
        if self.tile().is_some() {
            let p = self.dst_tile(d)?;
            self.store(p, val);
        } else {
            self.rcells.insert(d.off, val);
        }
        Ok(())
    }

    /// The reduction accumulator of shadow write index `k`.
    fn shadow_acc(&mut self, k: usize) -> u16 {
        if let Some(&a) = self.shadow_acc.get(&k) {
            return a;
        }
        let a = self.out.k.acc_add();
        self.out.shadows.push((k, a));
        self.shadow_acc.insert(k, a);
        a
    }

    fn any_acc(&mut self, k: usize) -> u16 {
        if let Some(&a) = self.any_acc.get(&k) {
            return a;
        }
        let a = self.out.k.acc_or();
        self.out.shadow_any.push((k, a));
        self.any_acc.insert(k, a);
        a
    }

    fn accum_cell(&mut self, d: Dst, delta: Src, is_sub: bool) -> R<()> {
        let op = if is_sub { Alu::Sub } else { Alu::Add };
        match &self.mode {
            Mode::Reg { op_to_sh, .. } => {
                if let Some(&(k, _)) = op_to_sh.get(&(d.oi, d.occ)) {
                    let v = if is_sub { self.fneg(delta) } else { delta };
                    let acc = self.shadow_acc(k);
                    self.out.k.push(Inst::AccAdd { acc, v });
                } else {
                    self.zero_cells.remove(&d.off);
                    let cur = *self.rcells.get(&d.off).unwrap_or(&Src::Const(KConst::Zero));
                    let next = self.alu(op, cur, delta);
                    self.rcells.insert(d.off, next);
                }
            }
            Mode::Tile(_) => {
                if !self.is_shadow(d) {
                    self.zero_cells.remove(&d.off);
                }
                let p = self.dst_tile(d)?;
                let cur = self.load(p);
                let next = self.alu(op, cur, delta);
                self.store(p, next);
            }
        }
        Ok(())
    }

    fn accum_lp(&mut self, d: Dst) -> R<()> {
        let seed = self.scalar(ScalarArg::LpSeed);
        if !self.is_shadow(d) && self.zero_cells.remove(&d.off) {
            if self.tile().is_some() {
                let p = self.dst_tile(d)?;
                self.store(p, seed);
            } else {
                self.rcells.insert(d.off, seed);
            }
            Ok(())
        } else {
            self.accum_cell(d, seed, false)
        }
    }

    fn accum_select_route(&mut self, d: Dst, delta: Src, mask: Src) -> R<()> {
        match &self.mode {
            Mode::Reg { op_to_sh, .. } => {
                if let Some(&(k, _)) = op_to_sh.get(&(d.oi, d.occ)) {
                    let acc = self.shadow_acc(k);
                    self.out.k.push(Inst::AccAdd { acc, v: delta });
                    if self.m.ops[self.plan.shadow_writes[k].op_idx as usize].sub
                        == adj::SELECT_ROUTE
                    {
                        let o = self.any_acc(k);
                        self.out.k.push(Inst::AccOr { acc: o, v: mask });
                    }
                } else {
                    self.zero_cells.remove(&d.off);
                    let cur = *self.rcells.get(&d.off).unwrap_or(&Src::Const(KConst::Zero));
                    let next = self.alu(Alu::Add, cur, delta);
                    self.rcells.insert(d.off, next);
                }
            }
            Mode::Tile(t) => {
                let any = t
                    .shadow_idx
                    .get(&(d.oi, d.occ))
                    .copied()
                    .filter(|&k| t.shadow_any[k].is_some());
                let has_mask = t.masks.contains_key(&(d.oi, d.occ));
                self.accum_cell(d, delta, false)?;
                if let Some(k) = any {
                    let o = self.any_acc(k);
                    self.out.k.push(Inst::AccOr { acc: o, v: mask });
                }
                if has_mask {
                    self.store(PtrArg::Mask(d.oi, d.occ), mask);
                }
            }
        }
        Ok(())
    }

    fn accum_fabs(&mut self, d: Dst, delta: Src, nan: Src, xv: Src) -> R<()> {
        match &self.mode {
            Mode::Reg { op_to_sh, .. } => {
                if let Some(&(k, _)) = op_to_sh.get(&(d.oi, d.occ)) {
                    let v = self.select(nan, xv, delta);
                    let acc = self.shadow_acc(k);
                    self.out.k.push(Inst::AccAdd { acc, v });
                } else {
                    self.zero_cells.remove(&d.off);
                    let cur = *self.rcells.get(&d.off).unwrap_or(&Src::Const(KConst::Zero));
                    let sum = self.alu(Alu::Add, cur, delta);
                    let next = self.select(nan, xv, sum);
                    self.rcells.insert(d.off, next);
                }
            }
            Mode::Tile(_) => {
                if !self.is_shadow(d) {
                    self.zero_cells.remove(&d.off);
                }
                let p = self.dst_tile(d)?;
                let cur = self.load(p);
                let sum = self.alu(Alu::Add, cur, delta);
                let next = self.select(nan, xv, sum);
                self.store(p, next);
            }
        }
        Ok(())
    }

    fn accum_index(&mut self, oi: u32, val: Src) {
        self.index_dsts
            .push(self.m.input(&self.m.ops[oi as usize], 0));
        let cur = self.load(PtrArg::Index(oi));
        let out = self.alu(Alu::Add, cur, val);
        self.store(PtrArg::Index(oi), out);
    }

    fn mask_of(&mut self, v: u32) -> R<Src> {
        if let Some(&m) = self.masks.get(&v) {
            return Ok(m);
        }
        let fv = self.get_val(v)?;
        Ok(self.cmp(CmpPred::NeqUq, fv, Src::Const(KConst::Zero)))
    }

    /// The lane ops of `ops` (`emit_simd_lane_ops`).
    fn ops(&mut self, ops: &[u32]) -> R<()> {
        let one = Src::Const(KConst::One);
        let zero = Src::Const(KConst::Zero);
        for &oi in ops {
            let o = self.m.ops[oi as usize];
            let input = |k: usize| self.m.input(&o, k);
            match o.kind {
                op::CONST | op::YIELD => {}
                op::TARGET_ADD => {
                    if self.tile().is_some() {
                        continue;
                    }
                    let v = self.get_val(input(0))?;
                    let acc = self.out.k.acc_add();
                    self.out.targets.push(acc);
                    self.out.k.push(Inst::AccAdd { acc, v });
                }
                op::EXTRACT => {
                    let v = self.load(PtrArg::Extract(oi));
                    self.put_val(self.m.output(&o, 0), v);
                }
                op::UNARY => {
                    let x = input(0);
                    let y = self.m.output(&o, 0);
                    if o.sub == un::NOT {
                        let m = self.mask_of(x)?;
                        let nm = self.bnot(m);
                        self.masks.insert(y, nm);
                        let yv = self.select(nm, one, zero);
                        self.put_val(y, yv);
                    } else {
                        let xv = self.get_val(x)?;
                        let yv = match o.sub {
                            un::NEG => self.fneg(xv),
                            un::FABS => self.fabs(xv),
                            un::SQRT => {
                                let dst = self.out.k.vreg();
                                self.emit(Inst::Sqrt { dst, a: xv })
                            }
                            un::SQUARE => self.alu(Alu::Mul, xv, xv),
                            un::INV => self.alu(Alu::Div, one, xv),
                            _ => return Err(No),
                        };
                        self.put_val(y, yv);
                    }
                }
                op::BINARY => {
                    let y = self.m.output(&o, 0);
                    if o.sub == bin::AND || o.sub == bin::OR {
                        let ma = self.mask_of(input(0))?;
                        let mb = self.mask_of(input(1))?;
                        let op = if o.sub == bin::AND { Alu::And } else { Alu::Or };
                        let m = self.alu(op, ma, mb);
                        self.masks.insert(y, m);
                        let yv = self.select(m, one, zero);
                        self.put_val(y, yv);
                    } else {
                        let op = match o.sub {
                            bin::ADD => Alu::Add,
                            bin::SUB => Alu::Sub,
                            bin::MUL => Alu::Mul,
                            bin::DIV => Alu::Div,
                            _ => return Err(No),
                        };
                        let av = self.get_val(input(0))?;
                        let bv = self.get_val(input(1))?;
                        // IR operand order. Cranelift may commute an add or
                        // multiply to fold a load, so when both operands
                        // are NaNs with different payloads the two paths
                        // can return different NaNs (x86 returns the first
                        // operand's). Every other result has the same bits.
                        let yv = self.alu(op, av, bv);
                        self.put_val(y, yv);
                    }
                }
                op::TERNARY => {
                    let mut av = self.get_val(input(0))?;
                    let bv = self.get_val(input(1))?;
                    let mut cv = self.get_val(input(2))?;
                    let contracted = o.aux & FMA_CONTRACTED != 0;
                    if contracted && (o.aux & FMA_NEG_PRODUCT != 0) {
                        av = self.fneg(av);
                    }
                    if contracted && (o.aux & FMA_NEG_ADDEND != 0) {
                        cv = self.fneg(cv);
                    }
                    let yv = if self.native_fma {
                        let dst = self.out.k.vreg();
                        self.emit(Inst::Fma {
                            dst,
                            a: av,
                            b: bv,
                            c: cv,
                        })
                    } else {
                        let p = self.alu(Alu::Mul, av, bv);
                        self.alu(Alu::Add, p, cv)
                    };
                    self.put_val(self.m.output(&o, 0), yv);
                }
                op::CMP => {
                    let av = self.get_val(input(0))?;
                    let bv = self.get_val(input(1))?;
                    let pred = match o.sub {
                        cmp::LT => CmpPred::LtOs,
                        cmp::LE => CmpPred::LeOs,
                        cmp::GT => CmpPred::GtOs,
                        cmp::GE => CmpPred::GeOs,
                        cmp::EQ => CmpPred::EqOq,
                        _ => CmpPred::NeqUq,
                    };
                    let m = self.cmp(pred, av, bv);
                    let y = self.m.output(&o, 0);
                    self.masks.insert(y, m);
                    let yv = self.select(m, one, zero);
                    self.put_val(y, yv);
                }
                op::SELECT => {
                    let m = self.mask_of(input(0))?;
                    let tv = self.get_val(input(1))?;
                    let fv = self.get_val(input(2))?;
                    let yv = self.select(m, tv, fv);
                    self.put_val(self.m.output(&o, 0), yv);
                }
                op::CAST => {
                    let xv = self.get_val(input(0))?;
                    let y = self.m.output(&o, 0);
                    let yv = match o.sub {
                        CAST_TO_F64 => xv,
                        CAST_TO_I32 => {
                            if self.tile().is_some() {
                                return Err(No);
                            }
                            let ge = self.cmp(CmpPred::GeOs, xv, Src::Const(KConst::I32Min));
                            let le = self.cmp(CmpPred::LeOs, xv, Src::Const(KConst::I32Max));
                            let ok = self.alu(Alu::And, ge, le);
                            let bad = self.bnot(ok);
                            self.fail(bad);
                            let dst = self.out.k.vreg();
                            self.emit(Inst::Trunc { dst, a: xv })
                        }
                        CAST_TO_I1 => {
                            let m = self.cmp(CmpPred::NeqUq, xv, zero);
                            self.masks.insert(y, m);
                            self.select(m, one, zero)
                        }
                        _ => return Err(No),
                    };
                    self.put_val(y, yv);
                }
                op::IF => {
                    let cond_v = input(0);
                    if let Some(&reject_on_true) = self.plan.reject_ifs.get(&oi) {
                        if self.tile().is_some() {
                            return Err(No);
                        }
                        let raw = self.mask_of(cond_v)?;
                        let m = if reject_on_true { raw } else { self.bnot(raw) };
                        self.fail(m);
                    } else {
                        let rt = self.m.region_of(&o, 0);
                        let re = self.m.region_of(&o, 1);
                        let tops = self.m.regions[rt as usize].ops.clone();
                        let eops = self.m.regions[re as usize].ops.clone();
                        self.ops(&tops)?;
                        self.ops(&eops)?;
                        let (Some(&yt_oi), Some(&ye_oi)) = (tops.last(), eops.last()) else {
                            return Err(No);
                        };
                        let yt = self.m.ops[yt_oi as usize];
                        let ye = self.m.ops[ye_oi as usize];
                        let m = self.mask_of(cond_v)?;
                        for k in 0..o.n_out as usize {
                            let tv = self.get_val(self.m.input(&yt, k))?;
                            let ev = self.get_val(self.m.input(&ye, k))?;
                            let yv = self.select(m, tv, ev);
                            self.put_val(self.m.output(&o, k), yv);
                        }
                    }
                }
                op::ADJ_ZERO => {
                    let off = (self.adj_off)(input(0)).ok_or(No)?;
                    self.zero_cell(off)?;
                }
                op::ADJ_READ => {
                    let off = (self.adj_off)(input(0)).ok_or(No)?;
                    let cv = self.load_cell(off)?;
                    self.put_val(self.m.output(&o, 0), cv);
                }
                op::ADJ_ACCUM => self.adj_accum(oi, &o)?,
                _ => return Err(No),
            }
        }
        Ok(())
    }

    fn adj_accum(&mut self, oi: u32, o: &Op) -> R<()> {
        let zero = Src::Const(KConst::Zero);
        let one = Src::Const(KConst::One);
        let two = Src::Const(KConst::Two);
        let inf = Src::Const(KConst::Inf);
        let input = |k: usize| self.m.input(o, k);
        let dst = |b: &Self, occ: u8, v: u32| -> R<Dst> {
            Ok(Dst {
                oi,
                occ,
                off: (b.adj_off)(v).ok_or(No)?,
            })
        };
        match o.sub {
            adj::WHOLE => {
                let d = dst(self, 0, input(0))?;
                let vv = self.get_val(input(1))?;
                self.accum_cell(d, vv, false)?;
            }
            adj::ASSIGN => {
                let d = dst(self, 0, input(0))?;
                let vv = self.get_val(input(1))?;
                self.write_cell(d, vv)?;
            }
            adj::LP => {
                let d = dst(self, 0, input(0))?;
                self.accum_lp(d)?;
            }
            adj::SELECT_ROUTE => {
                let d = dst(self, 0, input(0))?;
                let cv = self.get_val(input(1))?;
                let sv = self.get_val(input(2))?;
                let pred = if o.aux != 0 {
                    CmpPred::NeqUq
                } else {
                    CmpPred::EqOq
                };
                let m = self.cmp(pred, cv, zero);
                let delta = self.select(m, sv, Src::Const(KConst::NegZero));
                self.accum_select_route(d, delta, m)?;
            }
            adj::INDEX => {
                let vv = self.get_val(input(1))?;
                self.accum_index(oi, vv);
            }
            adj::UNARY_RULE => {
                let (dst_v, x, y, seed) = (input(0), input(1), input(2), input(3));
                let uop = (o.aux & 0xFFFF) as u16;
                if !un::has_pullback(uop) {
                    return Ok(());
                }
                let d = dst(self, 0, dst_v)?;
                let t = self.get_val(seed)?;
                match uop {
                    un::NEG => self.accum_cell(d, t, true)?,
                    un::EXP => {
                        let yv = self.get_val(y)?;
                        let dv = self.alu(Alu::Mul, t, yv);
                        self.accum_cell(d, dv, false)?;
                    }
                    un::LOG => {
                        let xv = self.get_val(x)?;
                        let dv = self.alu(Alu::Div, t, xv);
                        self.accum_cell(d, dv, false)?;
                    }
                    un::LOG1P => {
                        let xv = self.get_val(x)?;
                        let den = self.alu(Alu::Add, one, xv);
                        let dv = self.alu(Alu::Div, t, den);
                        self.accum_cell(d, dv, false)?;
                    }
                    un::LOG1M => {
                        let xv = self.get_val(x)?;
                        let den = self.alu(Alu::Sub, xv, one);
                        let dv = self.alu(Alu::Div, t, den);
                        self.accum_cell(d, dv, false)?;
                    }
                    un::SQRT => {
                        let yv = self.get_val(y)?;
                        let nz = self.cmp(CmpPred::NeqUq, yv, zero);
                        let den = self.alu(Alu::Mul, two, yv);
                        let q = self.alu(Alu::Div, t, den);
                        let dv = self.select(nz, q, zero);
                        self.accum_cell(d, dv, false)?;
                    }
                    un::SQUARE => {
                        let xv = self.get_val(x)?;
                        let t2 = self.alu(Alu::Mul, t, two);
                        let dv = self.alu(Alu::Mul, t2, xv);
                        self.accum_cell(d, dv, false)?;
                    }
                    un::INV => {
                        let xv = self.get_val(x)?;
                        let x2 = self.alu(Alu::Mul, xv, xv);
                        let ax2 = self.fabs(x2);
                        let fin = self.cmp(CmpPred::LtOs, ax2, inf);
                        let nz = self.cmp(CmpPred::NeqUq, x2, zero);
                        let ok = self.alu(Alu::And, fin, nz);
                        let q1 = self.alu(Alu::Div, t, x2);
                        let tx = self.alu(Alu::Div, t, xv);
                        let q2 = self.alu(Alu::Div, tx, xv);
                        let q = self.select(ok, q1, q2);
                        let dv = self.fneg(q);
                        self.accum_cell(d, dv, false)?;
                    }
                    un::FABS => {
                        let xv = self.get_val(x)?;
                        let nan = self.cmp(CmpPred::UnordQ, xv, xv);
                        let pos = self.cmp(CmpPred::GtOs, xv, zero);
                        let neg = self.cmp(CmpPred::LtOs, xv, zero);
                        let nt = self.fneg(t);
                        let dv = self.select(neg, nt, zero);
                        let dv = self.select(pos, t, dv);
                        self.accum_fabs(d, dv, nan, xv)?;
                    }
                    _ => return Err(No),
                }
            }
            adj::BINARY_RULE => {
                let (da, db, a, b, y, seed) =
                    (input(0), input(1), input(2), input(3), input(4), input(5));
                let bop = (o.aux & 0xFFFF) as u16;
                if !matches!(
                    bop,
                    bin::ADD | bin::SUB | bin::MUL | bin::DIV | bin::MULTIPLY_LOG
                ) {
                    return Ok(());
                }
                let da_dst = if (o.aux >> 16) & 1 != 0 {
                    Some(dst(self, 0, da)?)
                } else {
                    None
                };
                let db_dst = if (o.aux >> 17) & 1 != 0 {
                    Some(dst(self, 1, db)?)
                } else {
                    None
                };
                if bop == bin::MULTIPLY_LOG && da_dst.is_some() {
                    return Ok(());
                }
                let t = self.get_val(seed)?;
                match bop {
                    bin::MULTIPLY_LOG => {
                        if let Some(d) = db_dst {
                            let av = self.get_val(a)?;
                            let bv = self.get_val(b)?;
                            let ta = self.alu(Alu::Mul, t, av);
                            let dv = self.alu(Alu::Div, ta, bv);
                            self.accum_cell(d, dv, false)?;
                        }
                    }
                    bin::ADD => {
                        if let Some(d) = da_dst {
                            self.accum_cell(d, t, false)?;
                        }
                        if let Some(d) = db_dst {
                            self.accum_cell(d, t, false)?;
                        }
                    }
                    bin::SUB => {
                        if let Some(d) = da_dst {
                            self.accum_cell(d, t, false)?;
                        }
                        if let Some(d) = db_dst {
                            self.accum_cell(d, t, true)?;
                        }
                    }
                    bin::MUL => {
                        if let Some(d) = da_dst {
                            let bv = self.get_val(b)?;
                            let dv = self.alu(Alu::Mul, t, bv);
                            self.accum_cell(d, dv, false)?;
                        }
                        if let Some(d) = db_dst {
                            let av = self.get_val(a)?;
                            let dv = self.alu(Alu::Mul, t, av);
                            self.accum_cell(d, dv, false)?;
                        }
                    }
                    bin::DIV => {
                        let bv = self.get_val(b)?;
                        let da_ = self.alu(Alu::Div, t, bv);
                        if let Some(d) = da_dst {
                            self.accum_cell(d, da_, false)?;
                        }
                        if let Some(d) = db_dst {
                            let db_ = if o.law == DIV_SAFE_GROUPING {
                                let yv = self.get_val(y)?;
                                let ny = self.fneg(yv);
                                self.alu(Alu::Mul, ny, da_)
                            } else {
                                let av = self.get_val(a)?;
                                let b2 = self.alu(Alu::Mul, bv, bv);
                                let ab2 = self.fabs(b2);
                                let fin = self.cmp(CmpPred::LtOs, ab2, inf);
                                let nz = self.cmp(CmpPred::NeqUq, b2, zero);
                                let ok = self.alu(Alu::And, fin, nz);
                                let ua = self.alu(Alu::Mul, t, av);
                                let nua = self.fneg(ua);
                                let p1 = self.alu(Alu::Div, nua, b2);
                                let nda = self.fneg(da_);
                                let ab = self.alu(Alu::Div, av, bv);
                                let p2 = self.alu(Alu::Mul, nda, ab);
                                self.select(ok, p1, p2)
                            };
                            self.accum_cell(d, db_, false)?;
                        }
                    }
                    _ => unreachable!(),
                }
            }
            adj::TERNARY_RULE => {
                let (da, db, dc, a, b, seed) =
                    (input(0), input(1), input(2), input(3), input(4), input(7));
                let neg_p = o.aux & RULE_NEG_PRODUCT != 0;
                let neg_c = o.aux & RULE_NEG_ADDEND != 0;
                let t = self.get_val(seed)?;
                let tp = if neg_p { self.fneg(t) } else { t };
                if (o.aux >> 16) & 1 != 0 {
                    let d = dst(self, 0, da)?;
                    let bv = self.get_val(b)?;
                    let dv = self.alu(Alu::Mul, tp, bv);
                    self.accum_cell(d, dv, false)?;
                }
                if (o.aux >> 17) & 1 != 0 {
                    let d = dst(self, 1, db)?;
                    let av = self.get_val(a)?;
                    let dv = self.alu(Alu::Mul, tp, av);
                    self.accum_cell(d, dv, false)?;
                }
                if (o.aux >> 18) & 1 != 0 {
                    let d = dst(self, 2, dc)?;
                    self.accum_cell(d, t, neg_c)?;
                }
            }
            _ => return Err(No),
        }
        Ok(())
    }
}

impl Lower<'_, '_> {
    /// The kernel for the lane ops `ops` in `mode`, or `None` when the AVX
    /// path is off or the ops need the `F64X2` loop.
    pub(super) fn avx_kernel(
        &self,
        ops: &[u32],
        plan: &BlockSimdPlan,
        mode: Mode<'_>,
    ) -> Option<KernelPlan> {
        self.avx?;
        let is_reg = matches!(mode, Mode::Reg { .. });
        let iv = match &mode {
            Mode::Reg { iv_val, .. } => Some(*iv_val),
            Mode::Tile(_) => None,
        };
        let adj_off = |v: u32| self.adj_offset(v);
        let mut kb = KernelBuilder {
            m: self.m,
            plan,
            native_fma: self.native_fma,
            adj_off: &adj_off,
            mode,
            out: KernelPlan {
                k: Kernel::default(),
                ptrs: Vec::new(),
                scalars: Vec::new(),
                targets: Vec::new(),
                shadows: Vec::new(),
                shadow_any: Vec::new(),
                fail: None,
                code: Vec::new(),
            },
            vals: HashMap::default(),
            masks: HashMap::default(),
            ptr_of: HashMap::default(),
            scalar_of: HashMap::default(),
            shadow_acc: HashMap::default(),
            any_acc: HashMap::default(),
            rcells: HashMap::default(),
            zero_cells: HashSet::default(),
            has_check: false,
            index_dsts: Vec::new(),
        };
        if let Some(iv) = iv {
            kb.vals.insert(iv, Src::Iv);
        }
        kb.ops(ops).ok()?;
        let out = &kb.out;
        if out.ptrs.len() > MAX_PTRS {
            return None;
        }
        // Each lane adds into its own element. Two adds into one array
        // could meet an element in another order than pairs of lanes do.
        // (Extracts read values, the pool or the data, never adjoints.)
        let mut dsts = kb.index_dsts.clone();
        dsts.sort_unstable();
        let n = dsts.len();
        dsts.dedup();
        if dsts.len() != n {
            return None;
        }
        if is_reg {
            // Checks run after the whole chunk, which is only the same when
            // a failed chunk has written nothing.
            if kb.has_check && plan.has_adj_index {
                return None;
            }
            if out.targets.len() != plan.target_adds.len() {
                return None;
            }
        }
        // Encode now, so that a kernel that does not fit (too many
        // accumulators or arguments, or a stack frame too deep to skip
        // probes) keeps the F64X2 loop instead of failing the compile.
        let mut kp = kb.out;
        kp.code = crate::x86_simd::compile(&kp.k, self.avx?).ok()?;
        Some(kp)
    }

    /// Calls the kernel of `kp` over `nbytes` (a multiple of 32; of 64 when
    /// the kernel reduces) with its pointer arguments at `ptrs` and lane
    /// index `iv_base`. Returns the argument block, which holds the
    /// kernel's outputs.
    pub(super) fn avx_call(
        &mut self,
        kp: &KernelPlan,
        plan: &BlockSimdPlan,
        ptrs: &[Value],
        nbytes: Value,
        iv_base: Option<Value>,
    ) -> Result<(cranelift_codegen::ir::StackSlot, Layout), Fail> {
        let at = self.code.borrow_mut().place_kernel(kp.code.clone())?;
        let l = kp.k.layout();
        let slot = stack_slot(&mut self.b, l.size() as u32);
        self.b.ins().stack_store(PTR, nbytes, slot, Layout::NBYTES);
        if let Some(iv) = iv_base {
            self.b.ins().stack_store(PTR, iv, slot, Layout::IV_BASE);
        }
        for (p, &v) in ptrs.iter().enumerate() {
            self.b.ins().stack_store(PTR, v, slot, l.ptr(p as u16));
        }
        for (k, s) in kp.scalars.iter().enumerate() {
            let x = match *s {
                ScalarArg::Val(v) => {
                    if let Some(&c) = plan.const_vals.get(&v) {
                        self.fconst(c)
                    } else {
                        let vm = self.vm(v);
                        self.ld(vm, Ix::C(0))
                    }
                }
                ScalarArg::LpSeed => {
                    self.b
                        .ins()
                        .load(F64, mem(), self.frame, self.o.lp_adj as i32)
                }
            };
            self.b.ins().stack_store(PTR, x, slot, l.scalar(k as u16));
        }
        let args = self.b.ins().stack_addr(PTR, slot, 0);
        let f = self.b.ins().iadd_imm_s(self.code_base, at as i64);
        self.b
            .ins()
            .call_indirect(self.sigs.kernel_nothrow, f, &[args]);
        Ok((slot, l))
    }
}
