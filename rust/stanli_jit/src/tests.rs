//! Differential tests of the lowering's loop optimizations.
//!
//! Opt level 0 lowers loops plainly: no deferred
//! Select arms and no loop copies chosen by constant checks. The runtime's
//! conformance suite checks that lowering against the interpreter. These
//! tests run the same modules at opt levels 0 and 2 and require the whole
//! frame (values, adjoints, lp, tape and errors) to match bit for bit.

use crate::slr1::{
    op, FrameOffsets, ABI_VERSION, ENTRY_JACOBIAN, FRAME_OFFSET_WORDS, NONE, SLR1_MAGIC,
    SLR1_VERSION,
};
use crate::{fns, Code, Exec, Options};
use std::mem::offset_of;

use crate::slr1_gen::{adj, bin, cmp, un};

// Short aliases for generated sub-op constants (tools/ir_schema/ops.py).
const U_NEG: u16 = un::NEG;
const U_EXP: u16 = un::EXP;
const U_LOG1P: u16 = un::LOG1P;
const U_INV: u16 = un::INV;
const B_ADD: u16 = bin::ADD;
const B_SUB: u16 = bin::SUB;
const B_MUL: u16 = bin::MUL;
const B_IADD: u16 = bin::IADD;
const B_ISUB: u16 = bin::ISUB;
const B_IMUL: u16 = bin::IMUL;
const C_GT: u16 = cmp::GT;
const A_WHOLE: u16 = adj::WHOLE;
const A_INDEX: u16 = adj::INDEX;

// ---- SLR1 writer -----------------------------------------------------------

#[derive(Clone, Copy)]
struct OpRec {
    kind: u16,
    sub: u16,
    law: u8,
    n_in: u16,
    n_out: u16,
    n_regions: u16,
    first_in: u32,
    first_out: u32,
    first_region: u32,
    aux: u32,
    flags: u8,
}

struct FnRec {
    body: u32,
    /// Function::params, all active.
    params: Vec<u32>,
    /// Function::results.
    results: Vec<u32>,
    n_adj: i64,
    cells: Vec<i64>,
    val_to_cell: Vec<u32>,
    /// Function::comp_cell (empty: no cell has a compensation).
    comp: Vec<u32>,
}

#[derive(Default)]
struct Builder {
    /// (rank, len, val_offset) per value.
    types: Vec<(u8, i32, i64)>,
    n_vals: i64,
    ops: Vec<OpRec>,
    operands: Vec<u32>,
    regions: Vec<(Vec<u32>, Vec<u32>)>,
    functions: Vec<FnRec>,
    pool: Vec<f64>,
    /// (opcode, n_in, stateful, adjoint_mask, dyn_lengths, dyn_extent_in,
    /// dyn_capacity) per kernel site.
    sites: Vec<SiteRec>,
    messages: Vec<Vec<u8>>,
    entries: [u32; 4],
    /// The Jacobian request: the zero ranges, when the module asks for one.
    jacobian: Option<Vec<(i64, i64)>>,
    /// Function k is a multi-sweep backward when multi_sweep[k] is set.
    multi_sweep: Vec<bool>,
    /// The region that new ops go to.
    cur: Vec<u32>,
}

#[derive(Clone, Copy, Default)]
struct SiteRec {
    stateful: bool,
    adjoint_mask: u8,
    dyn_lengths: u8,
    dyn_extent_in: i8,
    dyn_capacity: i64,
    variant: u8,
    scratch_len: i64,
    /// The site's opcode; 0 writes 1.
    opcode: u16,
    /// The site's n_in; 0 writes 6.
    n_in: u8,
}

impl Builder {
    fn new() -> Builder {
        Builder {
            entries: [NONE; 4],
            ..Default::default()
        }
    }
    fn value(&mut self, len: i32, rank: u8) -> u32 {
        self.types.push((rank, len, self.n_vals));
        self.n_vals += len as i64;
        (self.types.len() - 1) as u32
    }
    fn scalar(&mut self) -> u32 {
        self.value(1, 0)
    }
    fn vec(&mut self, len: i32) -> u32 {
        self.value(len, 1)
    }
    fn region(&mut self, args: Vec<u32>) -> u32 {
        self.regions.push((args, Vec::new()));
        (self.regions.len() - 1) as u32
    }
    #[allow(clippy::too_many_arguments)]
    fn emit(
        &mut self,
        kind: u16,
        sub: u16,
        law: u8,
        ins: &[u32],
        outs: &[u32],
        first_region: u32,
        n_regions: u16,
        aux: u32,
    ) {
        let first_in = self.operands.len() as u32;
        self.operands.extend_from_slice(ins);
        let first_out = self.operands.len() as u32;
        self.operands.extend_from_slice(outs);
        self.ops.push(OpRec {
            kind,
            sub,
            law,
            n_in: ins.len() as u16,
            n_out: outs.len() as u16,
            n_regions,
            first_in,
            first_out,
            first_region,
            aux,
            flags: 0,
        });
        let oi = (self.ops.len() - 1) as u32;
        let r = *self.cur.last().unwrap();
        self.regions[r as usize].1.push(oi);
    }
    fn emit1(&mut self, kind: u16, sub: u16, ins: &[u32], len: i32) -> u32 {
        let y = if len == 1 {
            self.scalar()
        } else {
            self.vec(len)
        };
        self.emit(kind, sub, 0, ins, &[y], 0, 0, 0);
        y
    }
    /// The CallKernel and Rng ops, each of which has a context of its own
    /// after the per-site ones.
    fn kernel_ops(&self) -> usize {
        self.ops
            .iter()
            .filter(|o| o.kind == op::CALL_KERNEL || o.kind == op::RNG)
            .count()
    }
    fn begin_function(&mut self) -> u32 {
        let body = self.region(Vec::new());
        self.cur = vec![body];
        self.functions.push(FnRec {
            body,
            params: Vec::new(),
            results: Vec::new(),
            n_adj: 0,
            cells: Vec::new(),
            val_to_cell: Vec::new(),
            comp: Vec::new(),
        });
        (self.functions.len() - 1) as u32
    }
    /// Gives each of `vs` an adjoint cell in function `f`.
    fn cells(&mut self, f: u32, vs: &[u32]) {
        let fr = &mut self.functions[f as usize];
        for &v in vs {
            let len = self.types[v as usize].1 as i64;
            if fr.val_to_cell.len() <= v as usize {
                fr.val_to_cell.resize(v as usize + 1, NONE);
            }
            fr.val_to_cell[v as usize] = fr.cells.len() as u32;
            fr.cells.push(fr.n_adj);
            fr.n_adj += len;
        }
    }
    fn konst(&mut self, x: f64) -> u32 {
        self.pool.push(x);
        let y = self.scalar();
        let at = (self.pool.len() - 1) as u32;
        self.emit(op::CONST, 0, 0, &[], &[y], 0, 0, at);
        y
    }
    /// A Const vector of `xs`, appended to the pool.
    fn konst_vec(&mut self, xs: &[f64]) -> u32 {
        let at = self.pool.len() as u32;
        self.pool.extend_from_slice(xs);
        let y = self.vec(xs.len() as i32);
        self.emit(op::CONST, 0, 0, &[], &[y], 0, 0, at);
        y
    }
    /// A new value of `v`'s type in `v`'s slots, as version coalescing
    /// gives an Insert's result.
    fn same_slots(&mut self, v: u32) -> u32 {
        let t = self.types[v as usize];
        self.types.push(t);
        (self.types.len() - 1) as u32
    }
    fn arg(&mut self, len: i32, at: u32) -> u32 {
        let y = self.vec(len);
        self.emit(op::ARG, 0, 0, &[], &[y], 0, 0, at);
        y
    }
    fn unary(&mut self, sub: u16, x: u32) -> u32 {
        self.emit1(op::UNARY, sub, &[x], 1)
    }
    fn binary(&mut self, sub: u16, a: u32, b: u32) -> u32 {
        self.emit1(op::BINARY, sub, &[a, b], 1)
    }
    fn cmp(&mut self, sub: u16, a: u32, b: u32) -> u32 {
        self.emit1(op::CMP, sub, &[a, b], 1)
    }
    fn select(&mut self, c: u32, a: u32, b: u32) -> u32 {
        self.emit1(op::SELECT, 0, &[c, a, b], 1)
    }
    fn extract(&mut self, x: u32, i: u32) -> u32 {
        self.emit1(op::EXTRACT, 0, &[x, i], 1)
    }
    fn target_add(&mut self, x: u32) {
        self.emit(op::TARGET_ADD, 0, 0, &[x], &[], 0, 0, 0);
    }
    fn push(&mut self, x: u32) {
        self.emit(op::TAPE_PUSH_F64, 0, 0, &[x], &[], 0, 0, 0);
    }
    fn pop(&mut self) -> u32 {
        let y = self.scalar();
        self.emit(op::TAPE_POP_F64, 0, 0, &[], &[y], 0, 0, 0);
        y
    }
    fn adj(&mut self, mode: u16, ins: &[u32]) {
        self.emit(op::ADJ_ACCUM, mode, 0, ins, &[], 0, 0, 0);
    }
    fn yield_(&mut self, vs: &[u32]) {
        self.emit(op::YIELD, 0, 0, vs, &[], 0, 0, 0);
    }
    /// for (iv = lo; iv <= hi; ++iv), carrying `init`; returns the outputs.
    fn for_loop(
        &mut self,
        lo: u32,
        hi: u32,
        init: &[u32],
        body: impl FnOnce(&mut Builder, u32, &[u32]) -> Vec<u32>,
    ) -> Vec<u32> {
        let iv = self.scalar();
        let carried: Vec<u32> = init.iter().map(|_| self.scalar()).collect();
        let mut args = vec![iv];
        args.extend(&carried);
        let r = self.region(args);
        self.cur.push(r);
        let ys = body(self, iv, &carried);
        self.yield_(&ys);
        self.cur.pop();
        let outs: Vec<u32> = init.iter().map(|_| self.scalar()).collect();
        let mut ins = vec![lo, hi];
        ins.extend(init);
        self.emit(op::FOR, 0, 0, &ins, &outs, r, 1, 0);
        outs
    }
    fn if_else(
        &mut self,
        c: u32,
        n_out: usize,
        then: impl FnOnce(&mut Builder) -> Vec<u32>,
        els: impl FnOnce(&mut Builder) -> Vec<u32>,
    ) -> Vec<u32> {
        let rt = self.region(Vec::new());
        let re = self.region(Vec::new());
        assert_eq!(re, rt + 1);
        self.cur.push(rt);
        let ys = then(self);
        self.yield_(&ys);
        self.cur.pop();
        self.cur.push(re);
        let ys = els(self);
        self.yield_(&ys);
        self.cur.pop();
        let outs: Vec<u32> = (0..n_out).map(|_| self.scalar()).collect();
        self.emit(op::IF, 0, 0, &[c], &outs, rt, 2, 0);
        outs
    }

    fn serialize(&self, off: &FrameOffsets) -> Vec<u8> {
        let mut w: Vec<u8> = Vec::new();
        let u8_ = |w: &mut Vec<u8>, x: u8| w.push(x);
        let u16_ = |w: &mut Vec<u8>, x: u16| w.extend_from_slice(&x.to_le_bytes());
        let u32_ = |w: &mut Vec<u8>, x: u32| w.extend_from_slice(&x.to_le_bytes());
        let i64_ = |w: &mut Vec<u8>, x: i64| w.extend_from_slice(&x.to_le_bytes());
        u32_(&mut w, SLR1_MAGIC);
        u32_(&mut w, SLR1_VERSION);
        u32_(&mut w, ABI_VERSION);
        u32_(&mut w, 4);
        for e in self.entries {
            u32_(&mut w, e);
        }
        u32_(&mut w, FRAME_OFFSET_WORDS as u32);
        // SAFETY: FrameOffsets is repr(C) and made of exactly 51 u32s.
        let words: [u32; FRAME_OFFSET_WORDS] = unsafe { std::mem::transmute(*off) };
        for x in words {
            u32_(&mut w, x);
        }
        u32_(&mut w, self.types.len() as u32);
        for &(rank, len, at) in &self.types {
            for x in [0, rank, 0, 0, 0] {
                u8_(&mut w, x);
            }
            let dims = [if rank == 0 { 0 } else { len }, 0, 0, 0];
            for d in dims {
                u32_(&mut w, d as u32);
            }
            i64_(&mut w, at);
        }
        i64_(&mut w, self.n_vals);
        u32_(&mut w, self.ops.len() as u32);
        for o in &self.ops {
            u16_(&mut w, o.kind);
            u16_(&mut w, o.sub);
            u8_(&mut w, o.law);
            u8_(&mut w, o.flags);
            u16_(&mut w, o.n_in);
            u16_(&mut w, o.n_out);
            u16_(&mut w, o.n_regions);
            for x in [o.first_in, o.first_out, o.first_region, o.aux] {
                u32_(&mut w, x);
            }
        }
        u32_(&mut w, self.operands.len() as u32);
        for &x in &self.operands {
            u32_(&mut w, x);
        }
        u32_(&mut w, self.regions.len() as u32);
        for (args, ops) in &self.regions {
            u32_(&mut w, args.len() as u32);
            for &a in args {
                u32_(&mut w, a);
            }
            u32_(&mut w, ops.len() as u32);
            for &o in ops {
                u32_(&mut w, o);
            }
        }
        u32_(&mut w, self.functions.len() as u32);
        for (fi, f) in self.functions.iter().enumerate() {
            u32_(&mut w, f.body);
            u8_(&mut w, 0);
            u8_(&mut w, u8::from(self.multi_sweep.get(fi) == Some(&true)));
            u32_(&mut w, f.params.len() as u32);
            for &p in &f.params {
                u32_(&mut w, p);
            }
            for _ in &f.params {
                u8_(&mut w, 1); // active
            }
            u32_(&mut w, f.results.len() as u32);
            for &r in &f.results {
                u32_(&mut w, r);
            }
            i64_(&mut w, f.n_adj);
            u32_(&mut w, f.cells.len() as u32);
            for &c in &f.cells {
                i64_(&mut w, c);
            }
            u32_(&mut w, f.val_to_cell.len() as u32);
            for &c in &f.val_to_cell {
                u32_(&mut w, c);
            }
        }
        u32_(&mut w, self.pool.len() as u32);
        for &x in &self.pool {
            i64_(&mut w, x.to_bits() as i64);
        }
        u32_(&mut w, self.sites.len() as u32);
        for st in &self.sites {
            u16_(&mut w, if st.opcode == 0 { 1 } else { st.opcode });
            for x in [
                st.variant,
                0,
                if st.n_in == 0 { 6 } else { st.n_in },
                1,
                st.stateful as u8,
                1,
                0x3F,
                3,
                st.adjoint_mask,
            ] {
                u8_(&mut w, x);
            }
            u8_(&mut w, st.dyn_lengths);
            u8_(&mut w, st.dyn_extent_in as u8);
            i64_(&mut w, st.dyn_capacity);
            i64_(&mut w, st.scratch_len);
            u32_(&mut w, 0); // idata
        }
        u32_(&mut w, self.messages.len() as u32);
        for m in &self.messages {
            u32_(&mut w, m.len() as u32);
            w.extend_from_slice(m);
        }
        for _ in &self.messages {
            u8_(&mut w, 0); // error class
            u32_(&mut w, 0); // chunks
            u32_(&mut w, 0); // shapes
            u8_(&mut w, 0); // tuple
        }
        let zero = self.jacobian.clone().unwrap_or_default();
        u8_(&mut w, u8::from(self.jacobian.is_some()));
        u32_(&mut w, zero.len() as u32);
        for (b, e) in zero {
            i64_(&mut w, b);
            i64_(&mut w, e);
        }
        for f in &self.functions {
            u32_(&mut w, f.comp.len() as u32);
            for &c in &f.comp {
                u32_(&mut w, c);
            }
        }
        self.write_test_block_plans(&mut w);
        w
    }

    /// Test-only PLN1 emitter for synthetic `FOR_BLOCK` loops constructed by
    /// `tests::Builder` (production modules get their plans from C++
    /// `plan_module_block_loops` in `stanlir_block_plan.cpp`).
    fn write_test_block_plans(&self, w: &mut Vec<u8>) {
        use crate::slr1::BLOCK_PLAN_MAGIC;
        let mut plans = Vec::new();
        for (fi, f) in self.functions.iter().enumerate() {
            let mut stack = vec![f.body];
            while let Some(ri) = stack.pop() {
                for &oi in &self.regions[ri as usize].1 {
                    let o = &self.ops[oi as usize];
                    stack.extend(o.first_region..o.first_region + o.n_regions as u32);
                    if let Some(p) = self.collect_test_block_plan(f, oi) {
                        plans.push((fi as u32, oi, p));
                    }
                }
            }
        }
        if plans.is_empty() {
            return;
        }
        let u32_ = |w: &mut Vec<u8>, x: u32| w.extend_from_slice(&x.to_le_bytes());
        let i64_ = |w: &mut Vec<u8>, x: i64| w.extend_from_slice(&x.to_le_bytes());
        u32_(w, BLOCK_PLAN_MAGIC);
        u32_(w, plans.len() as u32);
        for (fi, oi, p) in &plans {
            u32_(w, *fi);
            u32_(w, *oi);
            w.push(
                u8::from(p.uses_adj)
                    | (u8::from(p.has_block_callout) << 1)
                    | (u8::from(p.has_indirect_extract) << 2)
                    | (u8::from(p.has_check_index) << 3)
                    | (u8::from(p.has_adj_index) << 4)
                    | (u8::from(p.has_indirect_adj_index) << 5)
                    | (u8::from(p.has_in_body_throw) << 6)
                    | (u8::from(p.has_cast_to_i32) << 7),
            );
            u32_(w, p.val_tiles.len() as u32);
            p.val_tiles.iter().for_each(|&v| u32_(w, v));
            u32_(w, p.body_vals.len() as u32);
            p.body_vals.iter().for_each(|&v| u32_(w, v));
            u32_(w, p.cell_tiles.len() as u32);
            p.cell_tiles.iter().for_each(|&c| i64_(w, c));
            u32_(w, p.const_vals.len() as u32);
            for (&v, &c) in &p.const_vals {
                u32_(w, v);
                i64_(w, c.to_bits() as i64);
            }
            u32_(w, p.affine_iv.len() as u32);
            for (&v, &(off, wr)) in &p.affine_iv {
                u32_(w, v);
                w.extend_from_slice(&off.to_le_bytes());
                w.push(u8::from(wr));
            }
            u32_(w, p.contig_checks.len() as u32);
            for &(b, off, wr) in &p.contig_checks {
                u32_(w, b);
                w.extend_from_slice(&off.to_le_bytes());
                w.push(u8::from(wr));
            }
            u32_(w, p.reject_ifs.len() as u32);
            for (&roi, &on_t) in &p.reject_ifs {
                u32_(w, roi);
                w.push(u8::from(on_t));
            }
            u32_(w, p.target_adds.len() as u32);
            for &(v, c) in &p.target_adds {
                u32_(w, v);
                w.push(u8::from(c));
            }
            u32_(w, p.shadow_writes.len() as u32);
            for sw in &p.shadow_writes {
                u32_(w, sw.op_idx);
                w.push(sw.occ);
                u32_(w, sw.dst);
                i64_(w, sw.adj_off);
                w.push(u8::from(sw.compensated));
            }
            u32_(w, p.proven_indirect_adj_idx.len() as u32);
            p.proven_indirect_adj_idx.iter().for_each(|&v| u32_(w, v));
            u32_(w, p.arm_guards.len() as u32);
            for g in &p.arm_guards {
                u32_(w, g.cond);
                w.push(u8::from(g.when_true));
                u32_(w, g.finite.len() as u32);
                g.finite.iter().for_each(|&v| u32_(w, v));
            }
            u32_(w, p.arm_skips.len() as u32);
            for s in &p.arm_skips {
                u32_(w, s.op_idx);
                u32_(w, s.guard);
                w.push(s.fill_mask);
                for &f in &s.fill {
                    w.extend_from_slice(&f.to_le_bytes());
                }
            }
        }
    }

    fn collect_test_block_plan(&self, f: &FnRec, oi: u32) -> Option<crate::slr1::BlockSimdPlan> {
        use crate::slr1::{BlockSimdPlan, ShadowWrite};
        use crate::slr1_gen::{
            adj, bin, block_callout, cast, cmp, ternary, un, FMA_CONTRACTED, FOR_BLOCK,
            FOR_REVERSE, IF_PUSH_BIT, K_COMPENSATED, LOOP_PUSH_TRIP, OP_FLAG_ADJ_OVERWRITE,
            OP_FLAG_MAY_THROW,
        };
        use std::collections::{HashMap, HashSet};

        const IN_UN: &[u16] = &[
            un::NEG,
            un::FABS,
            un::SQRT,
            un::SQUARE,
            un::INV,
            un::INEG,
            un::NOT,
        ];
        const IN_BIN: &[u16] = &[
            bin::ADD,
            bin::SUB,
            bin::MUL,
            bin::DIV,
            bin::IADD,
            bin::ISUB,
            bin::IMUL,
            bin::AND,
            bin::OR,
        ];
        const ADJ_UN_OK: &[u16] = &[
            un::NEG,
            un::EXP,
            un::LOG,
            un::LOG1P,
            un::LOG1M,
            un::LGAMMA,
            un::LOG1P_EXP,
            un::SQRT,
            un::SQUARE,
            un::INV,
            un::FABS,
            un::FLOOR,
            un::CEIL,
            un::TRUNC,
            un::ROUND,
            un::INEG,
            un::NOT,
            un::IABS,
        ];
        const ADJ_BIN_OK: &[u16] = &[bin::ADD, bin::SUB, bin::MUL, bin::DIV];

        let o = &self.ops[oi as usize];
        if o.kind != op::FOR
            || (o.law & FOR_BLOCK) == 0
            || (o.law & (FOR_REVERSE | LOOP_PUSH_TRIP)) != 0
            || o.n_out != 0
            || o.n_regions != 1
        {
            return None;
        }
        let (bargs, bops) = (
            &self.regions[o.first_region as usize].0,
            &self.regions[o.first_region as usize].1,
        );
        let len = |v: u32| self.types[v as usize].1 as i64;
        if bops.is_empty() || bops.len() > 256 || bargs.len() != 1 || len(bargs[0]) != 1 {
            return None;
        }
        let inp = |x: &OpRec, k: usize| self.operands[x.first_in as usize + k];
        let outp = |x: &OpRec, k: usize| self.operands[x.first_out as usize + k];
        let has_cell = |v: u32| f.val_to_cell.get(v as usize).is_some_and(|&c| c != NONE);
        let adj_off = |v: u32| -> Option<i64> {
            let &c = f.val_to_cell.get(v as usize)?;
            let &at = (c != NONE).then(|| f.cells.get(c as usize)).flatten()?;
            (at >= 0 && at + len(v) <= f.n_adj).then_some(at)
        };
        let comp_off = |v: u32| -> Option<i64> {
            let &ci = f.val_to_cell.get(v as usize)?;
            let &ec = (ci != NONE).then(|| f.comp.get(ci as usize)).flatten()?;
            (ec != NONE)
                .then(|| f.cells.get(ec as usize).copied())
                .flatten()
        };
        let exact_i32 = |c: f64| {
            (c.is_finite() && c == c.trunc() && c >= i32::MIN as f64 && c <= i32::MAX as f64)
                .then_some(c as i32)
        };
        let sc = |x: &OpRec, from: usize, to: usize| (from..to).all(|k| len(inp(x, k)) == 1);
        let s1 = |x: &OpRec, ni: u16| x.n_in == ni && x.n_out == 1 && sc(x, 0, ni as usize);

        let iv = bargs[0];
        let mut p = BlockSimdPlan::default();
        let (mut defined, mut cells) = (HashSet::new(), HashSet::new());
        let mut note_outs = |x: &OpRec| -> bool {
            (0..x.n_out as usize).all(|k| {
                let y = outp(x, k);
                if len(y) != 1 {
                    return false;
                }
                defined.insert(y);
                !has_cell(y)
                    || adj_off(y).is_some_and(|off| {
                        cells.insert(off);
                        true
                    })
            })
        };
        for &boi in bops {
            let bo = &self.ops[boi as usize];
            if !note_outs(bo) {
                return None;
            }
            if bo.kind == op::IF && bo.n_regions == 2 && bo.n_out > 0 {
                for r in bo.first_region..bo.first_region + 2 {
                    if !self.regions[r as usize]
                        .1
                        .iter()
                        .all(|&roi| note_outs(&self.ops[roi as usize]))
                    {
                        return None;
                    }
                }
            }
        }
        for &boi in bops {
            let bo = &self.ops[boi as usize];
            if bo.kind == op::ADJ_ZERO {
                if bo.n_in != 1 || len(inp(bo, 0)) != 1 || !defined.contains(&inp(bo, 0)) {
                    return None;
                }
                cells.insert(adj_off(inp(bo, 0))?);
            }
        }
        p.cell_tiles = cells.iter().copied().collect();
        p.cell_tiles.sort_unstable();
        p.body_vals.insert(iv);
        p.affine_iv.insert(iv, (0, false));

        let (mut iv_na, mut seen_outer, mut work) = (false, false, 0usize);
        let mut sh_comp: HashMap<i64, Option<i64>> = HashMap::new();
        let mut idx_ranges: Vec<(i64, i64, Option<i64>)> = Vec::new();
        let mut checked_idx: Vec<(u32, i64)> = Vec::new();
        let is_rej = |r: u32| {
            let rops = &self.regions[r as usize].1;
            rops.iter()
                .any(|&i| self.ops[i as usize].kind == op::REJECT)
                && rops.iter().all(|&i| {
                    let ro = &self.ops[i as usize];
                    matches!(ro.kind, op::REJECT | op::CONST)
                        || (ro.kind == op::YIELD && ro.n_in == 0)
                })
        };
        let is_empty = |r: u32| {
            let rops = &self.regions[r as usize].1;
            rops.is_empty()
                || (rops.len() == 1
                    && self.ops[rops[0] as usize].kind == op::YIELD
                    && self.ops[rops[0] as usize].n_in == 0)
        };
        let check_pure = |r: u32, p: &mut BlockSimdPlan, iv_na: &mut bool| -> bool {
            let rops = &self.regions[r as usize].1;
            if rops.is_empty() || rops.len() > 32 {
                return false;
            }
            for (i, &roi) in rops.iter().enumerate() {
                let ro = &self.ops[roi as usize];
                *iv_na |= (0..ro.n_in as usize).any(|k| inp(ro, k) == iv);
                if ro.kind == op::YIELD {
                    return i + 1 == rops.len();
                }
                if ro.flags & OP_FLAG_MAY_THROW != 0 || ro.n_out != 1 {
                    return false;
                }
                let y = outp(ro, 0);
                if len(y) != 1 || !sc(ro, 0, ro.n_in as usize) {
                    return false;
                }
                let ok = match ro.kind {
                    op::CONST => {
                        p.body_vals.insert(y);
                        p.const_vals.insert(y, self.pool[ro.aux as usize]);
                        continue;
                    }
                    op::UNARY => IN_UN.contains(&ro.sub),
                    op::BINARY => IN_BIN.contains(&ro.sub),
                    op::TERNARY => ro.sub == ternary::FMA && (ro.aux & FMA_CONTRACTED) != 0,
                    op::CMP => ro.sub <= cmp::NE,
                    op::SELECT => true,
                    op::CAST => matches!(ro.sub, cast::TO_F64 | cast::TO_I1),
                    _ => false,
                };
                if !ok {
                    return false;
                }
                p.body_vals.insert(y);
                p.val_tiles.push(y);
            }
            false
        };

        for &boi in bops {
            let bo = &self.ops[boi as usize];
            let mut push_val = |p: &mut BlockSimdPlan, y: u32, w: usize| {
                p.body_vals.insert(y);
                p.val_tiles.push(y);
                work += w;
            };
            let mut note_iv = |from: usize, to: usize| {
                iv_na |= (from..to).any(|k| inp(bo, k) == iv);
            };
            match bo.kind {
                op::CONST if bo.n_out == 1 => {
                    let y = outp(bo, 0);
                    p.body_vals.insert(y);
                    p.const_vals.insert(y, self.pool[bo.aux as usize]);
                }
                op::YIELD if bo.n_in == 0 => {}
                op::UNARY if s1(bo, 1) && (bo.flags & OP_FLAG_MAY_THROW) == 0 => {
                    if !IN_UN.contains(&bo.sub)
                        && !block_callout::unary_for_block_ok(bo.sub, bo.aux)
                    {
                        return None;
                    }
                    p.has_block_callout |= block_callout::unary_fn_id(bo.sub).is_some();
                    note_iv(0, 1);
                    push_val(&mut p, outp(bo, 0), 1);
                }
                op::BINARY if s1(bo, 2) && (bo.flags & OP_FLAG_MAY_THROW) == 0 => {
                    let call = block_callout::binary_fn_id(bo.sub).is_some();
                    if !call && !IN_BIN.contains(&bo.sub) {
                        return None;
                    }
                    p.has_block_callout |= call;
                    let (a, b, y) = (inp(bo, 0), inp(bo, 1), outp(bo, 0));
                    let aff_c = |v: u32| p.const_vals.get(&v).and_then(|&c| exact_i32(c));
                    if bo.sub == bin::IADD {
                        if let (Some(&(off, _)), Some(ci)) = (p.affine_iv.get(&a), aff_c(b)) {
                            p.affine_iv.insert(y, (off.wrapping_add(ci), true));
                        } else if let (Some(ci), Some(&(off, _))) = (aff_c(a), p.affine_iv.get(&b))
                        {
                            p.affine_iv.insert(y, (ci.wrapping_add(off), true));
                        }
                    } else if bo.sub == bin::ISUB {
                        if let (Some(&(off, _)), Some(ci)) = (p.affine_iv.get(&a), aff_c(b)) {
                            p.affine_iv.insert(y, (off.wrapping_sub(ci), true));
                        }
                    }
                    note_iv(0, 2);
                    push_val(&mut p, y, 1);
                }
                op::TERNARY
                    if s1(bo, 3)
                        && bo.sub == ternary::FMA
                        && ((bo.aux & FMA_CONTRACTED) != 0 || bo.aux == 0) =>
                {
                    note_iv(0, 3);
                    push_val(&mut p, outp(bo, 0), 1);
                }
                op::CMP if s1(bo, 2) && bo.sub <= cmp::NE => {
                    note_iv(0, 2);
                    push_val(&mut p, outp(bo, 0), 1);
                }
                op::SELECT if s1(bo, 3) => {
                    note_iv(0, 3);
                    push_val(&mut p, outp(bo, 0), 1);
                }
                op::CAST
                    if s1(bo, 1) && matches!(bo.sub, cast::TO_F64 | cast::TO_I1 | cast::TO_I32) =>
                {
                    if bo.sub == cast::TO_I32 {
                        if seen_outer {
                            return None;
                        }
                        p.has_in_body_throw = true;
                        p.has_cast_to_i32 = true;
                    }
                    note_iv(0, 1);
                    push_val(&mut p, outp(bo, 0), 1);
                }
                op::EXTRACT if !seen_outer && bo.n_in == 2 && bo.n_out == 1 => {
                    let (base, idx, y) = (inp(bo, 0), inp(bo, 1), outp(bo, 0));
                    if p.body_vals.contains(&base) || len(idx) != 1 || len(base) > i32::MAX as i64 {
                        return None;
                    }
                    checked_idx.push((idx, len(base)));
                    if let Some(&(off, wr)) = p.affine_iv.get(&idx) {
                        p.contig_checks.push((base, off, wr));
                    } else {
                        p.has_indirect_extract = true;
                        iv_na |= idx == iv;
                    }
                    push_val(&mut p, y, 1);
                }
                op::CHECK_INDEX if !seen_outer && s1(bo, 1) => {
                    p.has_check_index = true;
                    note_iv(0, 1);
                    push_val(&mut p, outp(bo, 0), 0);
                }
                op::IF
                    if bo.n_in == 1
                        && bo.n_regions == 2
                        && (bo.law & IF_PUSH_BIT) == 0
                        && sc(bo, 0, 1) =>
                {
                    note_iv(0, 1);
                    let (rt, re) = (bo.first_region, bo.first_region + 1);
                    if bo.n_out == 0 {
                        if seen_outer {
                            return None;
                        }
                        if is_rej(rt) && is_empty(re) {
                            p.reject_ifs.insert(boi, true);
                        } else if is_empty(rt) && is_rej(re) {
                            p.reject_ifs.insert(boi, false);
                        } else {
                            return None;
                        }
                        p.has_in_body_throw = true;
                    } else if check_pure(rt, &mut p, &mut iv_na)
                        && check_pure(re, &mut p, &mut iv_na)
                    {
                        for k in 0..bo.n_out as usize {
                            push_val(&mut p, outp(bo, k), 0);
                        }
                        work += 1;
                    } else {
                        return None;
                    }
                }
                op::TARGET_ADD if bo.n_in == 1 && sc(bo, 0, 1) => {
                    note_iv(0, 1);
                    p.target_adds
                        .push((inp(bo, 0), (bo.flags & K_COMPENSATED) != 0));
                    work += 1;
                }
                op::ADJ_ZERO if bo.n_in == 1 => p.uses_adj = true,
                op::ADJ_READ
                    if bo.n_in == 1
                        && bo.n_out == 1
                        && adj_off(inp(bo, 0)).is_some_and(|off| cells.contains(&off)) =>
                {
                    push_val(&mut p, outp(bo, 0), 0);
                    p.uses_adj = true;
                }
                op::ADJ_ACCUM if (bo.flags & OP_FLAG_ADJ_OVERWRITE) == 0 => {
                    p.uses_adj = true;
                    work += 1;
                    let comp = (bo.flags & K_COMPENSATED) != 0;
                    let mut reg_dst = |dst: u32, occ: u8| -> bool {
                        let Some(off) = adj_off(dst) else {
                            return false;
                        };
                        if cells.contains(&off) {
                            return defined.contains(&dst);
                        }
                        if bo.sub == adj::ASSIGN || len(dst) != 1 {
                            return false;
                        }
                        if comp {
                            let coff = comp_off(dst);
                            if *sh_comp.entry(off).or_insert(coff) != coff {
                                return false;
                            }
                        }
                        p.shadow_writes.push(ShadowWrite {
                            op_idx: boi,
                            occ,
                            dst,
                            adj_off: off,
                            compensated: comp,
                        });
                        true
                    };
                    let ok = match bo.sub {
                        adj::WHOLE | adj::ASSIGN if bo.n_in == 2 && sc(bo, 1, 2) => {
                            note_iv(1, 2);
                            reg_dst(inp(bo, 0), 0)
                        }
                        adj::LP if bo.n_in == 1 => reg_dst(inp(bo, 0), 0),
                        adj::SELECT_ROUTE if bo.n_in == 3 && sc(bo, 1, 3) => {
                            note_iv(1, 3);
                            reg_dst(inp(bo, 0), 0)
                        }
                        adj::INDEX if bo.n_in == 3 && !comp => {
                            let (dst, val, idx) = (inp(bo, 0), inp(bo, 1), inp(bo, 2));
                            let doff = adj_off(dst)?;
                            if len(dst) <= 1
                                || len(dst) > i32::MAX as i64
                                || len(idx) != 1
                                || len(val) != 1
                            {
                                return None;
                            }
                            iv_na |= val == iv;
                            if let Some(&(off, wr)) = p.affine_iv.get(&idx) {
                                p.contig_checks.push((dst, off, wr));
                                idx_ranges.push((doff, len(dst), Some(off as i64)));
                            } else {
                                let proven = checked_idx
                                    .iter()
                                    .any(|&(v, bl)| v == idx && bl <= len(dst));
                                if seen_outer && !proven {
                                    return None;
                                }
                                if proven {
                                    p.proven_indirect_adj_idx.insert(boi);
                                }
                                iv_na |= idx == iv;
                                p.has_indirect_adj_index = true;
                                idx_ranges.push((doff, len(dst), None));
                            }
                            seen_outer = true;
                            p.has_adj_index = true;
                            true
                        }
                        adj::UNARY_RULE if bo.n_in >= 4 && sc(bo, 1, 4) => {
                            let uop = (bo.aux & 0xFFFF) as u16;
                            if !ADJ_UN_OK.contains(&uop) {
                                return None;
                            }
                            p.has_block_callout |=
                                block_callout::adj_unary_slope_fn_id(uop).is_some();
                            note_iv(1, 4);
                            reg_dst(inp(bo, 0), 0)
                        }
                        adj::BINARY_RULE if bo.n_in >= 6 && sc(bo, 2, 6) => {
                            if !ADJ_BIN_OK.contains(&((bo.aux & 0xFFFF) as u16)) {
                                return None;
                            }
                            note_iv(2, 6);
                            (0..2u8).all(|k| {
                                (bo.aux >> (16 + k)) & 1 == 0 || reg_dst(inp(bo, k as usize), k)
                            })
                        }
                        adj::TERNARY_RULE
                            if bo.n_in >= 8
                                && (bo.aux & 0xFFFF) as u16 == ternary::FMA
                                && sc(bo, 3, 8) =>
                        {
                            note_iv(3, 8);
                            (0..3u8).all(|k| {
                                (bo.aux >> (16 + k)) & 1 == 0 || reg_dst(inp(bo, k as usize), k)
                            })
                        }
                        _ => false,
                    };
                    if !ok {
                        return None;
                    }
                }
                _ => return None,
            }
        }
        if work == 0 {
            return None;
        }
        // Reject overlapping AdjAccum::Index ranges at distinct offsets.
        let overlaps = idx_ranges.iter().enumerate().any(|(ia, &(io, il, iaff))| {
            let ie = io + il;
            cells.iter().any(|&c| c >= io && c < ie)
                || p.shadow_writes
                    .iter()
                    .any(|sw| sw.adj_off >= io && sw.adj_off < ie)
                || idx_ranges[ia + 1..].iter().any(|&(jo, jl, jaff)| {
                    io < jo + jl
                        && jo < ie
                        && !matches!((iaff, jaff), (Some(a), Some(b)) if io + a == jo + b)
                })
        });
        if overlaps {
            return None;
        }
        if iv_na {
            p.val_tiles.push(iv);
        }
        let n_vals = p.val_tiles.iter().filter(|&&v| v != iv).count();
        let n_sh = p.shadow_writes.len();
        if (n_vals + 1 + p.cell_tiles.len() + n_sh + 2) * 512 > 512 * 1024 {
            return None;
        }
        Some(p)
    }
}

// ---- frame and callouts ----------------------------------------------------

#[repr(C)]
#[derive(Default)]
struct Frame {
    vals: usize,
    n_vals: i64,
    adj: usize,
    n_adj: i64,
    data: usize,
    pool: usize,
    tape_f64: usize,
    f64_top: i64,
    f64_cap: i64,
    f64_cursor: i64,
    tape_bits: usize,
    bit_top: i64,
    bit_cap: i64,
    bit_cursor: i64,
    tape_trips: usize,
    trip_top: i64,
    trip_cap: i64,
    trip_cursor: i64,
    ctxs: usize,
    n_ctxs: i64,
    fns: usize,
    site_fns: usize,
    eval_state: usize,
    lp: f64,
    lp_adj: f64,
    mode: i32,
    reverse_ready: u8,
    multi_sweep: u8,
    states: usize,
    module: usize,
    ctx_bound: u64,
    lp_comp: f64,
}

/// A frame and the buffers that it points to. `f` comes first so that a
/// callout can cast the frame pointer back to the whole struct.
#[repr(C)]
#[derive(Default)]
struct TestFrame {
    f: Frame,
    vals: Vec<f64>,
    adj: Vec<f64>,
    data: Vec<f64>,
    tape: Vec<f64>,
    ctxs: Vec<u64>,
    site_fns: Vec<usize>,
    states: Vec<usize>,
    grows: u32,
    errors: Vec<String>,
}

fn offsets() -> FrameOffsets {
    let o = |x: usize| x as u32;
    FrameOffsets {
        frame_size: o(std::mem::size_of::<Frame>()),
        vals: o(offset_of!(Frame, vals)),
        n_vals: o(offset_of!(Frame, n_vals)),
        adj: o(offset_of!(Frame, adj)),
        n_adj: o(offset_of!(Frame, n_adj)),
        data: o(offset_of!(Frame, data)),
        pool: o(offset_of!(Frame, pool)),
        tape_f64: o(offset_of!(Frame, tape_f64)),
        tape_f64_top: o(offset_of!(Frame, f64_top)),
        tape_f64_cap: o(offset_of!(Frame, f64_cap)),
        tape_f64_cursor: o(offset_of!(Frame, f64_cursor)),
        tape_bits: o(offset_of!(Frame, tape_bits)),
        tape_bit_top: o(offset_of!(Frame, bit_top)),
        tape_bit_cap: o(offset_of!(Frame, bit_cap)),
        tape_bit_cursor: o(offset_of!(Frame, bit_cursor)),
        tape_trips: o(offset_of!(Frame, tape_trips)),
        tape_trip_top: o(offset_of!(Frame, trip_top)),
        tape_trip_cap: o(offset_of!(Frame, trip_cap)),
        tape_trip_cursor: o(offset_of!(Frame, trip_cursor)),
        ctxs: o(offset_of!(Frame, ctxs)),
        n_ctxs: o(offset_of!(Frame, n_ctxs)),
        fns: o(offset_of!(Frame, fns)),
        site_fns: o(offset_of!(Frame, site_fns)),
        eval_state: o(offset_of!(Frame, eval_state)),
        lp: o(offset_of!(Frame, lp)),
        lp_adj: o(offset_of!(Frame, lp_adj)),
        mode: o(offset_of!(Frame, mode)),
        reverse_ready: o(offset_of!(Frame, reverse_ready)),
        multi_sweep: o(offset_of!(Frame, multi_sweep)),
        states: o(offset_of!(Frame, states)),
        module: o(offset_of!(Frame, module)),
        ctx_size: CTX_SIZE,
        ctx_in: 0,
        ctx_n_in: 96,
        ctx_out: 104,
        ctx_variant: 120,
        ctx_scratch: 128,
        ctx_idata: 136,
        ctx_n_idata: 144,
        ctx_udata: 152,
        ctx_eval_state: 160,
        ctx_state: CTX_STATE,
        ctx_out2: 168,
        ctx_in_adj: 184,
        ctx_out_adj: 280,
        ctx_out_adj_vec: 288,
        ctx_out2_adj: 304,
        ctx_unit_seed: 312,
        desc_size: 16,
        scratch_alignment: 8,
        ctx_bound: o(offset_of!(Frame, ctx_bound)),
        lp_comp: o(offset_of!(Frame, lp_comp)),
    }
}

// The test KernelCtx: the runtime's layout up to ctx_unit_seed, with
// `state` after it.
const CTX_SIZE: u32 = 336;
const CTX_STATE: u32 = 320;
const CTX_IN: usize = 0;
const CTX_N_IN: usize = 96;
const CTX_IN_ADJ: usize = 184;

fn tf(frame: *mut u8) -> &'static mut TestFrame {
    // SAFETY: every frame that these tests pass is a TestFrame.
    unsafe { &mut *(frame as *mut TestFrame) }
}

extern "C" fn cb_kernel(_: *mut u8, _: *mut u8, frame: *mut u8) -> i32 {
    tf(frame).errors.push("kernel".into());
    1
}
/// TapeArena::grow for the f64 stack.
extern "C" fn cb_grow(frame: *mut u8, which: i32, need: i64) -> i32 {
    let t = tf(frame);
    if which != 0 {
        t.errors.push("grow of another stack".into());
        return 1;
    }
    if need > t.f.f64_cap {
        let n = need.max(t.f.f64_cap * 2).max(64);
        t.tape.resize(n as usize, 0.0);
        t.f.tape_f64 = t.tape.as_mut_ptr() as usize;
        t.f.f64_cap = n;
        t.grows += 1;
    }
    0
}
extern "C" fn cb_msg(frame: *mut u8, p: *const u8, n: i64) -> i32 {
    // SAFETY: generated code passes its message buffer and length.
    let s = unsafe { std::slice::from_raw_parts(p, n as usize) };
    tf(frame)
        .errors
        .push(String::from_utf8_lossy(s).into_owned());
    1
}
extern "C" fn cb_div0(frame: *mut u8) -> i32 {
    tf(frame).errors.push("division by zero".into());
    1
}
extern "C" fn cb_index(frame: *mut u8, i: i64, n: i64) -> i32 {
    tf(frame).errors.push(format!("index {i} of {n}"));
    1
}
macro_rules! un_fn {
    ($name:ident, $f:expr) => {
        extern "C" fn $name(x: f64) -> f64 {
            let f: fn(f64) -> f64 = $f;
            f(x)
        }
    };
}
un_fn!(cb_exp, f64::exp);
un_fn!(cb_log, f64::ln);
un_fn!(cb_log1p, f64::ln_1p);
un_fn!(cb_expm1, f64::exp_m1);
un_fn!(cb_sin, f64::sin);
un_fn!(cb_cos, f64::cos);
un_fn!(cb_floor, f64::floor);
extern "C" fn cb_pow(x: f64, y: f64) -> f64 {
    x.powf(y)
}

fn callouts() -> Vec<usize> {
    type Un = extern "C" fn(f64) -> f64;
    let un = |f: Un| f as usize;
    let mut t = vec![un(cb_exp); fns::COUNT as usize];
    t[fns::CALL_KERNEL as usize] =
        cb_kernel as extern "C" fn(*mut u8, *mut u8, *mut u8) -> i32 as usize;
    t[fns::TAPE_GROW as usize] = cb_grow as extern "C" fn(*mut u8, i32, i64) -> i32 as usize;
    let msg = cb_msg as extern "C" fn(*mut u8, *const u8, i64) -> i32 as usize;
    t[fns::REJECT as usize] = msg;
    t[fns::DIV_ZERO as usize] = cb_div0 as extern "C" fn(*mut u8) -> i32 as usize;
    t[fns::INDEX_ERR as usize] = cb_index as extern "C" fn(*mut u8, i64, i64) -> i32 as usize;
    t[fns::LOG as usize] = un(cb_log);
    t[fns::LOG1P as usize] = un(cb_log1p);
    t[fns::EXPM1 as usize] = un(cb_expm1);
    t[fns::SIN as usize] = un(cb_sin);
    t[fns::COS as usize] = un(cb_cos);
    t[fns::POW as usize] = cb_pow as extern "C" fn(f64, f64) -> f64 as usize;
    for id in [fns::FLOOR, fns::CEIL, fns::TRUNC, fns::ROUND] {
        t[id as usize] = un(cb_floor);
    }
    t[fns::MESSAGE_SPEC as usize] = cb_message
        as extern "C" fn(*mut u8, i32, u32, u32, *const *const f64, *const i64) -> i32
        as usize;
    t[fns::CALL_KERNEL_DYN as usize] =
        cb_kernel_dyn as extern "C" fn(*mut u8, *mut u8, *mut u8, u32, i64) -> i32 as usize;
    t[fns::CHECK_INDEX as usize] =
        cb_check_index as extern "C" fn(*mut u8, f64, i64, u32) -> i32 as usize;
    t[fns::UNARY_VALUE as usize] =
        cb_unary_value as extern "C" fn(*mut u8, u32, f64, *mut f64) -> i32 as usize;
    t[fns::BINARY_VALUE as usize] =
        cb_binary_value as extern "C" fn(*mut u8, u32, f64, f64, *mut f64) -> i32 as usize;
    extern "C" fn cb_dot_value(a: *const f64, b: *const f64, n: i64, _var: i32) -> f64 {
        let mut s = 0.0;
        for k in 0..n as isize {
            s += unsafe { *a.offset(k) * *b.offset(k) };
        }
        s
    }
    extern "C" fn cb_dot_pullback(dst: *mut f64, other: *const f64, n: i64, seed: f64) {
        for k in 0..n as isize {
            unsafe { *dst.offset(k) += seed * *other.offset(k) };
        }
    }
    t[fns::DOT_VALUE as usize] =
        cb_dot_value as extern "C" fn(*const f64, *const f64, i64, i32) -> f64 as usize;
    t[fns::DOT_PULLBACK as usize] =
        cb_dot_pullback as extern "C" fn(*mut f64, *const f64, i64, f64) as usize;
    t[fns::BULK_ZERO as usize] = cb_bulk_zero as extern "C" fn(*mut f64, i64) as usize;
    t[fns::BULK_COPY as usize] = cb_bulk_copy as extern "C" fn(*mut f64, *const f64, i64) as usize;
    t[fns::BULK_FILL as usize] = cb_bulk_fill as extern "C" fn(*mut f64, f64, i64) as usize;
    t[fns::BULK_ADD_ADJ as usize] =
        cb_bulk_add_adj as extern "C" fn(*mut f64, *const f64, i64) as usize;
    type Index = extern "C" fn(*mut f64, *const f64, i64, *const f64, i64) -> i64;
    t[fns::BULK_GATHER as usize] = cb_bulk_gather as Index as usize;
    t[fns::BULK_SCATTER_ADD as usize] = cb_bulk_scatter_add as Index as usize;
    type BlockUnary = extern "C" fn(*const f64, *mut f64, i32);
    type BlockBinary = extern "C" fn(*const f64, *const f64, *mut f64, i32);
    t[fns::BLOCK_LOG as usize] = cb_block_log as BlockUnary as usize;
    t[fns::BLOCK_EXP as usize] = cb_block_exp as BlockUnary as usize;
    t[fns::BLOCK_LOG1P as usize] = cb_block_log1p as BlockUnary as usize;
    t[fns::BLOCK_POW as usize] = cb_block_pow as BlockBinary as usize;
    t[fns::BLOCK_LOG1M as usize] = cb_block_log1m as BlockUnary as usize;
    t[fns::BLOCK_LGAMMA as usize] = cb_block_lgamma as BlockUnary as usize;
    t[fns::BLOCK_DIGAMMA as usize] = cb_block_digamma as BlockUnary as usize;
    t[fns::BLOCK_ERFC as usize] = cb_block_erfc as BlockUnary as usize;
    t[fns::BLOCK_LOG1P_EXP as usize] = cb_block_log1p_exp as BlockUnary as usize;
    t[fns::BLOCK_INV_LOGIT as usize] = cb_block_inv_logit as BlockUnary as usize;
    t[fns::BLOCK_LBETA as usize] = cb_block_lbeta as BlockBinary as usize;
    t
}

extern "C" fn cb_block_log(inp: *const f64, out: *mut f64, nb: i32) {
    for i in 0..nb as usize {
        unsafe { *out.add(i) = (*inp.add(i)).ln() };
    }
}
extern "C" fn cb_block_exp(inp: *const f64, out: *mut f64, nb: i32) {
    for i in 0..nb as usize {
        unsafe { *out.add(i) = (*inp.add(i)).exp() };
    }
}
extern "C" fn cb_block_log1p(inp: *const f64, out: *mut f64, nb: i32) {
    for i in 0..nb as usize {
        unsafe { *out.add(i) = (*inp.add(i)).ln_1p() };
    }
}
extern "C" fn cb_block_pow(a: *const f64, b: *const f64, out: *mut f64, nb: i32) {
    for i in 0..nb as usize {
        unsafe { *out.add(i) = (*a.add(i)).powf(*b.add(i)) };
    }
}
extern "C" fn cb_block_log1m(inp: *const f64, out: *mut f64, nb: i32) {
    for i in 0..nb as usize {
        unsafe { *out.add(i) = (-(*inp.add(i))).ln_1p() };
    }
}
extern "C" fn cb_block_lgamma(inp: *const f64, out: *mut f64, nb: i32) {
    for i in 0..nb as usize {
        // Simple test stand-in (only used in Rust unit tests without Stan Math).
        let x = unsafe { *inp.add(i) };
        unsafe { *out.add(i) = (x - 0.5) * x.ln() - x };
    }
}
extern "C" fn cb_block_digamma(inp: *const f64, out: *mut f64, nb: i32) {
    for i in 0..nb as usize {
        // Simple test stand-in (only used in Rust unit tests without Stan Math).
        let x = unsafe { *inp.add(i) };
        unsafe { *out.add(i) = x.ln() - 0.5 / x };
    }
}
extern "C" fn cb_block_erfc(inp: *const f64, out: *mut f64, nb: i32) {
    for i in 0..nb as usize {
        let x = unsafe { *inp.add(i) };
        unsafe { *out.add(i) = (-x * x).exp() };
    }
}
extern "C" fn cb_block_log1p_exp(inp: *const f64, out: *mut f64, nb: i32) {
    for i in 0..nb as usize {
        let x = unsafe { *inp.add(i) };
        let y = if x > 0.0 {
            x + (-x).exp().ln_1p()
        } else {
            x.exp().ln_1p()
        };
        unsafe { *out.add(i) = y };
    }
}
extern "C" fn cb_block_inv_logit(inp: *const f64, out: *mut f64, nb: i32) {
    for i in 0..nb as usize {
        let x = unsafe { *inp.add(i) };
        let y = if x >= 0.0 {
            1.0 / (1.0 + (-x).exp())
        } else {
            let ex = x.exp();
            ex / (1.0 + ex)
        };
        unsafe { *out.add(i) = y };
    }
}
extern "C" fn cb_block_lbeta(a: *const f64, b: *const f64, out: *mut f64, nb: i32) {
    let lg = |x: f64| (x - 0.5) * x.ln() - x;
    for i in 0..nb as usize {
        unsafe {
            let av = *a.add(i);
            let bv = *b.add(i);
            *out.add(i) = lg(av) + lg(bv) - lg(av + bv);
        }
    }
}

/// `raw` as an index into `size` elements, as the interpreter accepts it.
fn bulk_index(raw: f64, size: i64) -> Option<usize> {
    (raw >= 0.0 && raw < size as f64 && raw == raw.trunc()).then_some(raw as usize)
}
extern "C" fn cb_bulk_gather(
    dst: *mut f64,
    src: *const f64,
    size: i64,
    idx: *const f64,
    n: i64,
) -> i64 {
    for k in 0..n as usize {
        // SAFETY: generated code passes n indices and outputs and size inputs.
        let Some(i) = bulk_index(unsafe { *idx.add(k) }, size) else {
            return k as i64;
        };
        unsafe { *dst.add(k) = *src.add(i) };
    }
    n
}
extern "C" fn cb_bulk_scatter_add(
    dst: *mut f64,
    src: *const f64,
    size: i64,
    idx: *const f64,
    n: i64,
) -> i64 {
    for k in 0..n as usize {
        // SAFETY: generated code passes n indices and sources and size cells.
        let Some(i) = bulk_index(unsafe { *idx.add(k) }, size) else {
            return k as i64;
        };
        unsafe { *dst.add(i) += *src.add(k) };
    }
    n
}

// Bulk callouts, as the runtime's.
extern "C" fn cb_bulk_zero(dst: *mut f64, n: i64) {
    // SAFETY: generated code passes n elements at dst.
    unsafe { std::slice::from_raw_parts_mut(dst, n as usize) }.fill(0.0);
}
extern "C" fn cb_bulk_copy(dst: *mut f64, src: *const f64, n: i64) {
    // SAFETY: generated code passes n elements at each, not overlapping.
    unsafe { std::ptr::copy_nonoverlapping(src, dst, n as usize) };
}
extern "C" fn cb_bulk_fill(dst: *mut f64, val: f64, n: i64) {
    // SAFETY: generated code passes n elements at dst.
    unsafe { std::slice::from_raw_parts_mut(dst, n as usize) }.fill(val);
}
extern "C" fn cb_bulk_add_adj(dst: *mut f64, src: *const f64, n: i64) {
    // SAFETY: generated code passes n elements at each, not overlapping.
    let (d, s) = unsafe {
        (
            std::slice::from_raw_parts_mut(dst, n as usize),
            std::slice::from_raw_parts(src, n as usize),
        )
    };
    for (a, b) in d.iter_mut().zip(s) {
        *a += *b;
    }
}

// ABI 2 callouts. Each records its arguments; the value callouts compute a
// recognizable result, and fail (status 1) for a negative input.

extern "C" fn cb_message(
    frame: *mut u8,
    kind: i32,
    message: u32,
    n: u32,
    values: *const *const f64,
    lens: *const i64,
) -> i32 {
    let mut text = format!("message kind={kind} id={message}");
    for k in 0..n as usize {
        // SAFETY: generated code passes n pointers and n lengths.
        let (p, len) = unsafe { (*values.add(k), *lens.add(k)) };
        let xs = unsafe { std::slice::from_raw_parts(p, len as usize) };
        text += &format!(" {xs:?}");
    }
    tf(frame).errors.push(text);
    (kind != 0) as i32
}
extern "C" fn cb_kernel_dyn(ctx: *mut u8, _: *mut u8, frame: *mut u8, dyn_: u32, cap: i64) -> i32 {
    // SAFETY: ctx is the site's context in the test frame.
    let n_in = unsafe { *(ctx.add(CTX_N_IN) as *const i32) };
    tf(frame)
        .errors
        .push(format!("kernel_dyn dyn={dyn_:#x} cap={cap} n_in={n_in}"));
    0
}
extern "C" fn cb_check_index(frame: *mut u8, raw: f64, size: i64, sub: u32) -> i32 {
    tf(frame)
        .errors
        .push(format!("check_index raw={raw} size={size} sub={sub}"));
    1
}
extern "C" fn cb_unary_value(frame: *mut u8, op: u32, x: f64, y: *mut f64) -> i32 {
    tf(frame).errors.push(format!("unary {op:#x} {x}"));
    if x < 0.0 {
        return 1;
    }
    // SAFETY: y is the generated code's result slot.
    unsafe { *y = x + (op >> 16) as f64 };
    0
}
extern "C" fn cb_binary_value(frame: *mut u8, op: u32, a: f64, b: f64, y: *mut f64) -> i32 {
    tf(frame).errors.push(format!("binary {op} {a} {b}"));
    unsafe { *y = a * 10.0 + b };
    0
}

struct Jit {
    exec: *mut Exec,
}

impl Drop for Jit {
    fn drop(&mut self) {
        unsafe { crate::stanli_jit_exec_free(self.exec) };
    }
}

fn jit(slr: &[u8], level: u32) -> Jit {
    let opt = Options {
        abi_version: ABI_VERSION,
        flags: crate::FLAG_VERIFY_IR,
        opt_level: level,
        reserved: 0,
    };
    let mut code: Code = crate::empty_code();
    let mut err = [0u8; 512];
    let rc = unsafe {
        crate::stanli_jit_compile(
            slr.as_ptr(),
            slr.len(),
            &opt,
            &mut code,
            err.as_mut_ptr() as *mut std::ffi::c_char,
            err.len(),
        )
    };
    assert_eq!(rc, 0, "compile: {}", String::from_utf8_lossy(&err));
    let mut exec = std::ptr::null_mut();
    let rc = unsafe { crate::stanli_jit_exec_install(&code, &mut exec, std::ptr::null_mut(), 0) };
    unsafe { crate::stanli_jit_code_free(&mut code) };
    assert_eq!(rc, 0, "install");
    Jit { exec }
}

impl TestFrame {
    fn new(b: &Builder, n_adj: i64, data: Vec<f64>, fns_table: &[usize]) -> Box<TestFrame> {
        let mut t = Box::new(TestFrame {
            vals: vec![0.0; b.n_vals as usize],
            adj: vec![0.0; n_adj.max(1) as usize],
            data,
            ..Default::default()
        });
        t.f.vals = t.vals.as_mut_ptr() as usize;
        t.f.n_vals = b.n_vals;
        t.f.adj = t.adj.as_mut_ptr() as usize;
        t.f.n_adj = n_adj;
        t.f.data = t.data.as_ptr() as usize;
        t.f.pool = b.pool.as_ptr() as usize;
        t.f.fns = fns_table.as_ptr() as usize;
        // The per-site contexts, then one per kernel-call op.
        let n_sites = b.sites.len();
        let n_ctxs = n_sites + b.kernel_ops();
        t.ctxs = vec![0; n_ctxs * CTX_SIZE as usize / 8];
        t.site_fns = vec![0; 2 * n_sites];
        t.states = (0..n_sites).map(|k| 0x1000 + 8 * k).collect();
        t.f.ctxs = t.ctxs.as_mut_ptr() as usize;
        t.f.n_ctxs = n_ctxs as i64;
        t.f.site_fns = t.site_fns.as_ptr() as usize;
        t.f.states = t.states.as_ptr() as usize;
        t
    }
    /// Field `at` (bytes) of site `k`'s context.
    fn ctx_u64(&self, k: usize, at: usize) -> u64 {
        self.ctxs[(k * CTX_SIZE as usize + at) / 8]
    }
    fn run(&mut self, j: &Jit, entry: u32) -> i32 {
        unsafe { crate::stanli_jit_exec_run(j.exec, entry, self as *mut TestFrame as *mut u8) }
    }
    /// Everything that the generated code may change, as bits.
    fn state(&self) -> (Vec<u64>, Vec<u64>, u64, Vec<u64>, i64, Vec<String>) {
        let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<u64>>();
        (
            bits(&self.vals),
            bits(&self.adj),
            self.f.lp.to_bits(),
            bits(&self.tape[..self.f.f64_top.max(0) as usize]),
            self.f.f64_top,
            self.errors.clone(),
        )
    }
}

/// Runs `entries` in order at opt levels 0 and 2 on fresh frames that
/// `setup` prepares, and requires the same frames and return codes.
fn same_at_levels(
    b: &Builder,
    n_adj: i64,
    data: &[f64],
    setup: &dyn Fn(&mut TestFrame),
    entries: &[u32],
) -> Vec<i32> {
    let off = offsets();
    let slr = b.serialize(&off);
    let table = callouts();
    let mut results = Vec::new();
    for level in [0, 2] {
        let j = jit(&slr, level);
        let mut t = TestFrame::new(b, n_adj, data.to_vec(), &table);
        setup(&mut t);
        let rcs: Vec<i32> = entries.iter().map(|&e| t.run(&j, e)).collect();
        results.push((rcs, t.state(), t.grows));
    }
    let (r0, s0, g0) = &results[0];
    let (r2, s2, g2) = &results[1];
    assert_eq!(r0, r2, "return codes differ");
    assert_eq!(s0.5, s2.5, "errors differ");
    if r0.iter().any(|&rc| rc != 0) {
        // A failed call leaves promoted slots as they were (see `Promo`);
        // its values are not used.
        return r0.clone();
    }
    assert_eq!(s0.4, s2.4, "tape tops differ");
    assert_eq!(g0, g2, "tape grows differ");
    assert!(s0.0 == s2.0, "vals differ: {:?}", diffs(&s0.0, &s2.0));
    assert!(s0.1 == s2.1, "adj differ: {:?}", diffs(&s0.1, &s2.1));
    assert_eq!(s0.2, s2.2, "lp differs");
    assert!(s0.3 == s2.3, "tape differs");
    r0.clone()
}

/// The slots where `a` and `b` differ, with both values.
fn diffs(a: &[u64], b: &[u64]) -> Vec<(usize, f64, f64)> {
    (0..a.len().min(b.len()))
        .filter(|&k| a[k] != b[k])
        .map(|k| (k, f64::from_bits(a[k]), f64::from_bits(b[k])))
        .collect()
}

// ---- modules ---------------------------------------------------------------

/// A Bernoulli-logit GLM with one group effect, as in the C++ benchmark:
/// Fwd pushes eta[n] and selects between two libm chains; Bwd pops them and
/// reads constants that Fwd defined. Returns the module, the Bwd adjoint
/// count and the data length.
fn glm(n: i32, k: i32, g: i32) -> (Builder, i64, usize) {
    let mut b = Builder::new();
    let fwd = b.begin_function();
    let alpha = b.scalar();
    let beta = b.vec(k);
    let r = b.vec(g);
    let x = b.arg(n * k, 0);
    let z = b.arg(n, (n * k) as u32);
    let y = b.arg(n, (n * k + n) as u32);
    let jj = b.arg(n, (n * k + 2 * n) as u32);
    let zero = b.konst(0.0);
    let nm1 = b.konst((n - 1) as f64);
    let km1 = b.konst((k - 1) as f64);
    let kc = b.konst(k as f64);
    let fz = b.konst(0.0);
    let lp = b.for_loop(zero, nm1, &[fz], |b, nv, c| {
        let base = b.binary(B_IMUL, nv, kc);
        let e = b.for_loop(zero, km1, &[alpha], |b, kv, ce| {
            let i = b.binary(B_IADD, base, kv);
            let xi = b.extract(x, i);
            let bk = b.extract(beta, kv);
            let m = b.binary(B_MUL, xi, bk);
            vec![b.binary(B_ADD, ce[0], m)]
        })[0];
        let jn = b.extract(jj, nv);
        let rj = b.extract(r, jn);
        let zn = b.extract(z, nv);
        let rz = b.binary(B_MUL, rj, zn);
        let e2 = b.binary(B_ADD, e, rz);
        b.push(e2);
        let yn = b.extract(y, nv);
        let ye = b.binary(B_MUL, yn, e2);
        let z0 = b.konst(0.0);
        let pos = b.cmp(C_GT, e2, z0);
        let ne = b.unary(U_NEG, e2);
        let ex = b.unary(U_EXP, ne);
        let l1 = b.unary(U_LOG1P, ex);
        let hi = b.binary(B_ADD, e2, l1);
        let ex2 = b.unary(U_EXP, e2);
        let lo = b.unary(U_LOG1P, ex2);
        let sel = b.select(pos, hi, lo);
        let d = b.binary(B_SUB, ye, sel);
        vec![b.binary(B_ADD, c[0], d)]
    })[0];
    b.target_add(lp);

    let bwd = b.begin_function();
    let one = b.konst(1.0);
    b.for_loop(zero, nm1, &[], |b, mi, _| {
        let nv = b.binary(B_ISUB, nm1, mi);
        let e = b.pop();
        let ne = b.unary(U_NEG, e);
        let ex = b.unary(U_EXP, ne);
        let den = b.binary(B_ADD, one, ex);
        let il = b.unary(U_INV, den);
        let yn = b.extract(y, nv);
        let gr = b.binary(B_SUB, yn, il);
        b.adj(A_WHOLE, &[alpha, gr]);
        let base = b.binary(B_IMUL, nv, kc);
        b.for_loop(zero, km1, &[], |b, kv, _| {
            let i = b.binary(B_IADD, base, kv);
            let xi = b.extract(x, i);
            let v = b.binary(B_MUL, gr, xi);
            b.adj(A_INDEX, &[beta, v, kv]);
            vec![]
        });
        let zn = b.extract(z, nv);
        let v = b.binary(B_MUL, gr, zn);
        let jn = b.extract(jj, nv);
        b.adj(A_INDEX, &[r, v, jn]);
        vec![]
    });
    b.cells(bwd, &[alpha, beta, r]);
    b.entries[0] = fwd;
    b.entries[1] = bwd;
    let n_adj = b.functions[bwd as usize].n_adj;
    let _ = (alpha, beta, r);
    (b, n_adj, (n * k + 3 * n) as usize)
}

/// Deterministic pseudo-random doubles in [-1, 1).
fn noise(seed: u64, n: usize) -> Vec<f64> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 11) as f64 / (1u64 << 52) as f64 - 1.0
        })
        .collect()
}

fn glm_data(n: i32, k: i32, g: i32, seed: u64, scale: f64) -> Vec<f64> {
    let (n, k) = (n as usize, k as usize);
    let mut d = noise(seed, n * k + n);
    for x in d.iter_mut() {
        *x *= scale;
    }
    let ys = noise(seed + 1, n);
    d.extend(ys.iter().map(|&u| if u > 0.0 { 1.0 } else { 0.0 }));
    let js = noise(seed + 2, n);
    d.extend(
        js.iter()
            .map(|&u| ((u + 1.0) * 0.5 * g as f64).floor().min(g as f64 - 1.0)),
    );
    d
}

/// Sets the GLM's parameters (values 0, 1..=k, k+1..=k+g of `vals`).
fn glm_params(t: &mut TestFrame, k: i32, g: i32, seed: u64) {
    let p = noise(seed, (1 + k + g) as usize);
    t.vals[..p.len()].copy_from_slice(&p);
}

#[test]
fn glm_fwd_bwd_match_across_levels() {
    for &(n, seed, scale) in &[
        (1, 1, 1.0),
        (2, 2, 1.0),
        (3, 3, 4.0),
        (17, 4, 3.0),
        (64, 5, 8.0),
        (200, 6, 0.5),
    ] {
        let (k, g) = (5, 7);
        let (b, n_adj, _) = glm(n, k, g);
        let data = glm_data(n, k, g, seed, scale);
        let rcs = same_at_levels(
            &b,
            n_adj,
            &data,
            &|t| glm_params(t, k, g, seed + 9),
            &[0, 1],
        );
        assert_eq!(rcs, vec![0, 0]);
    }
}

#[test]
fn glm_bwd_without_fwd_constants() {
    // Bwd alone, after something overwrote the constants that Fwd defines:
    // the loop copy that assumes them must not run.
    let (n, k, g) = (6, 5, 4);
    let (b, n_adj, _) = glm(n, k, g);
    let data = glm_data(n, k, g, 11, 2.0);
    // Value ids of the Const ops zero, nm1, km1 and kc follow the four
    // data args (alpha, beta, r, x, z, y, jj are values 0..=6).
    let slot = |v: usize| b.types[v].2 as usize;
    for (zero, nm1, km1, kc) in [
        (0.0, 5.0, 4.0, 5.0),
        (0.0, 3.0, 2.0, 5.0),
        (1.0, 5.0, 4.0, 4.0),
    ] {
        let setup = |t: &mut TestFrame| {
            glm_params(t, k, g, 3);
            // A tape of n values, as Fwd would have left it.
            let e = noise(5, n as usize);
            cb_grow(t as *mut TestFrame as *mut u8, 0, n as i64);
            t.tape[..n as usize].copy_from_slice(&e);
            t.f.f64_top = n as i64;
            t.data = data.clone();
            t.f.data = t.data.as_ptr() as usize;
            for (v, x) in [(7, zero), (8, nm1), (9, km1), (10, kc)] {
                t.vals[slot(v)] = x;
            }
            // The data args, as Fwd's Arg ops copy them.
            for v in 3..=6 {
                let (_, len, at) = b.types[v];
                let from = [
                    0,
                    (n * k) as usize,
                    (n * k + n) as usize,
                    (n * k + 2 * n) as usize,
                ][v - 3];
                t.vals[at as usize..at as usize + len as usize]
                    .copy_from_slice(&data[from..from + len as usize]);
            }
        };
        same_at_levels(&b, n_adj, &data, &setup, &[1]);
    }
}

/// A loop whose If writes a slot in some iterations only, a lazy Select
/// whose last iteration takes either arm, and an index computed from the
/// induction variable that goes out of range when `hi` is too large.
fn branchy(hi: f64, last_pos: bool) -> (Builder, Vec<f64>) {
    let mut b = Builder::new();
    let fwd = b.begin_function();
    let n = 9;
    let x = b.arg(n, 0);
    let lo = b.konst(0.0);
    let hi = b.konst(hi);
    let two = b.konst(2.0);
    let z = b.konst(0.0);
    let one = b.konst(1.0);
    let out = b.for_loop(lo, hi, &[z, z], |b, iv, c| {
        let xi = b.extract(x, iv);
        let pos = b.cmp(C_GT, xi, z);
        // Written only when x[i] > 0.
        let w = b.if_else(
            pos,
            1,
            |b| {
                let e = b.unary(U_EXP, xi);
                vec![b.binary(B_MUL, e, two)]
            },
            |b| vec![b.binary(B_ADD, c[1], one)],
        )[0];
        let ne = b.unary(U_NEG, xi);
        let a1 = b.unary(U_EXP, ne);
        let a = b.unary(U_LOG1P, a1);
        let b1 = b.unary(U_EXP, xi);
        let bb = b.unary(U_LOG1P, b1);
        let s = b.select(pos, a, bb);
        b.push(s);
        let acc = b.binary(B_ADD, c[0], s);
        vec![acc, w]
    });
    let t = b.binary(B_ADD, out[0], out[1]);
    b.target_add(t);
    b.entries[0] = fwd;
    let mut data = noise(21, n as usize);
    data[n as usize - 1] = if last_pos { 0.5 } else { -0.5 };
    data[4] = -0.0;
    (b, data)
}

/// An If, an And and a Select in a comparison's block test the
/// comparison's condition, not a second comparison of its 1.0/0.0 double
/// with 0.0 (`bool_f64`); NaN, signed zeros and infinities take the same
/// arms as in the interpreter.
#[test]
fn branches_test_comparisons_directly() {
    let xs = [
        f64::NAN,
        -0.0,
        0.0,
        0.5,
        1.0,
        1.5,
        -2.0,
        f64::INFINITY,
        f64::NEG_INFINITY,
    ];
    let mut b = Builder::new();
    let fwd = b.begin_function();
    let n = xs.len() as i32;
    let x = b.arg(n, 0);
    let lo = b.konst(0.0);
    let hi = b.konst((xs.len() - 1) as f64);
    let z = b.konst(0.0);
    let one = b.konst(1.0);
    let three = b.konst(3.0);
    let four = b.konst(4.0);
    let out = b.for_loop(lo, hi, &[z], |b, iv, c| {
        let xi = b.extract(x, iv);
        let pos = b.cmp(cmp::GT, xi, z);
        let le1 = b.cmp(cmp::LE, xi, one);
        let both = b.binary(bin::AND, pos, le1);
        let other = b.select(pos, three, four);
        let v = b.if_else(both, 1, |b| vec![b.binary(B_ADD, xi, xi)], |_| vec![other])[0];
        vec![b.binary(B_ADD, c[0], v)]
    });
    b.target_add(out[0]);
    b.entries[0] = fwd;
    let m = crate::slr1::decode(&b.serialize(&offsets())).unwrap();
    let clif = crate::lower::function_clif(&m, fwd, 2).unwrap();
    // The two comparisons, and no test of a comparison's double against 0.0.
    assert_eq!(clif.matches("fcmp").count(), 2, "{clif}");
    assert_eq!(clif.matches("fcmp ne").count(), 0, "{clif}");
    let want: f64 = xs
        .iter()
        .map(|&x| match (x > 0.0, x <= 1.0) {
            (true, true) => x + x,
            (true, false) => 3.0,
            _ => 4.0,
        })
        .sum();
    same_at_levels(&b, 0, &xs, &|_| {}, &[0]);
    let (rc, t) = run_once(&b, &xs, &|_| {});
    assert_eq!(rc, 0);
    assert_eq!(t.f.lp, want);
}

#[test]
fn branches_and_lazy_selects_match_across_levels() {
    for hi in [-1.0, 0.0, 1.0, 2.0, 4.0, 7.0, 8.0] {
        for last_pos in [false, true] {
            let (b, data) = branchy(hi, last_pos);
            let rcs = same_at_levels(&b, 0, &data, &|_| {}, &[0]);
            assert_eq!(rcs, vec![0]);
        }
    }
    // x has 9 elements: i = 9 is out of range in both.
    let (b, data) = branchy(9.0, true);
    let rcs = same_at_levels(&b, 0, &data, &|_| {}, &[0]);
    assert_eq!(rcs, vec![1]);
}

/// A lazy Select candidate inside an If arm, which the last iteration may
/// skip: the arm's chains must hold the values of the last iteration that
/// ran it.
#[test]
fn select_in_a_branch_matches_across_levels() {
    for last_taken in [false, true] {
        let mut b = Builder::new();
        let fwd = b.begin_function();
        let n = 12;
        let x = b.arg(n, 0);
        let lo = b.konst(0.0);
        let hi = b.konst((n - 1) as f64);
        let z = b.konst(0.0);
        let half = b.konst(0.5);
        let out = b.for_loop(lo, hi, &[z], |b, iv, c| {
            let xi = b.extract(x, iv);
            let big = b.cmp(C_GT, xi, half);
            let v = b.if_else(
                big,
                1,
                |b| {
                    let pos = b.cmp(C_GT, xi, z);
                    let ne = b.unary(U_NEG, xi);
                    let a1 = b.unary(U_EXP, ne);
                    let a = b.unary(U_LOG1P, a1);
                    let b1 = b.unary(U_EXP, xi);
                    let bb = b.unary(U_LOG1P, b1);
                    vec![b.select(pos, a, bb)]
                },
                |b| vec![b.binary(B_MUL, xi, half)],
            )[0];
            vec![b.binary(B_ADD, c[0], v)]
        });
        b.target_add(out[0]);
        b.entries[0] = fwd;
        let mut data = noise(31, n as usize);
        data[3] = 0.9;
        data[n as usize - 1] = if last_taken { 0.75 } else { 0.25 };
        let rcs = same_at_levels(&b, 0, &data, &|_| {}, &[0]);
        assert_eq!(rcs, vec![0]);
    }
}

/// Long and short copies of data into values.
#[test]
fn copies_match_across_levels() {
    for n in [1, 4, 5, 15, 16, 17, 31, 100] {
        let mut b = Builder::new();
        let fwd = b.begin_function();
        let x = b.arg(n, 3);
        let i = b.konst((n - 1) as f64);
        let last = b.extract(x, i);
        b.target_add(last);
        b.entries[0] = fwd;
        let data = noise(n as u64, n as usize + 3);
        let rcs = same_at_levels(&b, 0, &data, &|_| {}, &[0]);
        assert_eq!(rcs, vec![0]);
    }
}

/// Long gathers, scatter-adds and broadcasts (the bulk callouts) give the
/// interpreter's element-by-element results, and a bad index stops them
/// with its error after the elements before it.
#[test]
fn bulk_index_ops_match_the_interpreter() {
    const SIZE: i32 = 40;
    const N: i32 = 20;
    // x | base | idx
    let build = || {
        let mut b = Builder::new();
        let fwd = b.begin_function();
        let x = b.arg(SIZE, 0);
        let base = b.arg(SIZE, SIZE as u32);
        let idx = b.arg(N, 2 * SIZE as u32);
        let y = b.vec(N);
        b.emit(op::GATHER, 0, 0, &[x, idx], &[y], 0, 0, 0);
        let z = b.vec(SIZE);
        b.emit(op::SCATTER_ADD, 0, 0, &[base, idx, y], &[z], 0, 0, 0);
        let c = b.konst(-0.0);
        let w = b.vec(N);
        b.emit(op::BROADCAST, 0, 0, &[c], &[w], 0, 0, 0);
        let one = b.konst(1.0);
        b.target_add(one);
        b.entries[0] = fwd;
        (b, y, z, w)
    };
    let x = noise(7, SIZE as usize);
    let base = noise(8, SIZE as usize);
    // Repeated indices add in order.
    let good: Vec<f64> = (0..N).map(|k| ((k * 7 + 3) % SIZE) as f64).collect();
    let mut idx = good.clone();
    idx[3] = idx[11];
    let data = [x.clone(), base.clone(), idx.clone()].concat();
    let (b, y, z, w) = build();
    let (rc, t) = run_once(&b, &data, &|_| {});
    assert_eq!(rc, 0);
    let at = |v: u32, k: usize| t.vals[b.types[v as usize].2 as usize + k];
    let mut want_z = base.clone();
    for (k, &raw) in idx.iter().enumerate() {
        let i = raw as usize;
        assert_eq!(at(y, k).to_bits(), x[i].to_bits());
        want_z[i] += x[i];
        assert_eq!(at(w, k).to_bits(), (-0.0f64).to_bits());
    }
    for (k, want) in want_z.iter().enumerate() {
        assert_eq!(at(z, k).to_bits(), want.to_bits());
    }

    for (bad, err) in [
        (SIZE as f64, format!("index {SIZE} of {SIZE}")),
        (-1.0, format!("index -1 of {SIZE}")),
        (2.5, "StanLIR: index is not an integer".to_string()),
        (f64::NAN, "StanLIR: index is not an integer".to_string()),
    ] {
        let mut idx = good.clone();
        idx[9] = bad;
        let data = [x.clone(), base.clone(), idx].concat();
        let (b, y, _, _) = build();
        let (rc, t) = run_once(&b, &data, &|_| {});
        assert_eq!(rc, 1, "{bad}");
        assert_eq!(t.errors, vec![err], "{bad}");
        assert_eq!(t.f.lp, 0.0);
        let off = b.types[y as usize].2 as usize;
        for k in 0..9 {
            assert_eq!(t.vals[off + k].to_bits(), x[good[k] as usize].to_bits());
        }
        assert_eq!(
            t.vals[off + 9],
            0.0,
            "{bad}: nothing at or after the bad index"
        );
    }
}

// ---- ABI 2 -----------------------------------------------------------------

/// The field names of a C struct or enum in `text`, in order.
fn c_names(text: &str, start: &str, end: &str, prefix: &str) -> Vec<String> {
    let at = text.find(start).expect("declaration") + start.len();
    let body = &text[at..at + text[at..].find(end).expect("end")];
    body.lines()
        .map(|l| l.split("/*").next().unwrap().trim())
        .filter_map(|l| {
            let l = l.strip_prefix(prefix)?;
            let name: String = l
                .chars()
                .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                .collect();
            (!name.is_empty()).then_some(name)
        })
        .collect()
}

/// FrameOffsets and `fns` follow the header's field and callout order word
/// for word.
#[test]
fn abi_matches_the_header() {
    let ours = std::str::from_utf8(crate::header::HEADER).unwrap();

    let fields = c_names(
        ours,
        "typedef struct stanli_jit_frame_offsets {",
        "} stanli_jit_frame_offsets;",
        "uint32_t ",
    );
    assert_eq!(fields.len(), FRAME_OFFSET_WORDS);
    // Every Rust field sits at its header word.
    let rust: [(&str, usize); FRAME_OFFSET_WORDS] = [
        ("frame_size", offset_of!(FrameOffsets, frame_size)),
        ("vals", offset_of!(FrameOffsets, vals)),
        ("n_vals", offset_of!(FrameOffsets, n_vals)),
        ("adj", offset_of!(FrameOffsets, adj)),
        ("n_adj", offset_of!(FrameOffsets, n_adj)),
        ("data", offset_of!(FrameOffsets, data)),
        ("pool", offset_of!(FrameOffsets, pool)),
        ("tape_f64", offset_of!(FrameOffsets, tape_f64)),
        ("tape_f64_top", offset_of!(FrameOffsets, tape_f64_top)),
        ("tape_f64_cap", offset_of!(FrameOffsets, tape_f64_cap)),
        ("tape_f64_cursor", offset_of!(FrameOffsets, tape_f64_cursor)),
        ("tape_bits", offset_of!(FrameOffsets, tape_bits)),
        ("tape_bit_top", offset_of!(FrameOffsets, tape_bit_top)),
        ("tape_bit_cap", offset_of!(FrameOffsets, tape_bit_cap)),
        ("tape_bit_cursor", offset_of!(FrameOffsets, tape_bit_cursor)),
        ("tape_trips", offset_of!(FrameOffsets, tape_trips)),
        ("tape_trip_top", offset_of!(FrameOffsets, tape_trip_top)),
        ("tape_trip_cap", offset_of!(FrameOffsets, tape_trip_cap)),
        (
            "tape_trip_cursor",
            offset_of!(FrameOffsets, tape_trip_cursor),
        ),
        ("ctxs", offset_of!(FrameOffsets, ctxs)),
        ("n_ctxs", offset_of!(FrameOffsets, n_ctxs)),
        ("fns", offset_of!(FrameOffsets, fns)),
        ("site_fns", offset_of!(FrameOffsets, site_fns)),
        ("eval_state", offset_of!(FrameOffsets, eval_state)),
        ("lp", offset_of!(FrameOffsets, lp)),
        ("lp_adj", offset_of!(FrameOffsets, lp_adj)),
        ("mode", offset_of!(FrameOffsets, mode)),
        ("reverse_ready", offset_of!(FrameOffsets, reverse_ready)),
        ("multi_sweep", offset_of!(FrameOffsets, multi_sweep)),
        ("states", offset_of!(FrameOffsets, states)),
        ("module", offset_of!(FrameOffsets, module)),
        ("ctx_size", offset_of!(FrameOffsets, ctx_size)),
        ("ctx_in", offset_of!(FrameOffsets, ctx_in)),
        ("ctx_n_in", offset_of!(FrameOffsets, ctx_n_in)),
        ("ctx_out", offset_of!(FrameOffsets, ctx_out)),
        ("ctx_variant", offset_of!(FrameOffsets, ctx_variant)),
        ("ctx_scratch", offset_of!(FrameOffsets, ctx_scratch)),
        ("ctx_idata", offset_of!(FrameOffsets, ctx_idata)),
        ("ctx_n_idata", offset_of!(FrameOffsets, ctx_n_idata)),
        ("ctx_udata", offset_of!(FrameOffsets, ctx_udata)),
        ("ctx_eval_state", offset_of!(FrameOffsets, ctx_eval_state)),
        ("ctx_state", offset_of!(FrameOffsets, ctx_state)),
        ("ctx_out2", offset_of!(FrameOffsets, ctx_out2)),
        ("ctx_in_adj", offset_of!(FrameOffsets, ctx_in_adj)),
        ("ctx_out_adj", offset_of!(FrameOffsets, ctx_out_adj)),
        ("ctx_out_adj_vec", offset_of!(FrameOffsets, ctx_out_adj_vec)),
        ("ctx_out2_adj", offset_of!(FrameOffsets, ctx_out2_adj)),
        ("ctx_unit_seed", offset_of!(FrameOffsets, ctx_unit_seed)),
        ("desc_size", offset_of!(FrameOffsets, desc_size)),
        (
            "scratch_alignment",
            offset_of!(FrameOffsets, scratch_alignment),
        ),
        ("ctx_bound", offset_of!(FrameOffsets, ctx_bound)),
        ("lp_comp", offset_of!(FrameOffsets, lp_comp)),
    ];
    for (k, (name, at)) in rust.iter().enumerate() {
        assert_eq!(fields[k], *name, "header word {k}");
        assert_eq!(*at, 4 * k, "FrameOffsets::{name} is not at word {k}");
    }

    let ids = c_names(
        ours,
        "typedef enum stanli_jit_fn_id {",
        "} stanli_jit_fn_id;",
        "STANLI_JIT_FN_",
    );
    let want: [(&str, u32); 55] = [
        ("CALL_KERNEL", fns::CALL_KERNEL),
        ("TAPE_GROW", fns::TAPE_GROW),
        ("REJECT", fns::REJECT),
        ("DIV_ZERO", fns::DIV_ZERO),
        ("INDEX_ERR", fns::INDEX_ERR),
        ("EXP", fns::EXP),
        ("LOG", fns::LOG),
        ("LOG1P", fns::LOG1P),
        ("EXPM1", fns::EXPM1),
        ("SIN", fns::SIN),
        ("COS", fns::COS),
        ("TAN", fns::TAN),
        ("POW", fns::POW),
        ("LGAMMA", fns::LGAMMA),
        ("ERF", fns::ERF),
        ("ERFC", fns::ERFC),
        ("FLOOR", fns::FLOOR),
        ("CEIL", fns::CEIL),
        ("TRUNC", fns::TRUNC),
        ("ROUND", fns::ROUND),
        ("TANH", fns::TANH),
        ("SINH", fns::SINH),
        ("COSH", fns::COSH),
        ("ATAN", fns::ATAN),
        ("ASIN", fns::ASIN),
        ("ACOS", fns::ACOS),
        ("SPECIAL_VALUE", fns::SPECIAL_VALUE),
        ("SPECIAL_PULLBACK", fns::SPECIAL_PULLBACK),
        ("MESSAGE_SPEC", fns::MESSAGE_SPEC),
        ("CALL_KERNEL_DYN", fns::CALL_KERNEL_DYN),
        ("CHECK_INDEX", fns::CHECK_INDEX),
        ("UNARY_VALUE", fns::UNARY_VALUE),
        ("UNARY_PULLBACK", fns::UNARY_PULLBACK),
        ("BINARY_VALUE", fns::BINARY_VALUE),
        ("BINARY_PULLBACK", fns::BINARY_PULLBACK),
        ("DOT_VALUE", fns::DOT_VALUE),
        ("DOT_PULLBACK", fns::DOT_PULLBACK),
        ("BULK_ZERO", fns::BULK_ZERO),
        ("BULK_COPY", fns::BULK_COPY),
        ("BULK_FILL", fns::BULK_FILL),
        ("BULK_ADD_ADJ", fns::BULK_ADD_ADJ),
        ("BULK_GATHER", fns::BULK_GATHER),
        ("BULK_SCATTER_ADD", fns::BULK_SCATTER_ADD),
        ("BLOCK_LOG", fns::BLOCK_LOG),
        ("BLOCK_EXP", fns::BLOCK_EXP),
        ("BLOCK_LOG1P", fns::BLOCK_LOG1P),
        ("BLOCK_POW", fns::BLOCK_POW),
        ("BLOCK_LOG1M", fns::BLOCK_LOG1M),
        ("BLOCK_LGAMMA", fns::BLOCK_LGAMMA),
        ("BLOCK_DIGAMMA", fns::BLOCK_DIGAMMA),
        ("BLOCK_ERFC", fns::BLOCK_ERFC),
        ("BLOCK_LOG1P_EXP", fns::BLOCK_LOG1P_EXP),
        ("BLOCK_INV_LOGIT", fns::BLOCK_INV_LOGIT),
        ("BLOCK_LBETA", fns::BLOCK_LBETA),
        ("COUNT", fns::COUNT),
    ];
    assert_eq!(ids.len(), want.len());
    for (k, (name, id)) in want.iter().enumerate() {
        assert_eq!(ids[k], *name, "callout {k}");
        assert_eq!(*id as usize, k, "fns::{name}");
    }
}

#[test]
fn version_string_matches_slr1_and_abi() {
    let raw = crate::stanli_jit_version();
    assert!(!raw.is_null());
    let ver = unsafe { std::ffi::CStr::from_ptr(raw) }
        .to_str()
        .expect("version string must be valid UTF-8");
    let expected = format!("SLR1 {}, ABI {}", SLR1_VERSION, ABI_VERSION);
    assert!(
        ver.contains(&expected),
        "stanli_jit_version() = {ver:?} does not contain {expected:?}"
    );
    assert!(
        ver.contains(std::env::consts::ARCH),
        "stanli_jit_version() = {ver:?} does not contain arch {}",
        std::env::consts::ARCH
    );
}

#[test]
fn block_callout_registry_matches_helpers() {
    use crate::slr1_gen::{bin, block_callout, op, un};

    assert_eq!(block_callout::ALL.len(), block_callout::COUNT);
    for meta in &block_callout::ALL {
        assert!(meta.name.starts_with("BLOCK_"));
        if meta.op_kind == op::UNARY {
            assert_eq!(meta.arity, 1);
            assert_eq!(block_callout::unary_fn_id(meta.sub), Some(meta.fn_id));
            assert!(block_callout::unary_for_block_ok(meta.sub, 0));
            assert_eq!(
                block_callout::unary_for_block_ok(meta.sub, 1),
                !meta.for_block_req_aux0
            );
            assert_eq!(
                block_callout::vec_unary_fn_id(meta.sub),
                if meta.vec_callout {
                    Some(meta.fn_id)
                } else {
                    None
                }
            );
            assert_eq!(
                block_callout::adj_unary_slope_fn_id(meta.sub),
                meta.adj_slope_fn_id
            );
        } else {
            assert_eq!(meta.op_kind, op::BINARY);
            assert_eq!(meta.arity, 2);
            assert_eq!(block_callout::binary_fn_id(meta.sub), Some(meta.fn_id));
            assert!(!meta.vec_callout);
            assert!(meta.adj_slope_fn_id.is_none());
        }
    }
    // Non-block ops must return None / false.
    assert_eq!(block_callout::unary_fn_id(un::NEG), None);
    assert!(!block_callout::unary_for_block_ok(un::NEG, 0));
    assert_eq!(block_callout::binary_fn_id(bin::ADD), None);
    assert_eq!(block_callout::vec_unary_fn_id(un::LOG), None);
    assert_eq!(block_callout::adj_unary_slope_fn_id(un::EXP), None);
}

/// Runs entry 0 once at opt level 2 and returns its status and frame.
fn run_once(b: &Builder, data: &[f64], setup: &dyn Fn(&mut TestFrame)) -> (i32, Box<TestFrame>) {
    let slr = b.serialize(&offsets());
    let table = callouts();
    let j = jit(&slr, 2);
    let mut t = TestFrame::new(b, 0, data.to_vec(), &table);
    setup(&mut t);
    let rc = t.run(&j, 0);
    (rc, t)
}

/// A light loop keeps the scalars that only its body defines in variables
/// and never stores them (`Lower::local_slots`), in a counted loop and in
/// an unrolled one; the carried value, the result and the tape are as the
/// interpreter leaves them.
#[test]
fn loop_temporaries_stay_in_registers() {
    const SENTINEL: f64 = 12345.5;
    let xs = [0.5, -1.25, 2.0, 3.5, -0.75, 1.5];
    for (bound_from_data, level) in [(true, 0), (true, 2), (false, 0), (false, 2)] {
        let mut b = Builder::new();
        let fwd = b.begin_function();
        let x = b.arg(xs.len() as i32, 0);
        let lo = b.konst(0.0);
        // A bound read from the data gives a counted loop; a constant one
        // of 6 trips is unrolled.
        let hi = if bound_from_data {
            let nb = b.arg(1, xs.len() as u32);
            b.extract(nb, lo)
        } else {
            b.konst((xs.len() - 1) as f64)
        };
        let z = b.konst(0.0);
        let two = b.konst(2.0);
        let mut temps = Vec::new();
        let out = b.for_loop(lo, hi, &[z], |b, iv, c| {
            let xi = b.extract(x, iv);
            let u = b.binary(B_MUL, xi, xi);
            let w = b.binary(B_MUL, u, two);
            b.push(w);
            temps = vec![u, w];
            vec![b.binary(B_ADD, c[0], w)]
        });
        b.target_add(out[0]);
        b.entries[0] = fwd;
        let mut data = xs.to_vec();
        data.push((xs.len() - 1) as f64);
        let slr = b.serialize(&offsets());
        let table = callouts();
        let j = jit(&slr, level);
        let mut t = TestFrame::new(&b, 0, data, &table);
        for &v in &temps {
            t.vals[b.types[v as usize].2 as usize] = SENTINEL;
        }
        assert_eq!(t.run(&j, 0), 0);
        let mut acc = 0.0f64;
        let mut pushed = Vec::new();
        for xi in xs {
            let w = xi * xi * 2.0;
            pushed.push(w);
            acc += w;
        }
        let tag = format!("bound_from_data {bound_from_data} level {level}");
        assert_eq!(t.f.lp.to_bits(), acc.to_bits(), "{tag}: lp");
        assert_eq!(
            t.vals[b.types[out[0] as usize].2 as usize].to_bits(),
            acc.to_bits(),
            "{tag}: result"
        );
        assert_eq!(&t.tape[..t.f.f64_top as usize], &pushed[..], "{tag}: tape");
        for &v in &temps {
            let at = b.types[v as usize].2 as usize;
            assert_eq!(t.vals[at], SENTINEL, "{tag}: value {v} was stored");
        }
    }
}

/// Reverse-pass For loops, lowered once each now that `foreign_consts` no
/// longer copies them behind a check of the forward pass's constants. The
/// reverse pass (entry 1) has three loops over `theta`:
///   - one with constant bounds whose body reads a constant that the forward
///     pass defines;
///   - one whose upper bound is read from the data at run time;
///   - a heavy one of 350 chained Negs and 700 pool constants per trip,
///     too big to be light. Its bounds are the reverse pass's own `bz` and
///     the run-time `hi_rt`, and its body reads no forward-pass constant,
///     so the old `foreign_consts` found nothing to check for it.
///
/// Before `foreign_consts` was removed, the old guard checked forward-pass
/// constants at run time before each of these loops. The Planner counted
/// each guarded loop twice, which pushed the reverse pass past the chunk
/// budget. Counted once, it now fits in one function: compiling places
/// only the entries, with no region chunks.
///
/// Both opt levels must leave the same frame, and the adjoints must hold
/// exactly what the interpreter computes.
#[test]
fn reverse_pass_loops_match_the_interpreter() {
    const N: usize = 6;
    const HI_RT: usize = 3;
    const N_NEG: usize = 350;
    const N_CONST: usize = 700;
    let mut b = Builder::new();
    let fwd = b.begin_function();
    let theta = b.vec(N as i32);
    let zero = b.konst(0.0);
    let nm1 = b.konst((N - 1) as f64);
    let kc = b.konst(3.0);
    let t0 = b.extract(theta, zero);
    b.target_add(t0);

    let bwd = b.begin_function();
    // Constant bounds; the body reads the forward pass's constant `kc`.
    b.for_loop(zero, nm1, &[], |b, i, _| {
        let t = b.extract(theta, i);
        let v = b.binary(B_MUL, t, kc);
        b.adj(A_INDEX, &[theta, v, i]);
        vec![]
    });
    // An upper bound that is known only at run time.
    let d = b.arg(1, 0);
    let bz = b.konst(0.0);
    let hi_rt = b.extract(d, bz);
    b.for_loop(zero, hi_rt, &[], |b, i, _| {
        let t = b.extract(theta, i);
        b.adj(A_INDEX, &[theta, t, i]);
        vec![]
    });
    // A heavy body: an even number of Negs gives back `theta[i]`, which
    // the first and last of its constants scale and shift. Its bounds and
    // body read only values that the reverse pass defines.
    let pool_at = b.pool.len();
    let mut heavy_consts = Vec::new();
    b.for_loop(bz, hi_rt, &[], |b, i, _| {
        let mut y = b.extract(theta, i);
        for k in 0..N_NEG {
            y = b.unary(U_NEG, y);
            heavy_consts.push(b.konst(0.25 * (2 * k) as f64 - 7.0));
            heavy_consts.push(b.konst(0.25 * (2 * k + 1) as f64 - 7.0));
        }
        let scaled = b.binary(B_MUL, y, heavy_consts[0]);
        let v = b.binary(B_ADD, scaled, heavy_consts[N_CONST - 1]);
        b.adj(A_INDEX, &[theta, v, i]);
        vec![]
    });
    assert_eq!(heavy_consts.len(), N_CONST);
    assert_eq!(b.pool.len() - pool_at, N_CONST);
    b.cells(bwd, &[theta]);
    b.entries[0] = fwd;
    b.entries[1] = bwd;
    let n_adj = b.functions[bwd as usize].n_adj;

    // The weighted size of the heavy body puts it past WHOLE_OPS.
    let slr = b.serialize(&offsets());
    let m = crate::slr1::decode(&slr).unwrap();
    let heavy_body = m.regions[m.functions[bwd as usize].body as usize]
        .ops
        .iter()
        .rev()
        .map(|&oi| m.ops[oi as usize])
        .find(|o| o.kind == op::FOR)
        .map(|o| m.region_of(&o, 0))
        .unwrap();
    assert!(crate::lower::region_ops(&m)[heavy_body as usize] > 1024);

    // The Planner keeps the reverse pass whole: no region chunks.
    for level in [0, 2] {
        let compiled = crate::lower::compile(
            &m,
            &crate::Options {
                abi_version: crate::slr1::ABI_VERSION,
                flags: crate::FLAG_VERIFY_IR,
                opt_level: level,
                reserved: 0,
            },
        )
        .unwrap();
        let names: Vec<&str> = compiled.symbols.iter().map(|s| s.2.as_str()).collect();
        assert_eq!(names.len(), 2, "level {level}: symbols {names:?}");
        assert!(
            !names.iter().any(|n| n.contains("_r")),
            "level {level}: region chunks {names:?}"
        );
    }

    let thetas = noise(41, N);
    let data = vec![HI_RT as f64];
    let setup = |t: &mut TestFrame| t.vals[..N].copy_from_slice(&thetas);
    let rcs = same_at_levels(&b, n_adj, &data, &setup, &[0, 1]);
    assert_eq!(rcs, vec![0, 0]);

    // What the interpreter computes: each loop adds to the cells in order.
    let mut want = [0.0f64; N];
    for (i, w) in want.iter_mut().enumerate() {
        *w += thetas[i] * 3.0;
    }
    for (i, w) in want.iter_mut().enumerate().take(HI_RT + 1) {
        *w += thetas[i];
    }
    let (scale, shift) = (b.pool[pool_at], b.pool[pool_at + N_CONST - 1]);
    for (i, w) in want.iter_mut().enumerate().take(HI_RT + 1) {
        *w += thetas[i] * scale + shift;
    }
    let table = callouts();
    for level in [0, 2] {
        let j = jit(&slr, level);
        let mut t = TestFrame::new(&b, n_adj, data.clone(), &table);
        setup(&mut t);
        assert_eq!(t.run(&j, 0), 0);
        assert_eq!(t.run(&j, 1), 0);
        let cell = b.functions[bwd as usize].cells[0] as usize;
        for i in 0..N {
            assert_eq!(
                t.adj[cell + i].to_bits(),
                want[i].to_bits(),
                "level {level}: adj of theta[{i}]"
            );
        }
    }
}

/// A region's size does not depend on the path that first reaches it.
/// Regions 0..CHAIN form a chain that no function uses, and its last link
/// nests the body of a light loop, so the old walk first reached that body
/// `CHAIN` levels deep. With the If inside the body, that put the If's arms
/// at `MAX_DEPTH` and made the body and the function look unboundedly
/// large. The chain itself is too deep, but the body and function are not.
#[test]
fn region_sizes_ignore_unreferenced_deep_chains() {
    const CHAIN: u32 = 199;
    let build = |chain: bool| {
        let mut b = Builder::new();
        let links: Vec<u32> = if chain {
            (0..CHAIN).map(|_| b.region(Vec::new())).collect()
        } else {
            Vec::new()
        };
        let fwd = b.begin_function();
        let x = b.arg(4, 0);
        let lo = b.konst(0.0);
        let hi = b.konst(3.0);
        let z = b.konst(0.0);
        let mut body = 0;
        let out = b.for_loop(lo, hi, &[z], |b, iv, c| {
            body = *b.cur.last().unwrap();
            let xi = b.extract(x, iv);
            let pos = b.cmp(C_GT, xi, z);
            let y = b.if_else(pos, 1, |_| vec![xi], |b| vec![b.unary(U_NEG, xi)])[0];
            vec![b.binary(B_ADD, c[0], y)]
        });
        b.target_add(out[0]);
        b.entries[0] = fwd;
        // Each link nests the next; the last nests the loop's body.
        for (k, &r) in links.iter().enumerate() {
            let next = links.get(k + 1).copied().unwrap_or(body);
            b.cur = vec![r];
            b.emit(op::FOR, 0, 0, &[lo, hi], &[], next, 1, 0);
        }
        let slr = b.serialize(&offsets());
        let m = crate::slr1::decode(&slr).unwrap();
        let fbody = m.functions[fwd as usize].body;
        let ops = crate::lower::region_ops(&m);
        (ops, fbody, body, links)
    };
    let (plain, plain_fbody, plain_body, _) = build(false);
    let (ops, fbody, body, links) = build(true);
    assert!(plain[plain_body as usize] < usize::MAX);
    assert_eq!(ops[body as usize], plain[plain_body as usize]);
    assert_eq!(ops[fbody as usize], plain[plain_fbody as usize]);
    // The chain's head nests the If's arms CHAIN + 1 levels down.
    assert_eq!(ops[links[0] as usize], usize::MAX);
    // Regions nested fewer than MAX_DEPTH levels deep keep their sizes.
    assert!(ops[links[1] as usize] < usize::MAX);
}

/// TargetAdd adds each element to lp in order, as the interpreter does,
/// not their sum.
#[test]
fn target_add_adds_each_element() {
    let xs = [1e16, 1.0, -1e16, 1.0, 3.0];
    let mut b = Builder::new();
    let fwd = b.begin_function();
    let x = b.arg(xs.len() as i32, 0);
    b.target_add(x);
    b.entries[0] = fwd;
    let (rc, t) = run_once(&b, &xs, &|t| t.f.lp = 0.5);
    assert_eq!(rc, 0);
    let mut want = 0.5f64;
    for v in xs {
        want += v;
    }
    assert_eq!(t.f.lp.to_bits(), want.to_bits());
    let sum_first = 0.5 + xs.iter().sum::<f64>();
    assert_ne!(
        want.to_bits(),
        sum_first.to_bits(),
        "the test must tell them apart"
    );
}

/// CheckIndex passes 1..=size (returning the checked index) and calls
/// FN_CHECK_INDEX otherwise (NaN too).
#[test]
fn check_index_fails_through_the_runtime() {
    for (raw, ok) in [
        (1.0, true),
        (3.0, true),
        (2.5, true),
        (0.0, false),
        (4.0, false),
        (f64::NAN, false),
    ] {
        for aliased in [false, true] {
            let mut b = Builder::new();
            let fwd = b.begin_function();
            let i = b.konst(raw);
            let checked = if aliased { b.same_slots(i) } else { b.scalar() };
            b.emit(op::CHECK_INDEX, 2, 0, &[i], &[checked], 0, 0, 3);
            b.target_add(checked);
            b.entries[0] = fwd;
            let (rc, t) = run_once(&b, &[0.0], &|_| {});
            if ok {
                assert_eq!(rc, 0, "{raw} aliased={aliased}");
                assert!(t.errors.is_empty());
                assert_eq!(t.f.lp, raw);
            } else {
                assert_eq!(rc, 1, "{raw} aliased={aliased}");
                assert_eq!(
                    t.errors,
                    vec![format!("check_index raw={raw} size=3 sub=2")]
                );
                assert_eq!(t.f.lp, 0.0, "nothing after the failed check runs");
            }
        }
    }
}

/// Reject, FatalError and Print go to FN_MESSAGE_SPEC with each operand's
/// slots and length.
#[test]
fn messages_pass_their_operands() {
    for (kind, k) in [(op::PRINT, 0), (op::REJECT, 1), (op::FATAL_ERROR, 2)] {
        let mut b = Builder::new();
        b.messages = vec![b"a".to_vec(), b"b".to_vec()];
        let fwd = b.begin_function();
        let v = b.arg(3, 0);
        let s = b.konst(7.5);
        b.emit(kind, 0, 0, &[v, s], &[], 0, 0, 1);
        let one = b.konst(1.0);
        b.target_add(one);
        b.entries[0] = fwd;
        let (rc, t) = run_once(&b, &[1.0, 2.0, 3.0], &|_| {});
        assert_eq!(
            t.errors,
            vec![format!("message kind={k} id=1 [1.0, 2.0, 3.0] [7.5]")]
        );
        assert_eq!(rc, (k != 0) as i32);
        assert_eq!(t.f.lp, if k == 0 { 1.0 } else { 0.0 });
    }
}

/// Ops whose bits come from the interpreter call its functions: a table
/// unary passes its row in bits 16..31, a failing call stops the entry,
/// and log_sum_exp goes to the runtime.
#[test]
fn runtime_values_are_called_out() {
    const U_TABLE: u16 = 31;
    const B_LSE: u16 = 17;
    for x0 in [2.0, -2.0] {
        let mut b = Builder::new();
        let fwd = b.begin_function();
        let x = b.konst(x0);
        let y = b.scalar();
        b.emit(op::UNARY, U_TABLE, 0, &[x], &[y], 0, 0, 40);
        let z = b.binary(B_LSE, y, x);
        b.target_add(z);
        b.entries[0] = fwd;
        let (rc, t) = run_once(&b, &[], &|_| {});
        if x0 < 0.0 {
            assert_eq!(rc, 1);
            assert_eq!(t.errors, vec![format!("unary {:#x} -2", 31 | (40 << 16))]);
            continue;
        }
        assert_eq!(rc, 0);
        assert_eq!(
            t.errors,
            vec![
                format!("unary {:#x} 2", 31 | (40 << 16)),
                "binary 17 42 2".to_string(),
            ]
        );
        assert_eq!(t.f.lp, 42.0 * 10.0 + 2.0);
    }
}

/// A site with dyn_lengths calls FN_CALL_KERNEL_DYN with its contract; a
/// stateful site gets frame.states[site]; a backward call passes no
/// adjoint buffer for an input outside the adjoint mask.
#[test]
fn kernel_sites_follow_their_contract() {
    let mut b = Builder::new();
    b.sites = vec![
        SiteRec {
            dyn_lengths: 0b101,
            dyn_extent_in: 1,
            dyn_capacity: 8,
            ..Default::default()
        },
        SiteRec {
            stateful: true,
            adjoint_mask: 0b10,
            ..Default::default()
        },
    ];
    let fwd = b.begin_function();
    let v = b.arg(8, 0);
    let n = b.konst(5.0);
    let y = b.vec(8);
    b.emit(op::CALL_KERNEL, 0, 0, &[v, n], &[y], 0, 0, 0);
    // Site 1's backward: inputs (a, b), primal (a, b), out, primal out.
    let a = b.scalar();
    let c = b.scalar();
    let o = b.scalar();
    b.cells(fwd, &[a, c, o]);
    b.emit(op::CALL_KERNEL, 2, 2, &[a, c, a, c, o, o], &[], 0, 0, 1);
    b.entries[0] = fwd;
    let slr = b.serialize(&offsets());
    let table = callouts();
    let j = jit(&slr, 2);
    let n_adj = b.functions[0].n_adj;
    let mut t = TestFrame::new(&b, n_adj, (0..8).map(|k| k as f64).collect(), &table);
    // Site 1 reaches the plain kernel callout, which fails: the entry stops
    // there, after storing its context.
    let rc = t.run(&j, 0);
    assert_eq!(rc, 1);
    assert_eq!(
        t.errors,
        vec![
            "kernel_dyn dyn=0x10105 cap=8 n_in=2".to_string(),
            "kernel".to_string()
        ]
    );
    // The second kernel-call op's context follows the two per-site ones and
    // the first op's.
    let ctx = 3;
    assert_eq!(t.ctx_u64(ctx, CTX_STATE as usize), 0x1000 + 8);
    let in_adj = |k: usize| t.ctx_u64(ctx, CTX_IN_ADJ + 16 * k);
    assert_eq!(in_adj(0), 0, "input 0 is outside the adjoint mask");
    assert_ne!(in_adj(1), 0, "input 1 receives an adjoint");
    assert_ne!(t.ctx_u64(ctx, CTX_IN), 0);
}

extern "C" fn cb_kernel_in0(ctx: *mut u8, _: *mut u8, frame: *mut u8) -> i32 {
    // SAFETY: ctx points to a test KernelCtx, whose first word is in[0].data.
    let d = unsafe { *(ctx as *const u64) };
    tf(frame).errors.push(format!("in0={d:#x}"));
    0
}

/// A kernel call has a context of its own, whose call-invariant fields the
/// entry stores on its first run in a frame. Later runs store only what
/// changes from call to call, so the kernel sees what the first run left
/// there until the runtime clears `ctx_bound`.
#[test]
fn bound_kernel_contexts_are_filled_once_per_frame() {
    let mut b = Builder::new();
    b.sites = vec![SiteRec::default()];
    let fwd = b.begin_function();
    let x = b.arg(1, 0);
    let y = b.scalar();
    b.emit(op::CALL_KERNEL, 1, 0, &[x], &[y], 0, 0, 0);
    b.target_add(y);
    b.entries[0] = fwd;
    let slr = b.serialize(&offsets());
    let mut table = callouts();
    table[fns::CALL_KERNEL as usize] =
        cb_kernel_in0 as extern "C" fn(*mut u8, *mut u8, *mut u8) -> i32 as usize;
    let j = jit(&slr, 2);
    let n_adj = b.functions[0].n_adj;
    let mut t = TestFrame::new(&b, n_adj, vec![2.0], &table);
    // The op's context comes after the one per-site context.
    let bound = 1;
    let at = (bound * CTX_SIZE as usize + CTX_IN) / 8;
    assert_eq!(t.run(&j, 0), 0);
    let real = t.ctxs[at];
    assert_ne!(real, 0);
    assert_ne!(t.f.ctx_bound, 0);
    t.ctxs[at] = 0xdead0;
    assert_eq!(t.run(&j, 0), 0);
    t.f.ctx_bound = 0;
    assert_eq!(t.run(&j, 0), 0);
    assert_eq!(
        t.errors,
        vec![
            format!("in0={real:#x}"),
            "in0=0xdead0".to_string(),
            format!("in0={real:#x}")
        ]
    );
}

/// An entry from `stanli_jit_exec_entry`, called directly, leaves the same
/// frame as `stanli_jit_exec_run`; the function is straight-line, so its
/// body is never split (`SlotFacts::whole_body`) and keeps its scalars in
/// variables.
#[test]
fn direct_entry_matches_exec_run() {
    let mut b = Builder::new();
    let fwd = b.begin_function();
    let x = b.arg(3, 0);
    let i0 = b.konst(0.0);
    let i1 = b.konst(1.0);
    let x0 = b.extract(x, i0);
    let x1 = b.extract(x, i1);
    let p = b.binary(B_MUL, x0, x1);
    let e = b.unary(U_EXP, p);
    let s = b.binary(B_ADD, e, x0);
    let d = b.binary(B_SUB, s, x1);
    b.target_add(d);
    b.entries[0] = fwd;
    let data = noise(7, 3);
    let off = offsets();
    let slr = b.serialize(&off);
    let table = callouts();
    let j = jit(&slr, 2);

    let mut by_run = TestFrame::new(&b, 0, data.clone(), &table);
    assert_eq!(by_run.run(&j, 0), 0);

    let mut f: *const u8 = std::ptr::null();
    let mut base: *const u8 = std::ptr::null();
    let rc = unsafe { crate::stanli_jit_exec_entry(j.exec, 0, &mut f, &mut base) };
    assert_eq!(rc, crate::OK);
    assert!(!f.is_null() && !base.is_null());
    assert_eq!(unsafe { crate::stanli_jit_exec_current(j.exec) }, 1);
    let entry: extern "C" fn(*mut u8, *const u8) -> i32 = unsafe { std::mem::transmute(f) };
    let mut direct = TestFrame::new(&b, 0, data.clone(), &table);
    // Twice: a second call starts from the frame that the first left.
    for _ in 0..2 {
        direct.f.lp = 0.0;
        assert_eq!(entry(&mut *direct as *mut TestFrame as *mut u8, base), 0);
    }
    assert_eq!(by_run.state(), direct.state());
    let want = (data[0] * data[1]).exp() + data[0] - data[1];
    assert_eq!(direct.f.lp.to_bits(), want.to_bits());

    // The module has no Bwd entry; bad arguments are refused.
    let rc = unsafe { crate::stanli_jit_exec_entry(j.exec, 1, &mut f, &mut base) };
    assert_eq!(rc, crate::EXEC_ERR_NO_ENTRY);
    let rc = unsafe { crate::stanli_jit_exec_entry(j.exec, 99, &mut f, &mut base) };
    assert_eq!(rc, crate::EXEC_ERR_NO_ENTRY);
    let rc = unsafe { crate::stanli_jit_exec_entry(std::ptr::null(), 0, &mut f, &mut base) };
    assert_eq!(rc, crate::EXEC_ERR_INVALID);
    assert_eq!(
        unsafe { crate::stanli_jit_exec_current(std::ptr::null()) },
        0
    );
}

// ---- values read from the pool and the data --------------------------------

/// Fwd (entry 0) reads a Const vector `c` and an Arg vector `x` through an
/// elementwise op, an extract, a gather, a reduce and a branch that yields
/// `c`; a second function (entry 1) reads both without defining them.
/// With `pinned`, they and the gather's indices are results of Fwd, which
/// keeps them in `vals`. Returns the module and those three values.
fn sourced(pinned: bool) -> (Builder, Vec<u32>) {
    const N: i32 = 20;
    let mut b = Builder::new();
    let fwd = b.begin_function();
    let c = b.konst_vec(&noise(3, N as usize));
    let x = b.arg(N, 0);
    let idx = b.arg(5, N as u32);
    let p = b.emit1(op::BINARY, B_MUL, &[c, x], N);
    b.target_add(p);
    let i3 = b.konst(3.0);
    let e = b.extract(c, i3);
    b.target_add(e);
    let g = b.vec(5);
    b.emit(op::GATHER, 0, 0, &[c, idx], &[g], 0, 0, 0);
    b.target_add(g);
    let one = b.konst(1.0);
    let zero = b.konst(0.0);
    let cond = b.cmp(C_GT, one, zero);
    let rt = b.region(Vec::new());
    let re = b.region(Vec::new());
    b.cur.push(rt);
    b.yield_(&[c]);
    b.cur.pop();
    b.cur.push(re);
    b.yield_(&[x]);
    b.cur.pop();
    let picked = b.vec(N);
    b.emit(op::IF, 0, 0, &[cond], &[picked], rt, 2, 0);
    b.target_add(picked);
    if pinned {
        b.functions[fwd as usize].results = vec![c, x, idx];
    }
    let second = b.begin_function();
    let q = b.emit1(op::BINARY, B_ADD, &[c, x], N);
    b.target_add(q);
    b.entries[0] = fwd;
    b.entries[1] = second;
    (b, vec![c, x, idx])
}

#[test]
fn immutable_consts_and_args_are_read_in_place() {
    let data = [
        noise(4, 20),
        (0..5).map(|k| ((k * 7 + 2) % 20) as f64).collect(),
    ]
    .concat();
    let table = callouts();
    for level in [0, 2] {
        let (b, vs) = sourced(false);
        let (r, _) = sourced(true);
        let slr = b.serialize(&offsets());
        let rslr = r.serialize(&offsets());
        // Scalar Consts are read from the pool too; the rest are vectors.
        let longer = |m: &crate::slr1::Module| -> Vec<u32> {
            let mut v: Vec<u32> = crate::lower::sourced_values(m)
                .into_iter()
                .filter(|&v| m.ty(v).len >= 2)
                .collect();
            v.sort();
            v
        };
        let m = crate::slr1::decode(&slr).unwrap();
        assert_eq!(longer(&m), vs);
        let rm = crate::slr1::decode(&rslr).unwrap();
        assert!(longer(&rm).is_empty());

        // Every slot starts as NaN: a read of c or x from vals would show.
        let j = jit(&slr, level);
        let mut t = TestFrame::new(&b, 0, data.clone(), &table);
        t.vals.fill(f64::NAN);
        assert_eq!(t.run(&j, 0), 0);
        assert_eq!(t.run(&j, 1), 0);
        let rj = jit(&rslr, level);
        let mut want = TestFrame::new(&r, 0, data.clone(), &table);
        assert_eq!(want.run(&rj, 0), 0);
        assert_eq!(want.run(&rj, 1), 0);
        assert!(t.f.lp.is_finite());
        assert_eq!(t.f.lp.to_bits(), want.f.lp.to_bits(), "level {level}");
        assert_eq!(t.errors, want.errors);
        // Nothing copied them into vals.
        for &v in &vs {
            let (_, len, off) = b.types[v as usize];
            let slots = &t.vals[off as usize..off as usize + len as usize];
            assert!(slots.iter().all(|s| s.is_nan()), "value {v} was copied");
        }
    }

    // A kernel gets a pointer into the pool.
    let mut b = Builder::new();
    b.sites = vec![SiteRec::default()];
    let fwd = b.begin_function();
    let c = b.konst_vec(&[1.0, 2.0, 3.0]);
    let y = b.vec(3);
    b.emit(op::CALL_KERNEL, 0, 0, &[c], &[y], 0, 0, 0);
    b.entries[0] = fwd;
    let j = jit(&b.serialize(&offsets()), 2);
    let mut t = TestFrame::new(&b, 0, Vec::new(), &table);
    assert_eq!(t.run(&j, 0), 1);
    // The op's own context follows the site's.
    assert_eq!(t.ctx_u64(1, CTX_IN) as usize, b.pool.as_ptr() as usize);
}

/// A Const whose slots an Insert's result shares is copied on every run:
/// the second run reads the constant, not what the first run inserted.
#[test]
fn a_const_that_an_insert_overwrites_is_copied_every_run() {
    let mut b = Builder::new();
    let fwd = b.begin_function();
    let c = b.konst_vec(&[5.0, 6.0, 7.0, 8.0]);
    let i0 = b.konst(0.0);
    let e = b.extract(c, i0);
    let one = b.konst(1.0);
    let e1 = b.binary(B_ADD, e, one);
    let y = b.same_slots(c);
    b.emit(op::INSERT, 0, 0, &[c, i0, e1], &[y], 0, 0, 0);
    let r = b.extract(y, i0);
    b.target_add(r);
    b.entries[0] = fwd;
    let slr = b.serialize(&offsets());
    let sourced = crate::lower::sourced_values(&crate::slr1::decode(&slr).unwrap());
    assert!(!sourced.contains(&c) && !sourced.contains(&y));
    let table = callouts();
    for level in [0, 2] {
        let j = jit(&slr, level);
        let mut t = TestFrame::new(&b, 0, Vec::new(), &table);
        for _ in 0..2 {
            t.f.lp = 0.0;
            assert_eq!(t.run(&j, 0), 0);
            assert_eq!(t.f.lp, 6.0, "level {level}");
        }
    }
}

// ---- scatter runs and the kernel-call cap ----------------------------------

const A_SCATTER: u16 = 4;
const DESCENDING: u8 = 1;

/// A Scatter adjoint into a cell of `size` from `src` (length `ls`) at
/// `idx`, in a function of its own; the cell starts at `base`. Returns the
/// status, the adjoints and the errors.
/// With `const_idx`, the indices are a pooled constant instead of data.
fn scatter(
    base: &[f64],
    src: &[f64],
    idx: &[f64],
    law: u8,
    const_idx: bool,
) -> (i32, Vec<f64>, Vec<String>) {
    let size = base.len() as i32;
    let mut b = Builder::new();
    let bwd = b.begin_function();
    let dst = b.vec(size);
    let s = b.arg(src.len() as i32, 0);
    let i = if const_idx {
        b.konst_vec(idx)
    } else {
        b.arg(idx.len() as i32, src.len() as u32)
    };
    b.emit(op::ADJ_ACCUM, A_SCATTER, law, &[dst, s, i], &[], 0, 0, 0);
    b.cells(bwd, &[dst]);
    b.entries[0] = bwd;
    let n_adj = b.functions[bwd as usize].n_adj;
    let data = [src, idx].concat();
    let setup = |t: &mut TestFrame| t.adj[..base.len()].copy_from_slice(base);
    let rc = same_at_levels(&b, n_adj, &data, &setup, &[0])[0];
    let j = jit(&b.serialize(&offsets()), 2);
    let table = callouts();
    let mut t = TestFrame::new(&b, n_adj, data.clone(), &table);
    setup(&mut t);
    assert_eq!(t.run(&j, 0), rc);
    (rc, t.adj[..base.len()].to_vec(), t.errors.clone())
}

/// What the interpreter leaves: each element added to its cell in order,
/// up to the first bad index.
fn scatter_want(base: &[f64], src: &[f64], idx: &[f64], desc: bool) -> Vec<f64> {
    let mut c = base.to_vec();
    let n = idx.len();
    for k in 0..n {
        let at = if desc { n - 1 - k } else { k };
        let raw = idx[at];
        if !(raw >= 0.0 && raw < c.len() as f64 && raw == raw.trunc()) {
            break;
        }
        c[raw as usize] += src[if src.len() == 1 { 0 } else { at }];
    }
    c
}

/// The Scatter adjoint keeps a run of equal indices in a register and
/// stores it when the index changes; the cells match adding each element
/// in turn, bit for bit, ascending and descending, from a vector or a
/// scalar, with runs and with indices that come back after a gap, and with
/// indices from the data or from a pooled constant.
#[test]
fn scatter_runs_match_adding_in_order() {
    const SIZE: usize = 12;
    let base = noise(21, SIZE);
    // Short of BULK_MIN, so the inline loop runs even ascending.
    let idx: Vec<f64> = [3, 3, 3, 0, 0, 7, 3, 11, 11, 5, 5, 5, 5, 2]
        .iter()
        .map(|&k| k as f64)
        .collect();
    let src = noise(22, idx.len());
    for (s, law, const_idx) in [
        (src.clone(), 0, false),
        (src.clone(), DESCENDING, false),
        (vec![0.37], 0, false),
        (vec![-1.5], DESCENDING, false),
        (src.clone(), 0, true),
        (src.clone(), DESCENDING, true),
    ] {
        let (rc, got, errs) = scatter(&base, &s, &idx, law, const_idx);
        assert_eq!((rc, errs), (0, vec![]), "law {law}");
        let want = scatter_want(&base, &s, &idx, law == DESCENDING);
        let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&got), bits(&want), "law {law} ls {}", s.len());
    }
}

/// A bad index in the middle of a run stops the Scatter adjoint: the run
/// so far is stored, and nothing at or after the bad index is added.
#[test]
fn scatter_runs_store_the_run_before_a_bad_index() {
    const SIZE: usize = 8;
    let base = noise(23, SIZE);
    let src = noise(24, 10);
    for (bad, err) in [
        (SIZE as f64, format!("index {SIZE} of {SIZE}")),
        (-1.0, format!("index -1 of {SIZE}")),
        (2.5, "StanLIR: index is not an integer".to_string()),
    ] {
        for law in [0, DESCENDING] {
            let mut idx: Vec<f64> = [1, 4, 4, 4, 4, 4, 6, 6, 0, 0]
                .iter()
                .map(|&k| k as f64)
                .collect();
            idx[if law == DESCENDING { 3 } else { 5 }] = bad;
            let (rc, got, errs) = scatter(&base, &src, &idx, law, false);
            assert_eq!(rc, 1, "{bad} law {law}");
            assert_eq!(errs, vec![err.clone()], "{bad} law {law}");
            let want = scatter_want(&base, &src, &idx, law == DESCENDING);
            for k in 0..SIZE {
                assert_eq!(
                    got[k].to_bits(),
                    want[k].to_bits(),
                    "{bad} law {law} cell {k}"
                );
            }
        }
    }
}

/// The status and message of compiling `b`.
fn compile_status(b: &Builder) -> (i32, String) {
    let slr = b.serialize(&offsets());
    let opt = Options {
        abi_version: ABI_VERSION,
        flags: 0,
        opt_level: 2,
        reserved: 0,
    };
    let mut code: Code = crate::empty_code();
    let mut err = [0u8; 512];
    let rc = unsafe {
        crate::stanli_jit_compile(
            slr.as_ptr(),
            slr.len(),
            &opt,
            &mut code,
            err.as_mut_ptr() as *mut std::ffi::c_char,
            err.len(),
        )
    };
    unsafe { crate::stanli_jit_code_free(&mut code) };
    let len = err.iter().position(|&c| c == 0).unwrap_or(err.len());
    (rc, String::from_utf8_lossy(&err[..len]).into_owned())
}

/// A module of `n` kernel calls, straight or in a loop body.
fn kernel_calls(n: usize, in_loop: bool) -> Builder {
    let mut b = Builder::new();
    b.sites = vec![SiteRec::default()];
    let fwd = b.begin_function();
    let x = b.konst(1.0);
    let call = |b: &mut Builder| {
        for _ in 0..n {
            let y = b.scalar();
            b.emit(op::CALL_KERNEL, 0, 0, &[x], &[y], 0, 0, 0);
        }
    };
    if in_loop {
        let lo = b.konst(0.0);
        let hi = b.konst(1.0);
        b.for_loop(lo, hi, &[], |b, _, _| {
            call(b);
            vec![]
        });
    } else {
        call(&mut b);
    }
    b.entries[0] = fwd;
    b
}

/// A module with more kernel calls outside loops than the cap is refused
/// as too large before anything is compiled; calls in a loop body do not
/// count.
#[test]
fn kernel_calls_outside_loops_are_capped() {
    let cap = crate::lower::MAX_STRAIGHT_KERNEL_CALLS;
    let (rc, msg) = compile_status(&kernel_calls(cap + 1, false));
    assert_eq!(rc, crate::ERR_TOO_LARGE, "{msg}");
    assert!(
        msg.contains(&format!("{} kernel calls outside loops", cap + 1)),
        "{msg}"
    );
    let slr = |b: &Builder| crate::slr1::decode(&b.serialize(&offsets())).unwrap();
    assert_eq!(
        crate::lower::straight_kernel_calls(&slr(&kernel_calls(cap, false))),
        cap
    );
    assert_eq!(
        crate::lower::straight_kernel_calls(&slr(&kernel_calls(cap + 1, true))),
        0
    );
    let (rc, msg) = compile_status(&kernel_calls(64, false));
    assert_eq!(rc, 0, "{msg}");
}

/// Counted loops lower with a single loop body (no peeled last-iteration copy)
/// and flush dirty promoted scalars once on the `trip > 0` exit block. This
/// holds inside and outside light regions (a kernel call makes a loop not
/// light). Every case computes the bits of the plain lowering.
#[test]
fn only_loops_that_nest_no_loop_are_peeled() {
    let xs = [0.5, -1.25, 2.0, 3.5, -0.75, 1.5];
    for light in [true, false] {
        let mut b = Builder::new();
        b.sites = vec![SiteRec::default()];
        let fwd = b.begin_function();
        let x = b.arg(xs.len() as i32, 0);
        let nb = b.arg(1, xs.len() as u32);
        let lo = b.konst(0.0);
        let hi = b.extract(nb, lo);
        let z = b.konst(0.0);
        let out = b.for_loop(lo, hi, &[z], |b, iv, c| {
            let mut xi = b.extract(x, iv);
            if !light {
                let y = b.scalar();
                b.emit(op::CALL_KERNEL, 0, 0, &[xi], &[y], 0, 0, 0);
                xi = y;
            }
            let inner = b.for_loop(lo, hi, &[c[0]], |b, jv, d| {
                let xj = b.extract(x, jv);
                let p = b.binary(B_MUL, xi, xj);
                vec![b.binary(B_ADD, d[0], p)]
            });
            vec![b.binary(B_ADD, inner[0], xi)]
        });
        b.target_add(out[0]);
        b.entries[0] = fwd;
        let slr = b.serialize(&offsets());
        let m = crate::slr1::decode(&slr).unwrap();
        let clif = crate::lower::function_clif(&m, fwd, 2).unwrap();
        // Single copy of the inner loop body (one fmul, not two from peeling).
        assert_eq!(
            clif.matches("fmul ").count(),
            1,
            "light {light}: expected single loop body:\n{clif}"
        );
        // End-to-end compile check for both light and kernel-containing cases.
        let _compiled = jit(&slr, 2);
        if light {
            let mut data = xs.to_vec();
            data.push((xs.len() - 1) as f64);
            same_at_levels(&b, 0, &data, &|_| {}, &[0]);
        }
    }
}

/// `Select(cond, log1p_checked(x), log1p_checked(-x))` inside a non-unrolled
/// loop must NEVER be made lazy (both when `OP_FLAG_MAY_THROW` is set and
/// when a raw SLR1 sets only `LOG1P_CHECKED`), so `opt_level = 2` matches
/// `opt_level = 0` and throws when the untaken arm has `x < -1`.
/// Also verifies that swapping `LOG1P_CHECKED` for pure unchecked `LOG1P`
/// in the exact same loop shape DOES trigger `lazy_select`.
#[test]
fn select_log1p_checked_throws_on_untaken_arm() {
    use crate::slr1_gen::{LOG1P_CHECKED, OP_FLAG_MAY_THROW};
    let build_case = |checked: bool, with_flag: bool| {
        let mut b = Builder::new();
        let fwd = b.begin_function();
        let x = b.arg(4, 0);
        // Runtime upper bound prevents constant-trip unrolling so lazy_plan runs.
        let hi_arg = b.arg(1, 4);
        let lo = b.konst(0.0);
        let hi = b.extract(hi_arg, lo);
        let z = b.konst(0.0);
        let out = b.for_loop(lo, hi, &[z], |b, iv, c| {
            let xi = b.extract(x, iv);
            let cond = b.cmp(C_GT, xi, z);
            let neg_xi = b.unary(U_NEG, xi);
            let a = b.scalar();
            b.emit(
                op::UNARY,
                U_LOG1P,
                0,
                &[xi],
                &[a],
                0,
                0,
                if checked { LOG1P_CHECKED } else { 0 },
            );
            if with_flag {
                b.ops.last_mut().unwrap().flags = OP_FLAG_MAY_THROW;
            }
            let bb = b.scalar();
            b.emit(
                op::UNARY,
                U_LOG1P,
                0,
                &[neg_xi],
                &[bb],
                0,
                0,
                if checked { LOG1P_CHECKED } else { 0 },
            );
            if with_flag {
                b.ops.last_mut().unwrap().flags = OP_FLAG_MAY_THROW;
            }
            let s = b.select(cond, a, bb);
            vec![b.binary(B_ADD, c[0], s)]
        });
        b.target_add(out[0]);
        b.entries[0] = fwd;
        (b, fwd)
    };

    // Positive control: unchecked log1p in this exact non-unrolled loop IS
    // split across two separate lazy_select arm blocks (no eager `op::SELECT`).
    let lazy_selects = {
        let (b, fwd) = build_case(false, false);
        let slr = b.serialize(&offsets());
        let m = crate::slr1::decode(&slr).unwrap();
        let clif = crate::lower::function_clif(&m, fwd, 2).unwrap();
        let call_blocks = clif_block_lines(&clif)
            .into_iter()
            .filter(|(name, lines)| {
                !name.contains("cold") && lines.iter().any(|l| l.contains("call_indirect sig0,"))
            })
            .count();
        assert_eq!(
            call_blocks, 2,
            "positive control: unchecked log1p should trigger lazy_select:\n{clif}"
        );
        clif.matches("= select ").count()
    };

    for with_flag in [true, false] {
        let (b, fwd) = build_case(true, with_flag);
        let slr = b.serialize(&offsets());
        let m = crate::slr1::decode(&slr).unwrap();
        let clif = crate::lower::function_clif(&m, fwd, 2).unwrap();
        // Checked log1p must stay eager: one extra `= select ` instruction
        // compared to the lazy positive control.
        assert_eq!(
            clif.matches("= select ").count(),
            lazy_selects + 1,
            "with_flag={with_flag}: checked log1p must stay eager:\n{clif}"
        );

        // Valid inputs: |x| < 1 so both arms are in domain.
        let ok_data = [0.25, -0.5, 0.75, -0.1, 3.0];
        assert_eq!(same_at_levels(&b, 0, &ok_data, &|_| {}, &[0]), vec![0]);

        // Untaken arm out of domain: x[2] = 2.0 > 0, so cond is true and taken
        // arm is log1p(2.0) (valid), while untaken arm is log1p(-2.0) (throws!).
        let bad_data = [0.25, -0.5, 2.0, -0.1, 3.0];
        assert_eq!(same_at_levels(&b, 0, &bad_data, &|_| {}, &[0]), vec![1]);
    }
}

/// Splits Cranelift text IR into `(block_name, trimmed_lines)` pairs.
fn clif_block_lines(clif: &str) -> Vec<(String, Vec<&str>)> {
    let mut blocks = Vec::new();
    let mut cur: Option<(String, Vec<&str>)> = None;
    for line in clif.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with("block") && trimmed.contains(':') {
            if let Some(prev) = cur.take() {
                blocks.push(prev);
            }
            let name = trimmed.split(['(', ':']).next().unwrap().to_string();
            cur = Some((name, Vec::new()));
        } else if let Some((_, ref mut lines)) = cur {
            lines.push(trimmed);
        }
    }
    if let Some(prev) = cur {
        blocks.push(prev);
    }
    blocks
}

/// Finds the natural loop blocks containing `seed_idx` from actual CFG edges
/// (`jump`/`brif` targets) in `blocks`: returns the block indices reachable
/// backwards from the innermost backedge latch to its loop header (always
/// containing both the header and the latch).
fn clif_natural_loop_blocks(blocks: &[(String, Vec<&str>)], seed_idx: usize) -> Vec<usize> {
    use std::collections::{HashMap, HashSet};
    let name_to_idx: HashMap<&str, usize> = blocks
        .iter()
        .enumerate()
        .map(|(i, (name, _))| (name.as_str(), i))
        .collect();
    let mut succs: Vec<Vec<usize>> = vec![Vec::new(); blocks.len()];
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); blocks.len()];
    for (i, (_, lines)) in blocks.iter().enumerate() {
        for line in lines {
            if !(line.starts_with("jump ") || line.starts_with("brif ")) {
                continue;
            }
            for tok in line.split(|c: char| !c.is_ascii_alphanumeric() && c != '_') {
                if let Some(&dst) = name_to_idx.get(tok) {
                    if !succs[i].contains(&dst) {
                        succs[i].push(dst);
                        preds[dst].push(i);
                    }
                }
            }
        }
    }
    // Collect every backedge `(latch -> header)` (edge to a lower-or-equal
    // block index in RPO/layout order) whose natural loop contains `seed_idx`,
    // and pick the smallest (innermost) one.
    let mut best: Option<Vec<usize>> = None;
    for (latch, latch_succs) in succs.iter().enumerate() {
        for &header in latch_succs {
            if header > latch {
                continue;
            }
            let mut in_loop: HashSet<usize> = [header, latch].into_iter().collect();
            let mut stack = vec![latch];
            while let Some(cur) = stack.pop() {
                if cur == header {
                    continue;
                }
                for &p in &preds[cur] {
                    if in_loop.insert(p) {
                        stack.push(p);
                    }
                }
            }
            if in_loop.contains(&seed_idx) {
                let mut sorted: Vec<usize> = in_loop.into_iter().collect();
                sorted.sort_unstable();
                if best.as_ref().is_none_or(|b| sorted.len() < b.len()) {
                    best = Some(sorted);
                }
            }
        }
    }
    best.expect("expected natural loop containing seed block")
}

/// Regression test for single-body post-loop dirty flush and decoupled
/// `lazy_select` across:
/// - `trip = 0, 1, 2, 10` (verifying `trip == 0` leaves memory untouched),
/// - nested loops,
/// - conditional `If`-arm writes (both arm-only and loop+arm written slots),
/// - `>= 256`-op loop bodies (previously excluded by `PEEL_OPS = 256`).
#[test]
fn lazy_select_and_postloop_flush_without_peeling() {
    // 1. Single loop with lazy_select, conditional If-arm writes, and escaping
    //    scalar slots across trip = 0, 1, 2, 10.
    {
        let xs = [0.5, -1.25, 2.0, -0.75, 1.5, -0.25, 0.8, -1.1, 0.3, 1.2];
        let mut b = Builder::new();
        let fwd = b.begin_function();
        let x = b.arg(xs.len() as i32, 0);
        let nb = b.arg(1, xs.len() as u32);
        let lo = b.konst(0.0);
        let hi = b.extract(nb, lo);
        let z = b.konst(0.0);
        let one = b.konst(1.0);
        let mut arm_only = 0u32;
        let mut loop_and_arm = 0u32;
        let out = b.for_loop(lo, hi, &[z], |b, iv, c| {
            let xi = b.extract(x, iv);
            let pos = b.cmp(C_GT, xi, z);
            // Lazy select candidate: pure exp on each arm, non-escaping.
            let neg_xi = b.unary(U_NEG, xi);
            let ea = b.unary(U_EXP, xi);
            let eb = b.unary(U_EXP, neg_xi);
            let sel = b.select(pos, ea, eb);
            // Escaping scalar written unconditionally in the loop body.
            let uncond = b.binary(B_ADD, c[0], sel);
            loop_and_arm = uncond;
            // Conditional If-arm write to an escaping scalar.
            let r = b.if_else(
                pos,
                1,
                |b| {
                    let t = b.binary(B_MUL, xi, xi);
                    arm_only = t;
                    vec![b.binary(B_ADD, t, one)]
                },
                |b| vec![b.binary(B_ADD, xi, one)],
            );
            vec![b.binary(B_ADD, uncond, r[0])]
        });
        b.target_add(out[0]);
        // Second function reads `arm_only` and `loop_and_arm` so neither is
        // loop-local and both must be flushed to `vals`.
        let second = b.begin_function();
        b.target_add(arm_only);
        b.target_add(loop_and_arm);
        b.entries[0] = fwd;
        b.entries[1] = second;

        let slr = b.serialize(&offsets());
        let m = crate::slr1::decode(&slr).unwrap();
        let clif = crate::lower::function_clif(&m, fwd, 2).unwrap();
        // Only one copy of the loop body (two exp callouts total: one per arm
        // of the single lazy_select, NOT four from peeling).
        let exp_calls = clif_block_lines(&clif)
            .iter()
            .filter(|(name, _)| !name.contains("cold"))
            .flat_map(|(_, lines)| lines.iter())
            .filter(|l| l.contains("call_indirect sig0,"))
            .count();
        assert_eq!(
            exp_calls, 2,
            "expected 2 exp callouts (single lazy_select body):\n{clif}"
        );

        let table = callouts();
        let j2 = jit(&slr, 2);
        for trip in [0i64, 1, 2, 10] {
            let mut data = xs.to_vec();
            data.push((trip - 1) as f64);
            assert_eq!(same_at_levels(&b, 0, &data, &|_| {}, &[0, 1]), vec![0, 0]);
            if trip == 0 {
                // Verify trip == 0 does NOT overwrite pre-existing memory.
                let mut t = TestFrame::new(&b, 0, data, &table);
                let arm_slot = b.types[arm_only as usize].2 as usize;
                let la_slot = b.types[loop_and_arm as usize].2 as usize;
                t.vals[arm_slot] = 42.5;
                t.vals[la_slot] = -99.25;
                assert_eq!(t.run(&j2, 0), 0);
                assert_eq!(t.vals[arm_slot], 42.5);
                assert_eq!(t.vals[la_slot], -99.25);
            }
        }
    }

    // 2. Nested loops with lazy_select and escaping dirty scalar: single body,
    //    zero in-loop stores for the inner loop's dirty promoted scalar.
    {
        let xs = [0.5, -1.25, 2.0, -0.75];
        let mut b = Builder::new();
        let fwd = b.begin_function();
        let x = b.arg(xs.len() as i32, 0);
        let nb = b.arg(1, xs.len() as u32);
        let lo = b.konst(0.0);
        let hi = b.extract(nb, lo);
        let z = b.konst(0.0);
        let mut inner_esc = 0u32;
        let out = b.for_loop(lo, hi, &[z], |b, iv, c| {
            let xi = b.extract(x, iv);
            let inner = b.for_loop(lo, hi, &[c[0]], |b, jv, d| {
                let xj = b.extract(x, jv);
                let prod = b.binary(B_MUL, xi, xj);
                let pos = b.cmp(C_GT, prod, z);
                let neg_p = b.unary(U_NEG, prod);
                let ea = b.unary(U_EXP, prod);
                let eb = b.unary(U_EXP, neg_p);
                let sel = b.select(pos, ea, eb);
                let acc = b.binary(B_ADD, d[0], sel);
                inner_esc = acc;
                vec![acc]
            });
            vec![inner[0]]
        });
        b.target_add(out[0]);
        let second = b.begin_function();
        b.target_add(inner_esc);
        b.entries[0] = fwd;
        b.entries[1] = second;

        let slr = b.serialize(&offsets());
        let m = crate::slr1::decode(&slr).unwrap();
        let clif = crate::lower::function_clif(&m, fwd, 2).unwrap();
        assert_eq!(
            clif.matches("fmul ").count(),
            1,
            "nested loop must not duplicate inner body:\n{clif}"
        );
        // Every block in the inner natural loop (found via real CFG edges,
        // including header and latch) must have zero stores; the store lives
        // on after_loop.
        let blocks = clif_block_lines(&clif);
        let fmul_idx = blocks
            .iter()
            .position(|(_, lines)| lines.iter().any(|l| l.contains("fmul ")))
            .expect("inner loop fmul block");
        let loop_blks = clif_natural_loop_blocks(&blocks, fmul_idx);
        assert!(
            loop_blks.len() >= 2,
            "expected natural loop with header and latch, got {loop_blks:?}:\n{clif}"
        );
        for &bi in &loop_blks {
            let (name, lines) = &blocks[bi];
            assert!(
                !lines.iter().any(|l| l.starts_with("store")),
                "inner loop block {name} must have zero in-loop stores:\n{clif}"
            );
        }
        for trip in [0i64, 1, 2, 4] {
            let mut data = xs.to_vec();
            data.push((trip - 1) as f64);
            assert_eq!(same_at_levels(&b, 0, &data, &|_| {}, &[0, 1]), vec![0, 0]);
        }
    }

    // 3. Large (>= 256-op) loop body: single body (no duplication), lazy_select
    //    still active, zero in-loop stores for dirty promoted scalar.
    {
        let xs = [0.25, -0.5, 0.75, -0.1, 0.4, -0.6];
        let mut b = Builder::new();
        let fwd = b.begin_function();
        let x = b.arg(xs.len() as i32, 0);
        let nb = b.arg(1, xs.len() as u32);
        let lo = b.konst(0.0);
        let hi = b.extract(nb, lo);
        let z = b.konst(0.0);
        let c_small = b.konst(0.001);
        let mut esc = 0u32;
        let out = b.for_loop(lo, hi, &[z], |b, iv, c| {
            let xi = b.extract(x, iv);
            let mut acc = xi;
            // 260 ops in the loop body (>= old PEEL_OPS = 256).
            for _ in 0..260 {
                acc = b.binary(B_ADD, acc, c_small);
            }
            let pos = b.cmp(C_GT, acc, z);
            let neg_a = b.unary(U_NEG, acc);
            let ea = b.unary(U_EXP, acc);
            let eb = b.unary(U_EXP, neg_a);
            let sel = b.select(pos, ea, eb);
            let next = b.binary(B_ADD, c[0], sel);
            esc = next;
            vec![next]
        });
        b.target_add(out[0]);
        let second = b.begin_function();
        b.target_add(esc);
        b.entries[0] = fwd;
        b.entries[1] = second;

        let slr = b.serialize(&offsets());
        let m = crate::slr1::decode(&slr).unwrap();
        let clif = crate::lower::function_clif(&m, fwd, 2).unwrap();
        // Single copy of the 260-op chain (260 + 1 = 261 fadds, not 522).
        let fadds = clif.matches("fadd ").count();
        assert!(
            fadds <= 265,
            "expected single copy of >=256-op loop body, got {fadds} fadds"
        );
        // lazy_select splits the two exp callouts into separate blocks.
        let blocks = clif_block_lines(&clif);
        let call_blocks: Vec<_> = blocks
            .iter()
            .filter(|(_, lines)| lines.iter().any(|l| l.contains("call_indirect sig0,")))
            .collect();
        assert_eq!(
            call_blocks.len(),
            2,
            "expected lazy_select to place the 2 exp callouts in separate blocks:\n{clif}"
        );
        // Every block in the >=256-op natural loop CFG (including header and
        // latch) must have zero in-loop stores.
        let body_idx = blocks
            .iter()
            .position(|(_, lines)| lines.iter().filter(|l| l.contains("fadd ")).count() > 200)
            .expect("loop body block");
        let loop_blks = clif_natural_loop_blocks(&blocks, body_idx);
        assert!(
            loop_blks.len() >= 2,
            "expected natural loop with header and latch, got {loop_blks:?}"
        );
        for &bi in &loop_blks {
            let (name, lines) = &blocks[bi];
            assert!(
                !lines.iter().any(|l| l.starts_with("store")),
                "expected zero in-loop stores in >=256-op loop block {name}"
            );
        }

        for trip in [0i64, 1, 2, 6] {
            let mut data = xs.to_vec();
            data.push((trip - 1) as f64);
            assert_eq!(same_at_levels(&b, 0, &data, &|_| {}, &[0, 1]), vec![0, 0]);
        }
    }
}

// ---- the Jacobian entry ----------------------------------------------------

const OP_ADJ_READ: u16 = 37;
const OP_ADJ_ACCUM: u16 = 35;

/// f(p) = [p0 * p1, p0 * p0, p1] over p = [p0, p1]: a forward without a
/// tape and a multi-sweep backward that reads each result's adjoint. Its
/// rows run through the Jacobian entry and, as the runtime ran them
/// before, through one backward entry call per row from an all-zero
/// adjoint array.
fn jacobian_pair(zero: Option<Vec<(i64, i64)>>) -> (Builder, i64) {
    let mut b = Builder::new();
    let fwd = b.begin_function();
    let p = b.vec(2);
    let i0 = b.konst(0.0);
    let i1 = b.konst(1.0);
    let p0 = b.extract(p, i0);
    let p1 = b.extract(p, i1);
    let y0 = b.binary(B_MUL, p0, p1);
    let y1 = b.binary(B_MUL, p0, p0);
    let y2 = b.emit1(op::RESHAPE, 0, &[p1], 1);
    b.functions[fwd as usize].params = vec![p];
    b.functions[fwd as usize].results = vec![y0, y1, y2];
    let bwd = b.begin_function();
    let s0 = b.emit1(OP_ADJ_READ, 0, &[y0], 1);
    let s1 = b.emit1(OP_ADJ_READ, 0, &[y1], 1);
    let s2 = b.emit1(OP_ADJ_READ, 0, &[y2], 1);
    // d/dp0 = s0 * p1 + 2 * s1 * p0, d/dp1 = s0 * p0 + s2.
    let a = b.binary(B_MUL, s0, p1);
    let two = b.konst(2.0);
    let t = b.binary(B_MUL, s1, p0);
    let c = b.binary(B_MUL, two, t);
    let g0 = b.binary(B_ADD, a, c);
    let d = b.binary(B_MUL, s0, p0);
    let g1 = b.binary(B_ADD, d, s2);
    b.emit(OP_ADJ_ACCUM, A_INDEX, 0, &[p, g0, i0], &[], 0, 0, 0);
    b.emit(OP_ADJ_ACCUM, A_INDEX, 0, &[p, g1, i1], &[], 0, 0, 0);
    b.functions[bwd as usize].params = vec![p];
    b.cells(bwd, &[y2, p, y0, y1]);
    let (cells, map, n_adj) = {
        let f = &b.functions[bwd as usize];
        (f.cells.clone(), f.val_to_cell.clone(), f.n_adj)
    };
    let fr = &mut b.functions[fwd as usize];
    fr.cells = cells;
    fr.val_to_cell = map;
    fr.n_adj = n_adj;
    b.multi_sweep = vec![false, true];
    b.entries[0] = fwd;
    b.entries[1] = bwd;
    b.jacobian = zero;
    (b, n_adj)
}

#[test]
fn jacobian_entry_matches_one_sweep_per_row() {
    let (b, n_adj) = jacobian_pair(Some(vec![(0, 5)]));
    let off = offsets();
    let slr = b.serialize(&off);
    let table = callouts();
    let p = [0.75, -1.5];
    let cell = |v: u32| b.functions[1].cells[b.functions[1].val_to_cell[v as usize] as usize];
    let p_cell = cell(b.functions[0].params[0]);
    for level in [0, 2] {
        let j = jit(&slr, level);
        // One backward per row, each from zero, through exec_run.
        let mut t = TestFrame::new(&b, n_adj, Vec::new(), &table);
        t.vals[0..2].copy_from_slice(&p);
        assert_eq!(t.run(&j, 0), 0);
        let mut want = Vec::new();
        for &y in &b.functions[0].results.clone() {
            t.adj.iter_mut().for_each(|a| *a = 0.0);
            t.adj[cell(y) as usize] = 1.0;
            assert_eq!(t.run(&j, 1), 0);
            want.extend_from_slice(&t.adj[p_cell as usize..p_cell as usize + 2]);
        }
        assert_eq!(want, vec![-1.5, 0.75, 1.5, 0.0, 0.0, 1.0]);
        // The entry refuses exec_run: it needs its io.
        assert_eq!(t.run(&j, ENTRY_JACOBIAN as u32), crate::EXEC_ERR_INVALID);
        // The Jacobian entry, from dirty values and adjoints, into padded
        // rows with the results.
        let mut u = TestFrame::new(&b, n_adj, Vec::new(), &table);
        u.vals.iter_mut().for_each(|v| *v = 5.0);
        u.adj.iter_mut().for_each(|a| *a = 9.0);
        u.f.lp = 3.0;
        let mut results = [0.0; 3];
        let mut rows = [7.0; 9];
        let cols = [rows.as_mut_ptr()];
        let strides = [3i64];
        let inputs = [p.as_ptr()];
        let io = [
            inputs.as_ptr() as usize,
            results.as_mut_ptr() as usize,
            cols.as_ptr() as usize,
            strides.as_ptr() as usize,
        ];
        let (mut f, mut base) = (std::ptr::null(), std::ptr::null());
        let rc = unsafe {
            crate::stanli_jit_exec_entry(j.exec, ENTRY_JACOBIAN as u32, &mut f, &mut base)
        };
        assert_eq!(rc, 0);
        let entry: extern "C" fn(*mut u8, *const u8, *const usize) -> i32 =
            unsafe { std::mem::transmute(f) };
        let rc = entry(&mut *u as *mut TestFrame as *mut u8, base, io.as_ptr());
        assert_eq!(rc, 0);
        assert_eq!(results, [-1.125, 0.5625, -1.5]);
        assert_eq!(u.vals[0..2], p);
        assert_eq!((u.f.lp, u.f.lp_adj, u.f.mode), (0.0, 0.0, 0));
        for r in 0..3 {
            assert_eq!(rows[3 * r..3 * r + 2], want[2 * r..2 * r + 2], "row {r}");
            assert_eq!(rows[3 * r + 2], 7.0, "padding of row {r}");
        }
    }
}

#[test]
fn jacobian_requests_are_checked() {
    let off = offsets();
    let opt = Options {
        abi_version: ABI_VERSION,
        flags: 0,
        opt_level: 1,
        reserved: 0,
    };
    let compile = |b: &Builder| {
        let slr = b.serialize(&off);
        let mut code: Code = crate::empty_code();
        let rc = unsafe {
            crate::stanli_jit_compile(
                slr.as_ptr(),
                slr.len(),
                &opt,
                &mut code,
                std::ptr::null_mut(),
                0,
            )
        };
        let has = code.entry_offset[ENTRY_JACOBIAN] != crate::NO_ENTRY;
        unsafe { crate::stanli_jit_code_free(&mut code) };
        (rc, has)
    };
    assert_eq!(compile(&jacobian_pair(None).0), (0, false));
    assert_eq!(compile(&jacobian_pair(Some(vec![(0, 5)])).0), (0, true));
    for bad in [
        vec![(0, 6)],
        vec![(2, 2)],
        vec![(3, 5), (0, 2)],
        vec![(-1, 2)],
    ] {
        assert_eq!(compile(&jacobian_pair(Some(bad)).0).0, crate::ERR_BAD_IR);
    }
    let (mut single, _) = jacobian_pair(Some(vec![(0, 5)]));
    single.multi_sweep = vec![false, false];
    assert_eq!(compile(&single).0, crate::ERR_BAD_IR);
}

// ---- Core stage decode enforcement -----------------------------------------

/// A buffer of the previous SLR1 version is refused at decode, before any
/// of its sites are read: version 6 added the layout of several runtime
/// ranges on one kernel site.
#[test]
fn previous_slr1_version_rejected_at_decode() {
    let mut slr = kernel_calls(1, false).serialize(&offsets());
    assert!(crate::slr1::decode(&slr).is_ok());
    slr[4..8].copy_from_slice(&(SLR1_VERSION - 1).to_le_bytes());
    let (code, msg) = crate::slr1::decode(&slr).expect_err("an old version must fail");
    assert_eq!(code, crate::ERR_BAD_ABI);
    assert!(
        msg.contains(&format!("SLR1 version {}", SLR1_VERSION - 1)),
        "got: {msg}"
    );
}

/// How `ranged_site` breaks the layout of a kernel site of runtime ranges.
#[derive(Clone, Copy, PartialEq)]
enum RangeDefect {
    None,
    NoRange,
    PastExtent,
    DynamicOutput,
    Arity,
    SiteArity,
    VectorBound,
    OneElementBound,
    VectorResult,
    OneElementResult,
    Variant,
    BackwardArity,
    BackwardEmptySavedBound,
    BackwardOneElementSavedBound,
    BackwardNoResultPair,
    BackwardOneElementResult,
}

/// A kernel of two runtime ranges as the runtime serializes it: inputs a
/// and b, then two bounds per range, and a backward call over the inputs
/// and their primal copies. `dot` makes it a SITE_RANGED_DOT site.
fn ranged_site(defect: RangeDefect, dot: bool) -> Builder {
    use crate::slr1_gen::call;
    let mut b = Builder::new();
    b.sites = vec![SiteRec {
        opcode: if dot { crate::slr1::SITE_RANGED_DOT } else { 0 },
        adjoint_mask: 0x3,
        dyn_lengths: match defect {
            RangeDefect::NoRange => crate::slr1_gen::DYN_RANGE,
            RangeDefect::DynamicOutput => 0x43 | crate::slr1_gen::DYN_RANGE,
            _ => 0x3 | crate::slr1_gen::DYN_RANGE,
        },
        dyn_extent_in: if defect == RangeDefect::PastExtent {
            1
        } else {
            2
        },
        dyn_capacity: 5,
        variant: if defect == RangeDefect::Variant { 1 } else { 0 },
        n_in: if defect == RangeDefect::SiteArity {
            5
        } else {
            0
        },
        ..Default::default()
    }];
    let fwd = b.begin_function();
    let x = b.arg(5, 0);
    let y = b.arg(4, 1);
    let mut ins = vec![x, y];
    for k in 0..4 {
        ins.push(b.konst(1.0 + (k % 2) as f64));
    }
    match defect {
        RangeDefect::VectorBound => ins[5] = b.konst_vec(&[1.0, 2.0]),
        RangeDefect::OneElementBound => ins[5] = b.konst_vec(&[1.0]),
        _ => {}
    }
    if defect == RangeDefect::Arity {
        ins.pop();
    }
    let out = match defect {
        RangeDefect::VectorResult => b.vec(2),
        RangeDefect::OneElementResult => b.vec(1),
        _ => b.scalar(),
    };
    b.emit(op::CALL_KERNEL, call::FORWARD, 0, &ins, &[out], 0, 0, 0);
    // The backward: the inputs, their primal copies, the output and its
    // adjoint.
    let mut saved = ins.clone();
    match defect {
        RangeDefect::BackwardEmptySavedBound => saved[4] = b.vec(0),
        RangeDefect::BackwardOneElementSavedBound => saved[4] = b.konst_vec(&[1.0]),
        _ => {}
    }
    let mut bwd = ins.clone();
    bwd.extend_from_slice(&saved);
    match defect {
        RangeDefect::BackwardNoResultPair => {}
        RangeDefect::BackwardOneElementResult => {
            let one = b.vec(1);
            bwd.extend_from_slice(&[out, one]);
        }
        _ => bwd.extend_from_slice(&[out, out]),
    }
    let law = if defect == RangeDefect::BackwardArity {
        5
    } else {
        6
    };
    b.emit(
        op::CALL_KERNEL,
        call::BACKWARD_READ,
        law,
        &bwd,
        &[],
        0,
        0,
        0,
    );
    b.entries[0] = fwd;
    b
}

/// The decoder checks every kernel call of a site of runtime ranges: its
/// range mask, the site's serialized n_in and the call's arity of
/// dyn_extent_in + 2 bounds per range, scalar bounds and result (a vector
/// of one element is not a scalar), and a ranged dot's variant. A backward
/// call must also have scalar primal copies of its bounds and the pair of
/// its result and saved value. A malformed site is a clean ERR_BAD_IR,
/// never a read past the operands.
#[test]
fn malformed_dynamic_range_sites_rejected_at_decode() {
    for dot in [false, true] {
        let slr = ranged_site(RangeDefect::None, dot).serialize(&offsets());
        assert!(crate::slr1::decode(&slr).is_ok());
    }
    for (defect, want) in [
        (RangeDefect::NoRange, "flags no range"),
        (RangeDefect::PastExtent, "flags an input past dyn_extent_in"),
        (RangeDefect::DynamicOutput, "has a dynamic output"),
        (RangeDefect::Arity, "wrong number of inputs"),
        (RangeDefect::SiteArity, "site arity that is not"),
        (RangeDefect::VectorBound, "bound that is not a scalar"),
        (RangeDefect::OneElementBound, "bound that is not a scalar"),
        (RangeDefect::VectorResult, "result that is not a scalar"),
        (RangeDefect::OneElementResult, "result that is not a scalar"),
        (RangeDefect::Variant, "unsupported variant"),
        (RangeDefect::BackwardArity, "wrong number of inputs"),
        (
            RangeDefect::BackwardEmptySavedBound,
            "bound that is not a scalar",
        ),
        (
            RangeDefect::BackwardOneElementSavedBound,
            "bound that is not a scalar",
        ),
        (RangeDefect::BackwardNoResultPair, "wrong number of inputs"),
        (
            RangeDefect::BackwardOneElementResult,
            "result that is not a scalar",
        ),
    ] {
        let dot = defect == RangeDefect::Variant;
        let slr = ranged_site(defect, dot).serialize(&offsets());
        let (code, msg) = crate::slr1::decode(&slr).expect_err(want);
        assert_eq!(code, crate::ERR_BAD_IR, "{want}: {msg}");
        assert!(msg.contains(want), "{want}: got {msg}");
    }
}

#[test]
fn non_core_ops_rejected_at_decode() {
    // OpKind::Copy must be rejected in Core stage.
    {
        let mut b = Builder::new();
        let fwd = b.begin_function();
        let x = b.arg(2, 0);
        let _y = b.emit1(op::COPY, 0, &[x], 2);
        b.entries[0] = fwd;
        let slr = b.serialize(&offsets());
        let (code, msg) = crate::slr1::decode(&slr).expect_err("Copy must fail Core decode");
        assert_eq!(code, crate::ERR_BAD_IR);
        assert!(msg.contains("Core"), "got: {msg}");
    }
    // OpKind::Reduce must be rejected in Core stage.
    {
        let mut b = Builder::new();
        let fwd = b.begin_function();
        let x = b.arg(4, 0);
        let y = b.scalar();
        b.emit(op::REDUCE, 3, 0, &[x], &[y], 0, 0, 0);
        b.entries[0] = fwd;
        let slr = b.serialize(&offsets());
        let (code, msg) = crate::slr1::decode(&slr).expect_err("Reduce must fail Core decode");
        assert_eq!(code, crate::ERR_BAD_IR);
        assert!(msg.contains("Core"), "got: {msg}");
    }
    // AdjMode::ReduceRule must be rejected in Core stage.
    {
        let mut b = Builder::new();
        let bwd = b.begin_function();
        let x = b.arg(4, 0);
        let y = b.konst(1.0);
        let t = b.konst(0.5);
        b.emit(
            op::ADJ_ACCUM,
            crate::slr1_gen::adj::REDUCE_RULE,
            0,
            &[x, x, y, t],
            &[],
            0,
            0,
            3,
        );
        b.cells(bwd, &[x]);
        b.entries[1] = bwd;
        let slr = b.serialize(&offsets());
        let (code, msg) = crate::slr1::decode(&slr).expect_err("ReduceRule must fail Core decode");
        assert_eq!(code, crate::ERR_BAD_IR);
        assert!(msg.contains("Core"), "got: {msg}");
    }
}

/// The process token is stable within a process and differs in a forked
/// child, which is how the runtime tells that a compile started by the
/// parent's worker thread will never finish in the child.
#[test]
fn process_token_changes_in_a_fork_child() {
    let t = crate::stanli_jit_process_token();
    assert_ne!(t, 0);
    assert_eq!(crate::stanli_jit_process_token(), t);
    #[cfg(unix)]
    unsafe {
        let pid = libc::fork();
        assert!(pid >= 0);
        if pid == 0 {
            let child = crate::stanli_jit_process_token();
            libc::_exit(if child != t && child != 0 { 0 } else { 1 });
        }
        let mut status = 0;
        assert_eq!(libc::waitpid(pid, &mut status, 0), pid);
        assert!(libc::WIFEXITED(status) && libc::WEXITSTATUS(status) == 0);
    }
}

// ---- loops that call kernels -------------------------------------------------

static mut SEEN_SLOT: usize = 0;

extern "C" fn cb_kernel_peek(_: *mut u8, _: *mut u8, frame: *mut u8) -> i32 {
    let t = tf(frame);
    // SAFETY: the test sets SEEN_SLOT to a slot of the frame's vals.
    let at = unsafe { SEEN_SLOT };
    let v = t.vals[at];
    t.errors.push(format!("{v}"));
    0
}

/// A loop whose body calls a kernel keeps the scalars that no kernel reads
/// in registers, as a light loop does: the kernel sees the slot of such a
/// scalar as it was before the loop.
#[test]
fn a_loop_that_calls_a_kernel_keeps_scalars_in_registers() {
    let mut b = Builder::new();
    b.sites = vec![SiteRec::default()];
    let fwd = b.begin_function();
    let x = b.arg(1, 0);
    let zero = b.konst(0.0);
    let two = b.konst(2.0);
    let three = b.konst(3.0);
    let mut kept = 0;
    let ys = b.for_loop(zero, two, &[zero], |b, i, carried| {
        let s = b.binary(B_ADD, carried[0], i);
        kept = s;
        let y = b.scalar();
        b.emit(op::CALL_KERNEL, 0, 0, &[x], &[y], 0, 0, 0);
        let t = b.binary(B_MUL, s, three);
        vec![t]
    });
    b.target_add(ys[0]);
    b.entries[0] = fwd;
    unsafe { SEEN_SLOT = b.types[kept as usize].2 as usize };
    let mut table = callouts();
    table[fns::CALL_KERNEL as usize] =
        cb_kernel_peek as extern "C" fn(*mut u8, *mut u8, *mut u8) -> i32 as usize;
    let j = jit(&b.serialize(&offsets()), 2);
    let mut t = TestFrame::new(&b, 0, vec![1.0], &table);
    assert_eq!(t.run(&j, 0), 0);
    assert_eq!(t.errors, vec!["0", "0", "0"]);
    // s takes 0, 1 and 5 over the trips, and t is three times s.
    assert_eq!(t.f.lp, 15.0);
}

// ---- compensated folds ---------------------------------------------------------

const K_COMPENSATED: u8 = 1 << 5;

/// The interpreter's fold_add (stanlir_interp.cpp).
fn fold_add(c: &mut f64, x: f64, e: &mut f64) {
    let s = *c + x;
    let x_part = s - *c;
    let err = (*c - (s - x_part)) + (x - x_part);
    if s.is_finite() {
        *e += err;
    }
    *c = s;
}

/// A kCompensated AdjAccum in a loop adds each term to the cell with Knuth's
/// two-sum and the rounding error to the cell's compensation cell; a
/// kCompensated TargetAdd does the same with lp and lp_comp, and the
/// function adds lp_comp to lp when it returns, giving lp_comp back the
/// value it had on entry.
#[test]
fn compensated_folds_match_the_interpreter() {
    const N: usize = 64;
    // A large first term and small ones that a plain sum drops.
    let data: Vec<f64> = noise(5, N)
        .iter()
        .enumerate()
        .map(|(k, v)| if k == 0 { 1e16 } else { 1.0 + 0.25 * v })
        .collect();
    let mut b = Builder::new();
    let fwd = b.begin_function();
    let d = b.arg(N as i32, 0);
    let zero = b.konst(0.0);
    let last = b.konst((N - 1) as f64);
    b.for_loop(zero, last, &[], |b, i, _| {
        let x = b.extract(d, i);
        b.target_add(x);
        b.ops.last_mut().unwrap().flags = K_COMPENSATED;
        vec![]
    });
    let bwd = b.begin_function();
    let s = b.scalar();
    let sc = b.scalar();
    let d2 = b.arg(N as i32, 0);
    let z2 = b.konst(0.0);
    let l2 = b.konst((N - 1) as f64);
    b.for_loop(z2, l2, &[], |b, i, _| {
        let x = b.extract(d2, i);
        b.adj(A_WHOLE, &[s, x]);
        b.ops.last_mut().unwrap().flags = K_COMPENSATED;
        vec![]
    });
    b.cells(bwd, &[s, sc]);
    b.functions[bwd as usize].comp = vec![1, NONE];
    b.entries[0] = fwd;
    b.entries[1] = bwd;
    let n_adj = b.functions[bwd as usize].n_adj;
    let (mut c, mut e) = (0.0, 0.0);
    for &x in &data {
        fold_add(&mut c, x, &mut e);
    }
    // The cell and its compensation enter the loop with values that an
    // enclosing loop left there: a scalar compensation that lives in a
    // register across the loop starts from memory.
    let (c0, e0) = (2.0, 0.125);
    let (mut cb, mut eb) = (c0, e0);
    for &x in &data {
        fold_add(&mut cb, x, &mut eb);
    }
    let j = jit(&b.serialize(&offsets()), 2);
    let table = callouts();
    let mut t = TestFrame::new(&b, n_adj, data.clone(), &table);
    t.f.lp_comp = 0.25;
    assert_eq!(t.run(&j, 0), 0);
    assert_eq!(t.f.lp.to_bits(), (c + e).to_bits());
    assert_eq!(t.f.lp_comp, 0.25);
    t.adj[0] = c0;
    t.adj[1] = e0;
    assert_eq!(t.run(&j, 1), 0);
    assert_eq!(t.adj[0].to_bits(), cb.to_bits());
    assert_eq!(t.adj[1].to_bits(), eb.to_bits());
    assert_ne!(c + e, data.iter().sum::<f64>(), "the data should round");
}

/// A kCompensated Binary or Ternary rule whose active operand is a scalar
/// broadcast over a long seed (the adjoint of `b * x[n]` for a scalar
/// parameter `b`) adds one term per element to the same cell. The cell and
/// its compensation then stay in registers for the whole loop, as the
/// interpreter's vm_adj_fma_fold keeps them: the loop stores nothing, and
/// the result has the interpreter's bits (fold_add of each term in element
/// order, from the values that the cell and compensation had on entry).
#[test]
fn folded_broadcast_scalar_rules_keep_the_cell_in_registers() {
    use crate::slr1_gen::{ternary, K_COMPENSATED, RULE_NEG_PRODUCT};
    const N: usize = 40;
    // Terms of mixed size that a plain sum rounds, and one that makes the
    // running sum infinite in the last case.
    let xs: Vec<f64> = noise(11, N).iter().map(|v| 0.75 + v).collect();
    let seed: Vec<f64> = noise(12, N).iter().map(|v| 1.0 + 0.5 * v).collect();
    let cv: Vec<f64> = noise(13, N).to_vec();
    #[derive(Clone, Copy, Default)]
    struct Case {
        name: &'static str,
        ternary: bool,
        neg: bool,
        // The scalar is both product operands (a * a + c).
        square: bool,
        // The addend's vector cell is active too, without compensation.
        with_c: bool,
        cell0: f64,
        comp0: f64,
        huge: bool,
    }
    let fma = Case {
        name: "fma",
        ternary: true,
        cell0: 1e16,
        ..Default::default()
    };
    let cases = [
        fma,
        Case {
            name: "fma neg",
            neg: true,
            cell0: 3.5,
            comp0: 0.125,
            ..fma
        },
        Case {
            name: "fma square",
            square: true,
            cell0: -2.0,
            comp0: 1e-3,
            ..fma
        },
        Case {
            name: "fma with c",
            with_c: true,
            cell0: 7.0,
            comp0: -0.5,
            ..fma
        },
        Case {
            name: "mul",
            ternary: false,
            comp0: 0.25,
            ..fma
        },
        Case {
            name: "mul overflow",
            ternary: false,
            cell0: f64::MAX,
            comp0: 0.5,
            huge: true,
            ..fma
        },
    ];
    for c in &cases {
        let mut data = xs.clone();
        if c.huge {
            data[N / 2] = f64::MAX;
        }
        let av = 1.25;
        data.extend_from_slice(&seed);
        data.extend_from_slice(&cv);
        data.push(av);
        let mut b = Builder::new();
        let fwd = b.begin_function();
        let x = b.arg(N as i32, 0);
        let s = b.arg(N as i32, N as u32);
        let cc = b.arg(N as i32, 2 * N as u32);
        let a = b.arg(1, 3 * N as u32);
        let y = b.arg(N as i32, 0);
        let comp_slot = b.scalar();
        if c.ternary {
            let bv = if c.square { a } else { x };
            let mut aux = (ternary::FMA as u32) | (1 << 16);
            if c.square {
                aux |= 1 << 17;
            }
            if c.with_c {
                aux |= 1 << 18;
            }
            if c.neg {
                aux |= RULE_NEG_PRODUCT;
            }
            b.emit(
                op::ADJ_ACCUM,
                adj::TERNARY_RULE,
                0,
                &[a, bv, cc, a, bv, cc, y, s],
                &[],
                0,
                0,
                aux,
            );
        } else {
            b.emit(
                op::ADJ_ACCUM,
                adj::BINARY_RULE,
                0,
                &[a, x, a, x, y, s],
                &[],
                0,
                0,
                (bin::MUL as u32) | (1 << 16),
            );
        }
        b.ops.last_mut().unwrap().flags |= K_COMPENSATED;
        if c.with_c {
            b.cells(fwd, &[a, comp_slot, cc]);
            b.functions[0].comp = vec![1, NONE, NONE];
        } else {
            b.cells(fwd, &[a, comp_slot]);
            b.functions[0].comp = vec![1, NONE];
        }
        b.entries[0] = fwd;
        let slr = b.serialize(&offsets());

        // The interpreter's order: for each element, the terms of the
        // active cells in operand order.
        let (mut cell, mut comp) = (c.cell0, c.comp0);
        let mut cvec = vec![0.0; N];
        for n in 0..N {
            let t = data[N + n];
            let other = if c.square { av } else { data[n] };
            let p = t * other;
            let term = if c.neg { -0.0 - p } else { -0.0 + p };
            fold_add(&mut cell, term, &mut comp);
            if c.square {
                let p = t * av;
                let term = if c.neg { -0.0 - p } else { -0.0 + p };
                fold_add(&mut cell, term, &mut comp);
            }
            if c.with_c {
                cvec[n] += t;
            }
        }
        if c.huge {
            assert!(cell.is_infinite(), "{}: the sum should overflow", c.name);
        }
        for level in 0..=2 {
            let j = jit(&slr, level);
            let table = callouts();
            let mut t = TestFrame::new(&b, b.functions[0].n_adj, data.clone(), &table);
            t.adj[0] = c.cell0;
            t.adj[1] = c.comp0;
            assert_eq!(t.run(&j, 0), 0);
            assert_eq!(
                t.adj[0].to_bits(),
                cell.to_bits(),
                "{} cell O{level}",
                c.name
            );
            assert_eq!(
                t.adj[1].to_bits(),
                comp.to_bits(),
                "{} comp O{level}",
                c.name
            );
            if c.with_c {
                for n in 0..N {
                    assert_eq!(
                        t.adj[2 + n].to_bits(),
                        cvec[n].to_bits(),
                        "{} c[{n}]",
                        c.name
                    );
                }
            }
        }
        if c.with_c {
            continue; // the addend's vector cell takes a store per element
        }
        let m = crate::slr1::decode(&slr).unwrap();
        let clif = crate::lower::function_clif(&m, fwd, 2).unwrap();
        let blocks = clif_block_lines(&clif);
        let at = blocks
            .iter()
            .position(|(_, ls)| ls.iter().any(|l| l.contains("fmul")))
            .expect("a block with the product");
        let body = clif_natural_loop_blocks(&blocks, at);
        let stores: Vec<&str> = body
            .iter()
            .flat_map(|&k| blocks[k].1.iter().copied())
            .filter(|l| l.contains("store"))
            .collect();
        assert!(
            stores.is_empty(),
            "{}: stores in the fold loop: {stores:?}\n{clif}",
            c.name
        );
    }

    // SelectRoute into a scalar folded cell: the seed's elements whose
    // condition is set, folded in element order.
    let cnd: Vec<f64> = (0..N).map(|n| (n % 3 != 1) as u8 as f64).collect();
    let mut data = cnd.clone();
    data.extend_from_slice(&seed);
    let mut b = Builder::new();
    let fwd = b.begin_function();
    let cv = b.arg(N as i32, 0);
    let s = b.arg(N as i32, N as u32);
    let a = b.scalar();
    let comp_slot = b.scalar();
    b.emit(
        op::ADJ_ACCUM,
        adj::SELECT_ROUTE,
        0,
        &[a, cv, s],
        &[],
        0,
        0,
        1,
    );
    b.ops.last_mut().unwrap().flags |= K_COMPENSATED;
    b.cells(fwd, &[a, comp_slot]);
    b.functions[0].comp = vec![1, NONE];
    b.entries[0] = fwd;
    let slr = b.serialize(&offsets());
    let (mut cell, mut comp) = (1e16, 0.375);
    for n in (0..N).filter(|&n| cnd[n] != 0.0) {
        fold_add(&mut cell, -0.0 + seed[n], &mut comp);
    }
    for level in 0..=2 {
        let j = jit(&slr, level);
        let table = callouts();
        let mut t = TestFrame::new(&b, b.functions[0].n_adj, data.clone(), &table);
        t.adj[0] = 1e16;
        t.adj[1] = 0.375;
        assert_eq!(t.run(&j, 0), 0);
        assert_eq!(t.adj[0].to_bits(), cell.to_bits(), "select cell O{level}");
        assert_eq!(t.adj[1].to_bits(), comp.to_bits(), "select comp O{level}");
    }
}

/// A broadcast scalar's cell is held in a register only when nothing else
/// that the loop writes overlaps it or its compensation. Two layouts that
/// share memory between a scalar cell and a vector cell must keep every
/// addition: a vector cell that starts at the scalar's cell, and a vector
/// cell that covers the scalar's compensation.
#[test]
fn held_cells_keep_the_additions_of_overlapping_cells() {
    use crate::slr1_gen::{ternary, K_COMPENSATED};
    const N: usize = 6;
    let (av, bv) = (2.0, 3.0);
    for compensated in [false, true] {
        let mut data = vec![bv; N];
        data.extend_from_slice(&[1.0; N]);
        data.push(av);
        let mut b = Builder::new();
        let fwd = b.begin_function();
        let x = b.arg(N as i32, 0);
        let s = b.arg(N as i32, N as u32);
        let a = b.arg(1, 2 * N as u32);
        let y = b.arg(N as i32, 0);
        // The scalar's cell is adj[0] and the vector's adj[0..N) for the
        // Ternary rule; for the folded Binary rule the scalar's compensation
        // is adj[1] and the vector's cell adj[1..N+1).
        let vec_at;
        if compensated {
            let comp_slot = b.scalar();
            b.emit(
                op::ADJ_ACCUM,
                adj::BINARY_RULE,
                0,
                &[a, x, a, x, y, s],
                &[],
                0,
                0,
                (bin::MUL as u32) | (1 << 16) | (1 << 17),
            );
            b.ops.last_mut().unwrap().flags |= K_COMPENSATED;
            b.cells(fwd, &[a, comp_slot, x]);
            b.functions[0].comp = vec![1, NONE, NONE];
            vec_at = 1;
            b.functions[0].cells[2] = vec_at as i64;
            b.functions[0].n_adj = (N + 1) as i64;
        } else {
            let cc = b.arg(N as i32, 0);
            b.emit(
                op::ADJ_ACCUM,
                adj::TERNARY_RULE,
                0,
                &[a, x, cc, a, x, cc, y, s],
                &[],
                0,
                0,
                (ternary::FMA as u32) | (1 << 16) | (1 << 17),
            );
            b.cells(fwd, &[a, x]);
            vec_at = 0;
            b.functions[0].cells[1] = vec_at as i64;
            b.functions[0].n_adj = N as i64;
        }
        b.entries[0] = fwd;
        let slr = b.serialize(&offsets());
        // Element by element, the scalar's term and then the vector's.
        let mut want = vec![0.0; b.functions[0].n_adj as usize];
        for _ in 0..N {
            if compensated {
                let (mut c, mut e) = (want[0], want[1]);
                fold_add(&mut c, bv, &mut e);
                (want[0], want[1]) = (c, e);
            } else {
                want[0] += bv;
            }
        }
        for n in 0..N {
            want[vec_at + n] += av;
        }
        for level in 0..=2 {
            let j = jit(&slr, level);
            let table = callouts();
            let mut t = TestFrame::new(&b, b.functions[0].n_adj, data.clone(), &table);
            assert_eq!(t.run(&j, 0), 0);
            assert_eq!(t.adj, want, "compensated {compensated}, level {level}");
        }
    }
}

/// The same folds inside an outer loop, which promotes the scalar's cell,
/// its compensation and its value, with a call (log) after the fold loop,
/// as at the top level of a gradient between kernel calls. A promoted
/// slot's variable lives across that call, in a spill slot when float
/// registers run short, so a fold loop that used it directly would reload
/// and store the sum from that slot on every trip. The loop instead takes
/// its own variables for the slots, stores nothing, and stores the cell
/// and compensation once after it, ahead of the call. The
/// forward loop and the fold loop, which only read the scalar, each take
/// their own copy of it.
#[test]
fn folded_rules_copy_promoted_slots_around_the_loop() {
    use crate::slr1_gen::{ternary, K_COMPENSATED};
    const N: usize = 40;
    const TRIPS: usize = 3;
    let xs: Vec<f64> = noise(21, N).iter().map(|v| 0.75 + v).collect();
    let seed: Vec<f64> = noise(22, N).iter().map(|v| 1.0 + 0.5 * v).collect();
    for binary in [false, true] {
        let mut data = xs.clone();
        data.extend_from_slice(&seed);
        data.push(1.25);
        let mut b = Builder::new();
        let fwd = b.begin_function();
        let x = b.arg(N as i32, 0);
        let s = b.arg(N as i32, N as u32);
        let a = b.arg(1, 2 * N as u32);
        let comp_slot = b.scalar();
        let lo = b.konst(0.0);
        let hi = b.konst((TRIPS - 1) as f64);
        b.for_loop(lo, hi, &[], |b, _, _| {
            // A forward loop that reads the scalar: y = a * x + x.
            let y = b.emit1(op::TERNARY, ternary::FMA, &[a, x, x], N as i32);
            if binary {
                b.emit(
                    op::ADJ_ACCUM,
                    adj::BINARY_RULE,
                    0,
                    &[a, x, a, x, y, s],
                    &[],
                    0,
                    0,
                    (bin::MUL as u32) | (1 << 16),
                );
            } else {
                b.emit(
                    op::ADJ_ACCUM,
                    adj::TERNARY_RULE,
                    0,
                    &[a, x, x, a, x, x, y, s],
                    &[],
                    0,
                    0,
                    (ternary::FMA as u32) | (1 << 16),
                );
            }
            b.ops.last_mut().unwrap().flags |= K_COMPENSATED;
            let lg = b.unary(un::LOG, a);
            b.target_add(lg);
            vec![]
        });
        b.cells(fwd, &[a, comp_slot]);
        b.functions[0].comp = vec![1, NONE];
        b.entries[0] = fwd;
        let slr = b.serialize(&offsets());
        let what = if binary { "mul" } else { "fma" };

        let (mut cell, mut comp) = (1e16, 0.125);
        for _ in 0..TRIPS {
            for n in 0..N {
                fold_add(&mut cell, -0.0 + seed[n] * xs[n], &mut comp);
            }
        }
        for level in 0..=2 {
            let j = jit(&slr, level);
            let table = callouts();
            let mut t = TestFrame::new(&b, b.functions[0].n_adj, data.clone(), &table);
            t.adj[0] = 1e16;
            t.adj[1] = 0.125;
            assert_eq!(t.run(&j, 0), 0);
            assert_eq!(t.adj[0].to_bits(), cell.to_bits(), "{what} cell O{level}");
            assert_eq!(t.adj[1].to_bits(), comp.to_bits(), "{what} comp O{level}");
        }

        let m = crate::slr1::decode(&slr).unwrap();
        let clif = crate::lower::function_clif(&m, fwd, 2).unwrap();
        let blocks = clif_block_lines(&clif);
        let loop_of = |pat: &str| {
            let at = blocks
                .iter()
                .position(|(_, ls)| ls.iter().any(|l| l.contains(pat)))
                .unwrap_or_else(|| panic!("{what}: no {pat}:\n{clif}"));
            clif_natural_loop_blocks(&blocks, at)
        };
        let lines = |body: &[usize]| -> Vec<&str> {
            body.iter()
                .flat_map(|&k| blocks[k].1.iter().copied())
                .collect()
        };
        // The fold loop: its two-sum tests the error for a non-finite value.
        let fold = loop_of("fcmp ne");
        let stores: Vec<&str> = lines(&fold)
            .into_iter()
            .filter(|l| l.contains("store"))
            .collect();
        assert!(
            stores.is_empty(),
            "{what}: stores in the fold loop: {stores:?}\n{clif}"
        );
        let fma = loop_of(" fma ");
        assert_ne!(fma, fold, "{what}");
        // The forward loop and the fold loop each read their own copy of
        // the scalar (`opaque_copy`), on every trip of the outer loop.
        let copies = clif.matches("load.f64 notrap volatile").count();
        assert!(
            copies >= 2 * TRIPS,
            "{what}: {copies} opaque copies:\n{clif}"
        );
    }
}

/// Parses perf map lines `START SIZE name` (hex START and SIZE).
fn perf_map_lines(text: &str) -> Vec<(u64, u64, String)> {
    text.lines()
        .map(|l| {
            let mut p = l.splitn(3, ' ');
            let start = u64::from_str_radix(p.next().unwrap(), 16).unwrap();
            let size = u64::from_str_radix(p.next().unwrap(), 16).unwrap();
            (start, size, p.next().unwrap().to_string())
        })
        .collect()
}

/// Every placed function gets one line: the entries at their offsets, all
/// inside the code, none overlapping, each with its own name.
#[test]
fn perf_map_names_every_function() {
    let (b, _, _) = glm(64, 5, 7);
    let slr = b.serialize(&offsets());
    let m = crate::slr1::decode(&slr).unwrap();
    let opt = Options {
        abi_version: ABI_VERSION,
        flags: 0,
        opt_level: 2,
        reserved: 0,
    };
    let c = crate::lower::compile(&m, &opt).unwrap();
    let base = 0x7f00_0000_0000u64;
    let mut out = Vec::new();
    crate::perf_map::write(&mut out, base, 3, &c.symbols).unwrap();
    let mut lines = perf_map_lines(std::str::from_utf8(&out).unwrap());
    assert!(lines.len() >= 2, "{lines:?}");
    for (k, name) in [(0, "fwd"), (1, "bwd")] {
        let at = base + c.entry_offset[k];
        let l = lines.iter().find(|l| l.0 == at).expect("an entry line");
        assert_eq!(l.2, format!("stanli_jit3_{name}"));
    }
    lines.sort();
    for w in lines.windows(2) {
        assert!(w[0].0 + w[0].1 <= w[1].0, "{w:?}");
        assert_ne!(w[0].2, w[1].2);
    }
    let end = base + c.code.len() as u64;
    assert!(lines.iter().all(|l| l.1 > 0 && l.0 + l.1 <= end));
}

/// With STANLI_JIT_PERF_MAP=1 an install appends its functions to
/// /tmp/perf-<pid>.map at their executable addresses.
#[cfg(target_os = "linux")]
#[test]
fn perf_map_file_is_written_on_install() {
    let (b, _, _) = glm(3, 5, 7);
    let slr = b.serialize(&offsets());
    std::env::set_var("STANLI_JIT_PERF_MAP", "1");
    let j = jit(&slr, 2);
    std::env::remove_var("STANLI_JIT_PERF_MAP");
    let e = unsafe { &*j.exec };
    let base = e.mem.ptr() as u64;
    let path = format!("/tmp/perf-{}.map", std::process::id());
    let lines = perf_map_lines(&std::fs::read_to_string(path).unwrap());
    let fwd = base + e.entry_offset[0];
    // Use rfind: another parallel test may have mapped and freed the same
    // address while STANLI_JIT_PERF_MAP=1 was set, leaving an earlier entry
    // at the same base address before our appended line.
    let l = lines
        .iter()
        .rfind(|l| l.0 == fwd)
        .expect("the forward entry");
    assert!(l.1 > 0 && l.2.starts_with("stanli_jit") && l.2.ends_with("_fwd"));
}

/// Indices held by Const values are known when the module compiles: a
/// Gather and an adjoint Scatter by a Const vector, and an AdjAccum Index
/// by a Const scalar that the forward defined, take the pool's values. Overwriting the pool and the
/// scalar's slot after compiling shows that no index is read at run time.
#[test]
fn constant_indices_are_folded_at_compile_time() {
    let table = callouts();
    for level in [0, 2] {
        let mut b = Builder::new();
        let fwd = b.begin_function();
        let x = b.arg(4, 0);
        let at = b.pool.len();
        let idx = b.konst_vec(&[2.0, 0.0, 3.0]);
        let g = b.vec(3);
        b.emit(op::GATHER, 0, 0, &[x, idx], &[g], 0, 0, 0);
        b.target_add(g);
        let k = b.konst(1.0);
        let seed = b.konst(5.0);
        let five = b.binary(B_MUL, seed, seed);
        let r = b.pool.len();
        let run = b.konst_vec(&[1.0, 2.0]);
        let src = b.arg(2, 4);
        let bwd = b.begin_function();
        b.cells(bwd, &[x]);
        b.adj(A_INDEX, &[x, five, k]);
        b.adj(4, &[x, src, run]);
        b.entries[0] = fwd;
        b.entries[1] = bwd;
        let n_adj = b.functions[bwd as usize].n_adj;
        let slr = b.serialize(&offsets());
        let j = jit(&slr, level);
        let mut t = TestFrame::new(&b, n_adj, vec![10.0, 20.0, 30.0, 40.0, 6.0, 7.0], &table);
        let mut pool = b.pool.clone();
        pool[at..at + 3].copy_from_slice(&[1.0, 1.0, 1.0]);
        pool[r..r + 2].copy_from_slice(&[0.0, 0.0]);
        t.f.pool = pool.as_ptr() as usize;
        assert_eq!(t.run(&j, 0), 0);
        assert_eq!(t.f.lp, 80.0, "level {level}: gather");
        t.vals[b.types[k as usize].2 as usize] = 3.0;
        assert_eq!(t.run(&j, 1), 0);
        assert_eq!(t.adj, vec![0.0, 31.0, 7.0, 0.0], "level {level}: index");
    }
}

/// A density pullback over a long input adds `seed * partial` two lanes at
/// a time in a loop that counts elements, so both pairs of a trip address
/// from one index (no trip count scaled by 4). The cell gets the products
/// that one lane at a time gives.
#[test]
fn paired_loops_count_elements() {
    const L: usize = 21;
    let table = callouts();
    for level in [0, 2] {
        let mut b = Builder::new();
        b.sites = vec![SiteRec {
            variant: 1,
            adjoint_mask: 1,
            scratch_len: L as i64 + 1,
            ..Default::default()
        }];
        let bwd = b.begin_function();
        let x = b.vec(L as i32);
        let y = b.scalar();
        b.cells(bwd, &[x, y]);
        b.emit(op::CALL_KERNEL, 4, 1, &[x, x, y, y], &[], 0, 0, 0);
        b.entries[1] = bwd;
        let n_adj = b.functions[bwd as usize].n_adj;
        let slr = b.serialize(&offsets());
        let m = crate::slr1::decode(&slr).unwrap();
        let clif = crate::lower::function_clif(&m, bwd, 2).unwrap();
        assert!(
            !clif
                .lines()
                .any(|l| l.contains("= ishl") && l.ends_with("= 2")),
            "a trip count is scaled to elements:\n{clif}"
        );
        let j = jit(&slr, level);
        let mut t = TestFrame::new(&b, n_adj, Vec::new(), &table);
        let partials = noise(11, L);
        t.tape = [partials.clone(), vec![1.0, 0.0]].concat();
        t.f.f64_top = t.tape.len() as i64;
        t.f.tape_f64 = t.tape.as_mut_ptr() as usize;
        t.f.f64_cap = t.tape.len() as i64;
        let start = noise(12, L);
        t.adj[..L].copy_from_slice(&start);
        t.adj[L] = 0.75;
        assert_eq!(t.run(&j, 1), 0);
        for i in 0..L {
            let want = start[i] + 0.75 * partials[i];
            assert_eq!(
                t.adj[i].to_bits(),
                want.to_bits(),
                "level {level}: element {i}"
            );
        }
        assert_eq!(t.f.f64_top, 0);
    }
}

/// The replayed division pullback (div_partials_replay) computes the
/// grouping that it returns and branches to the other, instead of dividing
/// for both and selecting: `db` is `-(t * a) / (b * b)`, or
/// `-(t / b) * (a / b)` when `b * b` is infinite or zero.
#[test]
fn division_pullback_divides_only_for_its_grouping() {
    let table = callouts();
    let (av, bv, tv) = ([3.0, 3.0, 5.0], [7.0, 1e200, 1e-200], [0.5, 2.0, 1.5]);
    for level in [0, 2] {
        let mut b = Builder::new();
        let bwd = b.begin_function();
        let x = b.arg(3, 0);
        let z = b.arg(3, 3);
        let y = b.arg(3, 6);
        let seed = b.arg(3, 9);
        b.cells(bwd, &[x, z]);
        b.emit(
            op::ADJ_ACCUM,
            10,
            0,
            &[x, z, x, z, y, seed],
            &[],
            0,
            0,
            3 | 3 << 16,
        );
        b.entries[1] = bwd;
        let n_adj = b.functions[bwd as usize].n_adj;
        let slr = b.serialize(&offsets());
        let m = crate::slr1::decode(&slr).unwrap();
        let clif = crate::lower::function_clif(&m, bwd, 2).unwrap();
        assert!(!clif.contains("select"), "both groupings:\n{clif}");
        let j = jit(&slr, level);
        let data = [&av[..], &bv[..], &[0.0; 3], &tv[..]].concat();
        let mut t = TestFrame::new(&b, n_adj, data, &table);
        assert_eq!(t.run(&j, 1), 0);
        for i in 0..3 {
            let (a, d, s) = (av[i], bv[i], tv[i]);
            let b2 = d * d;
            let db = if b2.abs() < f64::INFINITY && b2 != 0.0 {
                -(s * a) / b2
            } else {
                -(s / d) * (a / d)
            };
            // Each cell starts at +0.0 and gets one addition.
            let (da, db) = (0.0 + s / d, 0.0 + db);
            assert_eq!(t.adj[i].to_bits(), da.to_bits(), "level {level}: da {i}");
            assert_eq!(
                t.adj[3 + i].to_bits(),
                db.to_bits(),
                "level {level}: db {i}"
            );
        }
    }
}

/// A pullback whose scalar operand is broadcast over a vector adds into
/// that operand's cell on every element. The loop carries the sum in a
/// variable (a block parameter) and stores it once, in the same order of
/// additions as one at a time.
#[test]
fn broadcast_adjoint_is_summed_in_a_variable() {
    const N: usize = 9;
    let table = callouts();
    for level in [0, 2] {
        let mut b = Builder::new();
        b.messages = vec![b"m".to_vec()];
        let bwd = b.begin_function();
        let x = b.arg(1, 0);
        let z = b.arg(N as i32, 1);
        let y = b.arg(N as i32, 1 + N as u32);
        let seed = b.arg(N as i32, 1 + 2 * N as u32);
        b.cells(bwd, &[x, z]);
        b.emit(
            op::ADJ_ACCUM,
            10,
            0,
            &[x, z, x, z, y, seed],
            &[],
            0,
            0,
            2 | 3 << 16,
        );
        // A print of a longer value passes pointers to a callout.
        b.emit(op::PRINT, 0, 0, &[z], &[], 0, 0, 0);
        b.entries[1] = bwd;
        let n_adj = b.functions[bwd as usize].n_adj;
        let slr = b.serialize(&offsets());
        let m = crate::slr1::decode(&slr).unwrap();
        let clif = crate::lower::function_clif(&m, bwd, 2).unwrap();
        assert!(
            clif.lines()
                .any(|l| l.starts_with("block") && l.contains(": f64")),
            "no variable carries the sum:\n{clif}"
        );
        let j = jit(&slr, level);
        let (zs, ts) = (noise(21, N), noise(22, N));
        let data = [&[1.5][..], &zs, &[0.0; N], &ts].concat();
        let mut t = TestFrame::new(&b, n_adj, data, &table);
        t.adj[0] = 0.25;
        assert_eq!(t.run(&j, 1), 0);
        let mut want = 0.25f64;
        for i in 0..N {
            want += ts[i] * zs[i];
        }
        assert_eq!(t.adj[0].to_bits(), want.to_bits(), "level {level}");
    }
}

/// Every explicit stack slot is a multiple of 16 bytes at a 16-byte
/// boundary, so Cranelift's spill area, which follows the explicit slots,
/// starts on 16 bytes and no 16-byte float spill crosses a line or a page.
/// A message with one scalar operand asks for a 24-byte operand buffer.
#[test]
fn explicit_stack_slots_keep_spills_aligned() {
    let mut b = Builder::new();
    b.messages = vec![b"m".to_vec()];
    let fwd = b.begin_function();
    let x = b.arg(1, 0);
    let i = b.konst(0.0);
    let xi = b.extract(x, i);
    b.emit(op::PRINT, 0, 0, &[xi], &[], 0, 0, 0);
    b.target_add(xi);
    b.entries[0] = fwd;
    let m = crate::slr1::decode(&b.serialize(&offsets())).unwrap();
    let clif = crate::lower::function_clif(&m, fwd, 2).unwrap();
    let slots: Vec<&str> = clif
        .lines()
        .filter(|l| l.contains("explicit_slot"))
        .collect();
    assert!(!slots.is_empty(), "no explicit slot:\n{clif}");
    for l in slots {
        let size: u32 = l
            .split("explicit_slot ")
            .nth(1)
            .and_then(|r| r.split(|c: char| !c.is_ascii_digit()).next())
            .and_then(|d| d.parse().ok())
            .unwrap_or_else(|| panic!("unparsed slot: {l}"));
        assert!(
            size.is_multiple_of(16) && l.contains("align = 16"),
            "misaligned slot: {l}"
        );
    }
}

/// A message copies its scalar operands to the stack, so a loop with an
/// argument check in it stays light: the carried sum is a variable, and
/// the check reads its current value, not the slot that the loop stores
/// only at its end.
#[test]
fn scalar_messages_keep_loops_light() {
    let xs = [0.5, -1.25, 2.0, 3.5, -0.75, 1.5];
    for (kind, k) in [(op::PRINT, 0), (op::REJECT, 1), (op::FATAL_ERROR, 2)] {
        let mut b = Builder::new();
        b.messages = vec![b"m".to_vec()];
        let fwd = b.begin_function();
        let x = b.arg(xs.len() as i32, 0);
        let lo = b.konst(0.0);
        let nb = b.arg(1, xs.len() as u32);
        let hi = b.extract(nb, lo);
        let z = b.konst(0.0);
        let limit = b.konst(4.0);
        let out = b.for_loop(lo, hi, &[z], |b, iv, c| {
            let xi = b.extract(x, iv);
            let s = b.binary(B_ADD, c[0], xi);
            let big = b.cmp(C_GT, s, limit);
            b.if_else(
                big,
                0,
                |b| {
                    b.emit(kind, 0, 0, &[s], &[], 0, 0, 0);
                    vec![]
                },
                |_| vec![],
            );
            vec![s]
        });
        b.target_add(out[0]);
        b.entries[0] = fwd;
        let slr = b.serialize(&offsets());
        let m = crate::slr1::decode(&slr).unwrap();
        let clif = crate::lower::function_clif(&m, fwd, 2).unwrap();
        assert!(
            clif.lines()
                .any(|l| l.starts_with("block") && l.contains(": f64")),
            "no variable carries the sum:\n{clif}"
        );
        let mut data = xs.to_vec();
        data.push((xs.len() - 1) as f64);
        let (rc, t) = run_once(&b, &data, &|_| {});
        let mut acc = 0.0f64;
        let mut want = Vec::new();
        for xi in xs {
            acc += xi;
            if acc > 4.0 {
                want.push(format!("message kind={k} id=0 [{acc:?}]"));
                if k != 0 {
                    break;
                }
            }
        }
        assert_eq!(t.errors, want);
        assert_eq!(rc, (k != 0) as i32);
        if k == 0 {
            assert_eq!(t.f.lp.to_bits(), acc.to_bits());
        }
    }
}

/// A scalar Const that a light loop reads is a constant where it is read,
/// as the pool is known when the module compiles: it is not a variable that
/// the loop carries and every join in the body merges. Only the carried sum
/// and the If's result remain block parameters.
#[test]
fn constants_are_not_carried_through_loops() {
    let xs = [0.5, -1.25, 2.0, 3.5, -0.75, 1.5];
    {
        let mut b = Builder::new();
        let fwd = b.begin_function();
        let x = b.arg(xs.len() as i32, 0);
        let lo = b.konst(0.0);
        let nb = b.arg(1, xs.len() as u32);
        let hi = b.extract(nb, lo);
        let z = b.konst(0.0);
        let two = b.konst(2.0);
        let one = b.konst(1.0);
        let out = b.for_loop(lo, hi, &[z], |b, iv, c| {
            let xi = b.extract(x, iv);
            let pos = b.cmp(C_GT, xi, z);
            let r = b.if_else(
                pos,
                1,
                |b| {
                    let u = b.binary(B_MUL, xi, xi);
                    let w = b.binary(B_MUL, u, two);
                    let w2 = b.binary(B_ADD, w, u);
                    vec![w2]
                },
                |b| {
                    let v = b.binary(B_ADD, xi, one);
                    let v2 = b.binary(B_MUL, v, v);
                    vec![v2]
                },
            );
            vec![b.binary(B_ADD, c[0], r[0])]
        });
        b.target_add(out[0]);
        b.entries[0] = fwd;
        let slr = b.serialize(&offsets());
        let m = crate::slr1::decode(&slr).unwrap();
        let clif = crate::lower::function_clif(&m, fwd, 2).unwrap();
        let most = clif
            .lines()
            .filter(|l| l.starts_with("block"))
            .map(|l| l.matches(": f64").count())
            .max()
            .unwrap_or(0);
        assert!(most <= 2, "{most} f64 block parameters:\n{clif}");
        let mut data = xs.to_vec();
        data.push((xs.len() - 1) as f64);
        let (rc, t) = run_once(&b, &data, &|_| {});
        assert_eq!(rc, 0);
        let mut acc = 0.0f64;
        for xi in xs {
            acc += if xi > 0.0 {
                let u = xi * xi;
                u * 2.0 + u
            } else {
                (xi + 1.0) * (xi + 1.0)
            };
        }
        assert_eq!(t.f.lp.to_bits(), acc.to_bits());
    }
}

/// A promoted slot that only values defined in If arms occupy is stored at
/// the end of the arm that writes it, not at the end of the trip: only that
/// arm can read it, so it needs no variable that every join merges and the
/// loop carries. Another function reads it afterwards (here entry 1), and
/// memory holds the last arm's write, as in the interpreter. Opt level 0
/// keeps the last trip in the loop: a peeled loop's fast trips store
/// nothing, so their arms defer to the last trip.
#[test]
fn arm_slots_are_stored_in_their_arm() {
    let xs = [0.5, -1.25, 2.0, 3.5, -0.75, 1.5];
    let mut b = Builder::new();
    b.messages = vec![b"m".to_vec()];
    let fwd = b.begin_function();
    let x = b.arg(xs.len() as i32, 0);
    let lo = b.konst(0.0);
    let nb = b.arg(1, xs.len() as u32);
    let hi = b.extract(nb, lo);
    let z = b.konst(0.0);
    let one = b.konst(1.0);
    let mut arm = Vec::new();
    let out = b.for_loop(lo, hi, &[z], |b, iv, c| {
        let xi = b.extract(x, iv);
        let pos = b.cmp(C_GT, xi, z);
        let (mut t, mut e) = (Vec::new(), Vec::new());
        let r = b.if_else(
            pos,
            1,
            |b| {
                let u = b.binary(B_MUL, xi, xi);
                let w = b.binary(B_ADD, u, one);
                t.extend([u, w]);
                vec![w]
            },
            |b| {
                let v = b.binary(B_ADD, xi, one);
                let v2 = b.binary(B_MUL, v, v);
                e.extend([v, v2]);
                vec![v2]
            },
        );
        arm = [t, e].concat();
        vec![b.binary(B_ADD, c[0], r[0])]
    });
    b.target_add(out[0]);
    let second = b.begin_function();
    for &v in &arm {
        b.target_add(v);
    }
    b.entries[0] = fwd;
    b.entries[1] = second;
    let slr = b.serialize(&offsets());
    let m = crate::slr1::decode(&slr).unwrap();
    let clif = crate::lower::function_clif(&m, fwd, 0).unwrap();
    let most = clif
        .lines()
        .filter(|l| l.starts_with("block"))
        .map(|l| l.matches(": f64").count())
        .max()
        .unwrap_or(0);
    assert!(most <= 2, "{most} f64 block parameters:\n{clif}");
    let mut data = xs.to_vec();
    data.push((xs.len() - 1) as f64);
    let table = callouts();
    for level in [0, 2] {
        let j = jit(&slr, level);
        let mut t = TestFrame::new(&b, 0, data.clone(), &table);
        assert_eq!(t.run(&j, 0), 0);
        let (u, v) = (1.5f64 * 1.5, -0.75f64 + 1.0);
        let at = |k: usize| t.vals[b.types[arm[k] as usize].2 as usize];
        let want = [u, u + 1.0, v, v * v];
        for (k, w) in want.iter().enumerate() {
            assert_eq!(at(k).to_bits(), w.to_bits(), "level {level}: value {k}");
        }
    }
}

/// Reject does not pass frame.vals/frame.adj pointers (it aborts directly), so
/// a For loop containing a Reject guard still promotes its carried scalar in
/// a body that is never split, places the Reject block cold, and spills
/// promoted scalar operands accurately if Reject fires.
#[test]
fn reject_keeps_light_body_and_spills_promoted_scalar() {
    let mut b = Builder::new();
    b.messages = vec![b"bad".to_vec()];
    let fwd = b.begin_function();
    let x = b.arg(4, 0);
    let lo = b.konst(0.0);
    let hi = b.konst(3.0);
    let z = b.konst(0.0);
    let out = b.for_loop(lo, hi, &[z], |b, iv, c| {
        let xi = b.extract(x, iv);
        let neg = b.cmp(cmp::LT, xi, z);
        b.if_else(
            neg,
            0,
            |b| {
                b.emit(op::REJECT, 0, 0, &[xi], &[], 0, 0, 0);
                vec![]
            },
            |_| vec![],
        );
        vec![b.binary(B_ADD, c[0], xi)]
    });
    b.target_add(out[0]);
    b.entries[0] = fwd;

    let slr = b.serialize(&offsets());
    let m = crate::slr1::decode(&slr).unwrap();
    let clif = crate::lower::function_clif(&m, fwd, 0).unwrap();
    assert!(
        clif.contains("cold"),
        "expected cold annotation on Reject arm:\n{clif}"
    );
    let has_f64_param = clif
        .lines()
        .any(|l| l.starts_with("block") && l.contains(": f64"));
    assert!(
        has_f64_param,
        "expected an f64 SSA loop parameter despite Reject:\n{clif}"
    );

    // Passing run: sums all 4 elements.
    let (rc_ok, t_ok) = run_once(&b, &[1.0, 2.0, 3.0, 4.0], &|_| {});
    assert_eq!(rc_ok, 0);
    assert_eq!(t_ok.f.lp, 10.0);
    assert!(t_ok.errors.is_empty());

    // Rejecting run: aborts on -3.5 and passes the exact promoted scalar value.
    let (rc_bad, t_bad) = run_once(&b, &[1.0, -3.5, 3.0, 4.0], &|_| {});
    assert_eq!(rc_bad, 1);
    assert_eq!(t_bad.errors, vec!["message kind=1 id=0 [-3.5]"]);
}

/// AdjZero with ADJ_ZERO_PREFIX zeroes only [0, aux), and OP_FLAG_ADJ_OVERWRITE
/// overwrites cells >= aux directly (= instead of +=) without reading garbage.
#[test]
fn adj_zero_prefix_and_overwrite_lowering() {
    use crate::slr1_gen::{ADJ_ZERO_PREFIX, OP_FLAG_ADJ_OVERWRITE};
    let mut b = Builder::new();
    let fwd = b.begin_function();
    let x = b.vec(2);
    b.functions[fwd as usize].params.push(x);
    let two = b.konst_vec(&[2.0, 3.0]);
    let y = b.vec(2);
    b.emit(op::BINARY, B_MUL, 0, &[x, two], &[y], 0, 0, 0);
    // Defer zeroing of x's adjoint [0..2); y's adjoint [2..4) is overwritten.
    b.emit(op::ADJ_ZERO, 0, ADJ_ZERO_PREFIX, &[], &[], 0, 0, 2);
    let seed = b.konst_vec(&[1.0, 1.0]);
    b.emit(op::ADJ_ACCUM, A_WHOLE, 0, &[y, seed], &[], 0, 0, 0);
    b.ops.last_mut().unwrap().flags = OP_FLAG_ADJ_OVERWRITE;
    let y_adj = b.vec(2);
    b.emit(op::ADJ_READ, 0, 0, &[y], &[y_adj], 0, 0, 0);
    b.emit(
        op::ADJ_ACCUM,
        adj::BINARY_RULE,
        0,
        &[x, two, x, two, y, y_adj],
        &[],
        0,
        0,
        (B_MUL as u32) | (1u32 << 16),
    );
    b.cells(fwd, &[x, y]);
    b.entries[0] = fwd;

    let slr = b.serialize(&offsets());
    let table = callouts();
    let n_adj = b.functions[fwd as usize].n_adj;
    assert_eq!(n_adj, 4);
    for level in [0, 2] {
        let j = jit(&slr, level);
        let mut t = TestFrame::new(&b, n_adj, vec![], &table);
        let x_off = b.types[x as usize].2 as usize;
        t.vals[x_off] = 5.0;
        t.vals[x_off + 1] = 7.0;
        // Pre-poison EVERY adjoint slot with NaN: [0..2) must be zeroed by
        // ADJ_ZERO_PREFIX, and [2..4) must be overwritten by OP_FLAG_ADJ_OVERWRITE.
        t.adj.fill(f64::NAN);
        assert_eq!(t.run(&j, 0), 0);
        assert_eq!(t.adj[0], 2.0, "level {level}: dx[0]");
        assert_eq!(t.adj[1], 3.0, "level {level}: dx[1]");
        assert_eq!(t.adj[2], 1.0, "level {level}: dy[0]");
        assert_eq!(t.adj[3], 1.0, "level {level}: dy[1]");
    }
}

/// Reference implementation of the canonical 64-lane 4x2 interleaved tree
/// Reference 64-lane 4xF64X2 plain fadd tree reduction matching
/// `chunk_reduce_64_plain` in `runtime/src/stanlir_interp.cpp` and
/// `Lower::chunk_reduce_64_plain_src` / `Lower::combine_plain_4x2`.
fn chunk_reduce_64_plain_ref(buf: &[f64]) -> f64 {
    assert_eq!(buf.len(), 64);
    let mut s = [-0.0f64; 8];
    for k in (0..64).step_by(8) {
        for j in 0..8 {
            s[j] += buf[k + j];
        }
    }
    let s02 = s[0] + s[2];
    let s13 = s[1] + s[3];
    let s46 = s[4] + s[6];
    let s57 = s[5] + s[7];
    let sl0 = s02 + s46;
    let sl1 = s13 + s57;
    sl0 + sl1
}

/// Reference uncompensated chunk combine matching `try_combine_chunk_plain` /
/// `Lower::fold_plain_chunk`, with scalar fallback on non-finite results.
fn chunk_reduce_64_plain_into_ref(buf: &[f64], dst: &mut f64) {
    let cs = chunk_reduce_64_plain_ref(buf);
    let ns = *dst + cs;
    if ns.is_finite() {
        *dst = ns;
        return;
    }
    for &x in buf {
        *dst += x;
    }
}

/// Reference uncompensated 64-lane reduction from 0.0.
fn chunk_reduce_64_ref(buf: &[f64]) -> f64 {
    let mut dst = 0.0f64;
    chunk_reduce_64_plain_into_ref(buf, &mut dst);
    dst
}

/// Reference compensated chunk combine matching `try_combine_chunk_comp` /
/// `Lower::fold_comp_chunk`, with scalar fallback on non-finite sum or
/// compensation.
fn chunk_reduce_64_comp_ref(buf: &[f64], dst: &mut f64, dst_comp: &mut f64) {
    let cs = chunk_reduce_64_plain_ref(buf);
    let ns = *dst + cs;
    let bb = ns - *dst;
    let err = (*dst - (ns - bb)) + (cs - bb);
    let ne = *dst_comp + err;
    if ns.is_finite() && ne.is_finite() {
        *dst = ns;
        *dst_comp = ne;
    } else {
        for &x in buf {
            fold_add_ref(dst, x, dst_comp);
        }
    }
}

/// Reference Knuth two-sum fold matching `fold_add` / `Lower::two_sum`.
fn fold_add_ref(c: &mut f64, x: f64, e: &mut f64) {
    let s = *c + x;
    if s.is_finite() {
        let xp = s - *c;
        let cp = s - xp;
        *e += (*c - cp) + (x - xp);
    }
    *c = s;
}

/// Reference 64-lane chunk + scalar-tail reduction over `terms`.
fn reduce_chunks_ref(terms: &[f64], compensated: bool) -> (f64, f64) {
    let mut s = 0.0f64;
    let mut e = 0.0f64;
    let mut i = 0usize;
    while i + 64 <= terms.len() {
        if compensated {
            chunk_reduce_64_comp_ref(&terms[i..i + 64], &mut s, &mut e);
        } else {
            chunk_reduce_64_plain_into_ref(&terms[i..i + 64], &mut s);
        }
        i += 64;
    }
    for &x in &terms[i..] {
        if compensated {
            fold_add_ref(&mut s, x, &mut e);
        } else {
            s += x;
        }
    }
    if compensated {
        s += e;
        e = 0.0;
    }
    (s, e)
}

#[test]
fn for_block_simd_math_and_tail_match_scalar() {
    use crate::slr1_gen::{FOR_BLOCK, FOR_CHUNK_REDUCE, K_COMPENSATED};
    for &compensated in &[false, true] {
        for &n in &[0usize, 1, 8, 64, 65, 70, 130] {
            let mut b = Builder::default();
            let fwd = b.begin_function();
            let cap = n.max(1);
            let x = b.arg(cap as i32, 0);
            let lo = b.konst(0.0);
            let hi = b.konst((n as i64 - 1) as f64);
            let half = b.konst(0.5);
            let two = b.konst(2.0);
            let loop_idx_before = b.ops.len();
            b.for_loop(lo, hi, &[], |b, iv, _| {
                let xi = b.extract(x, iv);
                let l = b.unary(un::LOG, xi);
                let lh = b.binary(B_MUL, l, half);
                let e = b.unary(un::EXP, lh);
                let lp1 = b.unary(un::LOG1P, e);
                let sq = b.unary(un::SQUARE, lp1);
                let sqh = b.binary(B_ADD, sq, half);
                let rt = b.unary(un::SQRT, sqh);
                let pw = b.binary(bin::POW, rt, two);
                let inv = b.unary(U_INV, pw);
                let term = b.binary(B_SUB, l, inv);
                let oi = b.ops.len();
                b.target_add(term);
                if compensated {
                    b.ops[oi].flags |= K_COMPENSATED;
                }
                vec![]
            });
            // Mark the For op with FOR_BLOCK | FOR_CHUNK_REDUCE.
            for oi in loop_idx_before..b.ops.len() {
                if b.ops[oi].kind == op::FOR {
                    b.ops[oi].law |= FOR_BLOCK | FOR_CHUNK_REDUCE;
                }
            }
            b.entries[0] = fwd;
            let data: Vec<f64> = (0..cap).map(|k| 1.25 + 0.03 * (k as f64)).collect();
            let slr = b.serialize(&offsets());
            let table = callouts();
            let j0 = jit(&slr, 0);
            let j2 = jit(&slr, 2);
            let mut t0 = TestFrame::new(&b, 0, data.clone(), &table);
            let mut t2 = TestFrame::new(&b, 0, data.clone(), &table);
            assert_eq!(t0.run(&j0, 0), 0);
            assert_eq!(t2.run(&j2, 0), 0);
            if n < 64 {
                assert_eq!(
                    t0.f.lp.to_bits(),
                    t2.f.lp.to_bits(),
                    "n={n} comp={compensated}: lp {} vs {}",
                    t0.f.lp,
                    t2.f.lp
                );
                assert_eq!(
                    t0.f.lp_comp.to_bits(),
                    t2.f.lp_comp.to_bits(),
                    "n={n} comp={compensated}: lp_comp"
                );
            } else {
                let terms: Vec<f64> = data[..n]
                    .iter()
                    .map(|&xi| {
                        let l = xi.ln();
                        let e = (l * 0.5).exp();
                        let lp1 = e.ln_1p();
                        let rt = (lp1 * lp1 + 0.5).sqrt();
                        let pw = rt.powf(2.0);
                        l - (1.0 / pw)
                    })
                    .collect();
                let (want_lp, want_comp) = reduce_chunks_ref(&terms, compensated);
                assert_eq!(
                    t2.f.lp.to_bits(),
                    want_lp.to_bits(),
                    "n={n} comp={compensated}: lp {} vs {}",
                    t2.f.lp,
                    want_lp
                );
                assert_eq!(
                    t2.f.lp_comp.to_bits(),
                    want_comp.to_bits(),
                    "n={n} comp={compensated}: lp_comp"
                );
            }
            assert_eq!(t0.vals.len(), t2.vals.len());
            for (k, (&a, &c)) in t0.vals.iter().zip(t2.vals.iter()).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    c.to_bits(),
                    "n={n} comp={compensated}: vals[{k}] {a} vs {c}"
                );
            }
        }
    }
}

#[test]
fn for_block_simd_mid_block_reject() {
    use crate::slr1_gen::{FOR_BLOCK, FOR_CHUNK_REDUCE};
    for &fail_lane in &[0usize, 5, 63, 64, 129] {
        let n = 130usize;
        let mut b = Builder::default();
        let fwd = b.begin_function();
        let x = b.arg(n as i32, 0);
        let lo = b.konst(0.0);
        let hi = b.konst((n - 1) as f64);
        let zero = b.konst(0.0);
        let ten = b.konst(10.0);
        let hundred = b.konst(100.0);
        let msg = b.messages.len() as u32;
        b.messages.push(b"neg lane".to_vec());
        let loop_idx_before = b.ops.len();
        b.for_loop(lo, hi, &[], |b, iv, _| {
            let xi = b.extract(x, iv);
            let pre = b.binary(B_ADD, ten, xi);
            b.target_add(pre);
            let bad = b.cmp(cmp::LT, xi, zero);
            b.if_else(
                bad,
                0,
                |b| {
                    b.emit(op::REJECT, 0, 0, &[xi], &[], 0, 0, msg);
                    vec![]
                },
                |_| vec![],
            );
            let post = b.binary(B_ADD, hundred, xi);
            b.target_add(post);
            vec![]
        });
        for oi in loop_idx_before..b.ops.len() {
            if b.ops[oi].kind == op::FOR {
                b.ops[oi].law |= FOR_BLOCK | FOR_CHUNK_REDUCE;
            }
        }
        b.entries[0] = fwd;
        // Use non-dyadic inputs so any change in association before the failure
        // is caught bit-for-bit.
        let mut data: Vec<f64> = (0..n).map(|k| 1.1 + 0.13 * (k as f64)).collect();
        data[fail_lane] = -3.1;
        let slr = b.serialize(&offsets());
        let table = callouts();
        let j0 = jit(&slr, 0);
        let j2 = jit(&slr, 2);
        let n_adj = b.functions[fwd as usize].n_adj;
        let mut t0 = TestFrame::new(&b, n_adj, data.clone(), &table);
        let mut t2 = TestFrame::new(&b, n_adj, data.clone(), &table);
        assert_eq!(t0.run(&j0, 0), 1);
        assert_eq!(t2.run(&j2, 0), 1);
        assert_eq!(
            t0.f.lp.to_bits(),
            t2.f.lp.to_bits(),
            "fail_lane={fail_lane}: O0 vs O2 lp {} vs {}",
            t0.f.lp,
            t2.f.lp
        );
        // Compute expected lp: full chunks before fail_lane use chunk_reduce_64_ref
        // (for pre then post), and the failing chunk replays in scalar trip order.
        let mut want_lp = 0.0f64;
        let full_chunks = fail_lane / 64;
        for c in 0..full_chunks {
            let base = c * 64;
            let pre: Vec<f64> = (base..base + 64).map(|k| 10.0 + data[k]).collect();
            let post: Vec<f64> = (base..base + 64).map(|k| 100.0 + data[k]).collect();
            chunk_reduce_64_plain_into_ref(&pre, &mut want_lp);
            chunk_reduce_64_plain_into_ref(&post, &mut want_lp);
        }
        for &v in &data[(full_chunks * 64)..fail_lane] {
            want_lp += 10.0 + v;
            want_lp += 100.0 + v;
        }
        want_lp += 10.0 + data[fail_lane]; // pre write before throw in failing trip
        assert_eq!(
            t2.f.lp.to_bits(),
            want_lp.to_bits(),
            "fail_lane={fail_lane}: lp {} vs expected {}",
            t2.f.lp,
            want_lp
        );
    }
}

#[test]
fn for_block_simd_fused_fwdbwd() {
    use crate::slr1_gen::{FOR_BLOCK, FOR_CHUNK_REDUCE};
    for &n in &[64usize, 70] {
        let mut b = Builder::default();
        let fwd = b.begin_function();
        let x = b.arg(n as i32, 0);
        let sigma = b.arg(1, n as u32);
        let lo = b.konst(0.0);
        let hi = b.konst((n - 1) as f64);
        let mhalf = b.konst(-0.5);
        let loop_idx_before = b.ops.len();
        let mut cell_vs = vec![x, sigma];
        b.for_loop(lo, hi, &[], |b, iv, _| {
            let xi = b.extract(x, iv);
            let z = b.binary(bin::DIV, xi, sigma);
            let z2 = b.unary(un::SQUARE, z);
            let term = b.binary(B_MUL, mhalf, z2);
            b.target_add(term);
            cell_vs.extend([xi, z, z2, term]);
            b.emit(op::ADJ_ZERO, 0, 0, &[xi], &[], 0, 0, 0);
            b.emit(op::ADJ_ZERO, 0, 0, &[z], &[], 0, 0, 0);
            b.emit(op::ADJ_ZERO, 0, 0, &[z2], &[], 0, 0, 0);
            b.emit(op::ADJ_ZERO, 0, 0, &[term], &[], 0, 0, 0);
            b.emit(op::ADJ_ACCUM, adj::LP, 0, &[term], &[], 0, 0, 0);
            let d_term = b.value(1, 0);
            b.emit(op::ADJ_READ, 0, 0, &[term], &[d_term], 0, 0, 0);
            b.emit(
                op::ADJ_ACCUM,
                adj::BINARY_RULE,
                0,
                &[mhalf, z2, mhalf, z2, term, d_term],
                &[],
                0,
                0,
                (B_MUL as u32) | (1 << 17),
            );
            let d_z2 = b.value(1, 0);
            b.emit(op::ADJ_READ, 0, 0, &[z2], &[d_z2], 0, 0, 0);
            b.emit(
                op::ADJ_ACCUM,
                adj::UNARY_RULE,
                0,
                &[z, z, z2, d_z2],
                &[],
                0,
                0,
                un::SQUARE as u32,
            );
            let d_z = b.value(1, 0);
            b.emit(op::ADJ_READ, 0, 0, &[z], &[d_z], 0, 0, 0);
            b.emit(
                op::ADJ_ACCUM,
                adj::BINARY_RULE,
                0,
                &[xi, sigma, xi, sigma, z, d_z],
                &[],
                0,
                0,
                (bin::DIV as u32) | (1 << 16) | (1 << 17),
            );
            let d_xi = b.value(1, 0);
            b.emit(op::ADJ_READ, 0, 0, &[xi], &[d_xi], 0, 0, 0);
            b.emit(op::ADJ_ACCUM, A_INDEX, 0, &[x, d_xi, iv], &[], 0, 0, 0);
            vec![]
        });
        b.cells(fwd, &cell_vs);
        for oi in loop_idx_before..b.ops.len() {
            if b.ops[oi].kind == op::FOR {
                b.ops[oi].law |= FOR_BLOCK | FOR_CHUNK_REDUCE;
            }
        }
        b.entries[0] = fwd;
        let mut data: Vec<f64> = (0..n).map(|k| -1.5 + 0.07 * (k as f64)).collect();
        data.push(1.7); // sigma
        let slr = b.serialize(&offsets());
        let table = callouts();
        let j0 = jit(&slr, 0);
        let j2 = jit(&slr, 2);
        let n_adj = b.functions[fwd as usize].n_adj;
        let mut t0 = TestFrame::new(&b, n_adj, data.clone(), &table);
        let mut t2 = TestFrame::new(&b, n_adj, data, &table);
        t0.f.lp_adj = 1.0;
        t2.f.lp_adj = 1.0;
        assert_eq!(t0.run(&j0, 0), 0, "t0 errors: {:?}", t0.errors);
        assert_eq!(t2.run(&j2, 0), 0, "t2 errors: {:?}", t2.errors);
        assert_eq!(t0.f.lp.to_bits(), t2.f.lp.to_bits(), "n={n} lp");
        // Per-element vector adjoints x[0..n] must match scalar bit-for-bit;
        // broadcast scalar adjoint sigma (index n) uses canonical 64-lane chunk
        // reduction for n >= 64 and exact scalar order for n < 64.
        for k in 0..n {
            assert_eq!(
                t0.adj[k].to_bits(),
                t2.adj[k].to_bits(),
                "n={n} adj[{k}] {} vs {}",
                t0.adj[k],
                t2.adj[k]
            );
        }
        if n < 64 {
            assert_eq!(
                t0.adj[n].to_bits(),
                t2.adj[n].to_bits(),
                "n={n} adj[{n}] {} vs {}",
                t0.adj[n],
                t2.adj[n]
            );
        } else {
            let sigma_v = 1.7f64;
            let d_sigma_terms: Vec<f64> = (0..n)
                .map(|k| {
                    let xi = -1.5 + 0.07 * (k as f64);
                    let z = xi / sigma_v;
                    let d_z = -0.5 * (2.0 * z);
                    -(d_z * xi) / (sigma_v * sigma_v)
                })
                .collect();
            let (want_sigma, _) = reduce_chunks_ref(&d_sigma_terms, false);
            assert_eq!(
                t2.adj[n].to_bits(),
                want_sigma.to_bits(),
                "n={n} adj[{n}] {} vs {}",
                t2.adj[n],
                want_sigma
            );
        }
    }
}

/// Must-Fix #1: CastOp::ToI32 with NaN, +-Inf, or out-of-range values must
/// throw identically in both register-fused and 64-lane SoA SIMD paths.
#[test]
fn for_block_simd_to_i32_invalid_throws() {
    use crate::slr1_gen::{cast, FOR_BLOCK};
    for &force_soa in &[false, true] {
        for &bad_val in &[f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 1e20, -1e20] {
            let n = 64usize;
            let mut b = Builder::default();
            let fwd = b.begin_function();
            let x = b.arg(n as i32, 0);
            let lo = b.konst(0.0);
            let hi = b.konst((n - 1) as f64);
            let one = b.konst(1.0);
            let loop_idx_before = b.ops.len();
            b.for_loop(lo, hi, &[], |b, iv, _| {
                let xi = b.extract(x, iv);
                if force_soa {
                    let _l = b.unary(un::LOG, one);
                }
                let ci = b.value(1, 0);
                b.emit(op::CAST, cast::TO_I32, 0, &[xi], &[ci], 0, 0, 0);
                b.target_add(ci);
                vec![]
            });
            for oi in loop_idx_before..b.ops.len() {
                if b.ops[oi].kind == op::FOR {
                    b.ops[oi].law |= FOR_BLOCK;
                }
            }
            b.entries[0] = fwd;
            let mut data: Vec<f64> = (0..n).map(|k| k as f64 + 0.5).collect();
            data[7] = bad_val;
            let slr = b.serialize(&offsets());
            let table = callouts();
            let j0 = jit(&slr, 0);
            let j2 = jit(&slr, 2);
            let mut t0 = TestFrame::new(&b, 0, data.clone(), &table);
            let mut t2 = TestFrame::new(&b, 0, data, &table);
            assert_eq!(t0.run(&j0, 0), 1, "soa={force_soa} bad={bad_val} j0");
            assert_eq!(t2.run(&j2, 0), 1, "soa={force_soa} bad={bad_val} j2");
            assert_eq!(
                t0.f.lp.to_bits(),
                t2.f.lp.to_bits(),
                "soa={force_soa} bad={bad_val} lp"
            );
        }
    }
}

/// Must-Fix #2: Compensated SIMD accumulation of +Inf must preserve +Inf
/// (not turn into NaN via Inf - Inf in two_sum).
#[test]
fn for_block_simd_two_sum_inf_stays_inf() {
    use crate::slr1_gen::{FOR_BLOCK, FOR_CHUNK_REDUCE, K_COMPENSATED};
    for &force_soa in &[false, true] {
        for &case in &[0usize, 1, 2] {
            let n = 64usize;
            let mut b = Builder::default();
            let fwd = b.begin_function();
            let x = b.arg(n as i32, 0);
            let acc = b.arg(1, n as u32);
            let lo = b.konst(0.0);
            let hi = b.konst((n - 1) as f64);
            let one = b.konst(1.0);
            let loop_idx_before = b.ops.len();
            b.for_loop(lo, hi, &[], |b, iv, _| {
                let xi = b.extract(x, iv);
                if force_soa {
                    let _l = b.unary(un::LOG, one);
                }
                b.target_add(xi);
                b.ops.last_mut().unwrap().flags |= K_COMPENSATED;
                b.emit(op::ADJ_ACCUM, A_WHOLE, 0, &[acc, xi], &[], 0, 0, 0);
                b.ops.last_mut().unwrap().flags |= K_COMPENSATED;
                vec![]
            });
            b.cells(fwd, &[acc]);
            // Give acc a compensation cell.
            let comp_at = b.functions[fwd as usize].n_adj;
            b.functions[fwd as usize].cells.push(comp_at);
            b.functions[fwd as usize].n_adj += 1;
            b.functions[fwd as usize].comp = vec![1, crate::slr1::NONE];
            for oi in loop_idx_before..b.ops.len() {
                if b.ops[oi].kind == op::FOR {
                    b.ops[oi].law |= FOR_BLOCK | FOR_CHUNK_REDUCE;
                }
            }
            b.entries[0] = fwd;
            let mut data = match case {
                0 => vec![f64::INFINITY; n],
                1 => {
                    let mut v = vec![0.0; n];
                    v[0] = f64::INFINITY;
                    v[1] = f64::NEG_INFINITY;
                    v
                }
                _ => {
                    let mut v = vec![1.0; n];
                    v[7] = f64::NAN;
                    v
                }
            };
            data.push(0.0);
            let slr = b.serialize(&offsets());
            let table = callouts();
            let j0 = jit(&slr, 0);
            let j2 = jit(&slr, 2);
            let n_adj = b.functions[fwd as usize].n_adj;
            let mut t0 = TestFrame::new(&b, n_adj, data.clone(), &table);
            let mut t2 = TestFrame::new(&b, n_adj, data, &table);
            assert_eq!(t0.run(&j0, 0), 0);
            assert_eq!(t2.run(&j2, 0), 0);
            if case == 0 {
                assert_eq!(t0.f.lp, f64::INFINITY, "soa={force_soa} case=0 O0 lp");
                assert_eq!(t2.f.lp, f64::INFINITY, "soa={force_soa} case=0 O2 lp");
                assert_eq!(t0.f.lp_comp.to_bits(), t2.f.lp_comp.to_bits());
                assert_eq!(t0.adj[0], f64::INFINITY, "soa={force_soa} case=0 O0 adj");
                assert_eq!(t2.adj[0], f64::INFINITY, "soa={force_soa} case=0 O2 adj");
                assert_eq!(t0.adj[1].to_bits(), t2.adj[1].to_bits());
            } else {
                assert!(t0.f.lp.is_nan(), "soa={force_soa} case={case} O0 lp NaN");
                assert!(t2.f.lp.is_nan(), "soa={force_soa} case={case} O2 lp NaN");
                assert_eq!(t0.f.lp_comp.to_bits(), t2.f.lp_comp.to_bits());
                assert!(t0.adj[0].is_nan(), "soa={force_soa} case={case} O0 adj NaN");
                assert!(t2.adj[0].is_nan(), "soa={force_soa} case={case} O2 adj NaN");
                assert_eq!(t0.adj[1].to_bits(), t2.adj[1].to_bits());
            }
        }
    }
}

/// Must-Fix #3: IAdd/ISub/IMul/INeg must use wrapping i32 semantics, not f64.
#[test]
fn for_block_simd_int_wrapping() {
    use crate::slr1_gen::FOR_BLOCK;
    for &force_soa in &[false, true] {
        let n = 64usize;
        let mut b = Builder::default();
        let fwd = b.begin_function();
        let lo = b.konst(0.0);
        let hi = b.konst((n - 1) as f64);
        let imax = b.konst(i32::MAX as f64);
        let one = b.konst(1.0);
        let loop_idx_before = b.ops.len();
        b.for_loop(lo, hi, &[], |b, _iv, _| {
            if force_soa {
                let _l = b.unary(un::LOG, one);
            }
            let wrapped = b.binary(bin::IADD, imax, one);
            b.target_add(wrapped);
            vec![]
        });
        for oi in loop_idx_before..b.ops.len() {
            if b.ops[oi].kind == op::FOR {
                b.ops[oi].law |= FOR_BLOCK;
            }
        }
        b.entries[0] = fwd;
        let slr = b.serialize(&offsets());
        let table = callouts();
        let j0 = jit(&slr, 0);
        let j2 = jit(&slr, 2);
        let mut t0 = TestFrame::new(&b, 0, vec![], &table);
        let mut t2 = TestFrame::new(&b, 0, vec![], &table);
        assert_eq!(t0.run(&j0, 0), 0);
        assert_eq!(t2.run(&j2, 0), 0);
        assert_eq!(t0.f.lp, -137_438_953_472.0, "soa={force_soa} expected wrap");
        assert_eq!(t0.f.lp.to_bits(), t2.f.lp.to_bits(), "soa={force_soa}");
    }
}

/// Must-Fix #4: Aliased outer values sharing one adjoint storage cell must
/// share one shadow accumulator (contributing 1 + 2 over 64 trips = 192).
#[test]
fn for_block_simd_aliased_shadow_cells() {
    use crate::slr1_gen::FOR_BLOCK;
    for &force_soa in &[false, true] {
        let n = 64usize;
        let mut b = Builder::default();
        let fwd = b.begin_function();
        let a = b.arg(1, 0);
        let alias = b.arg(1, 1);
        let lo = b.konst(0.0);
        let hi = b.konst((n - 1) as f64);
        let c1 = b.konst(1.0);
        let c2 = b.konst(2.0);
        let loop_idx_before = b.ops.len();
        b.for_loop(lo, hi, &[], |b, _iv, _| {
            if force_soa {
                let _l = b.unary(un::LOG, c1);
            }
            b.emit(op::ADJ_ACCUM, A_WHOLE, 0, &[a, c1], &[], 0, 0, 0);
            b.emit(op::ADJ_ACCUM, A_WHOLE, 0, &[alias, c2], &[], 0, 0, 0);
            vec![]
        });
        // Map both `a` and `alias` to adjoint cell 0 (same storage offset 0).
        b.cells(fwd, &[a, alias]);
        b.functions[fwd as usize].val_to_cell[alias as usize] = 0;
        for oi in loop_idx_before..b.ops.len() {
            if b.ops[oi].kind == op::FOR {
                b.ops[oi].law |= FOR_BLOCK;
            }
        }
        b.entries[0] = fwd;
        let slr = b.serialize(&offsets());
        let table = callouts();
        let j0 = jit(&slr, 0);
        let j2 = jit(&slr, 2);
        let n_adj = b.functions[fwd as usize].n_adj;
        let mut t0 = TestFrame::new(&b, n_adj, vec![0.0, 0.0], &table);
        let mut t2 = TestFrame::new(&b, n_adj, vec![0.0, 0.0], &table);
        assert_eq!(t0.run(&j0, 0), 0);
        assert_eq!(t2.run(&j2, 0), 0);
        assert_eq!(t0.adj[0], 192.0, "soa={force_soa} scalar");
        assert_eq!(t2.adj[0], 192.0, "soa={force_soa} simd");
    }
}

/// Must-Fix #5: SoA must allocate the IV tile when IV is yielded directly
/// from a pure If arm (sum of 0..63 = 2016, not 0).
#[test]
fn for_block_simd_soa_pure_if_iv_yield() {
    use crate::slr1_gen::FOR_BLOCK;
    let n = 64usize;
    let mut b = Builder::default();
    let fwd = b.begin_function();
    let lo = b.konst(0.0);
    let hi = b.konst((n - 1) as f64);
    let one = b.konst(1.0);
    let zero = b.konst(0.0);
    let loop_idx_before = b.ops.len();
    b.for_loop(lo, hi, &[], |b, iv, _| {
        let _l = b.unary(un::LOG, one); // forces 64-lane SoA
        let cond = b.cmp(cmp::GT, one, zero);
        let sel = b.if_else(cond, 1, |_| vec![iv], |_| vec![zero]);
        b.target_add(sel[0]);
        vec![]
    });
    for oi in loop_idx_before..b.ops.len() {
        if b.ops[oi].kind == op::FOR {
            b.ops[oi].law |= FOR_BLOCK;
        }
    }
    b.entries[0] = fwd;
    let slr = b.serialize(&offsets());
    let table = callouts();
    let j0 = jit(&slr, 0);
    let j2 = jit(&slr, 2);
    let mut t0 = TestFrame::new(&b, 0, vec![], &table);
    let mut t2 = TestFrame::new(&b, 0, vec![], &table);
    assert_eq!(t0.run(&j0, 0), 0);
    assert_eq!(t2.run(&j2, 0), 0);
    assert_eq!(t0.f.lp, 2016.0);
    assert_eq!(t2.f.lp, 2016.0);
}

/// Must-Fix #9: Mixed plain and compensated shadow writes to the same cell
/// must apply compensation per write (starting at 1e16, alternating plain +1
/// and compensated +1 over 64 trips leaves compensation 64.0).
#[test]
fn for_block_simd_mixed_comp_shadow_writes() {
    use crate::slr1_gen::{FOR_BLOCK, FOR_CHUNK_REDUCE, K_COMPENSATED};
    for &force_soa in &[false, true] {
        let n = 64usize;
        let mut b = Builder::default();
        let fwd = b.begin_function();
        let acc = b.arg(1, 0);
        let lo = b.konst(0.0);
        let hi = b.konst((n - 1) as f64);
        let one = b.konst(1.0);
        let loop_idx_before = b.ops.len();
        b.for_loop(lo, hi, &[], |b, _iv, _| {
            if force_soa {
                let _l = b.unary(un::LOG, one);
            }
            // First write: plain (uncompensated).
            b.emit(op::ADJ_ACCUM, A_WHOLE, 0, &[acc, one], &[], 0, 0, 0);
            // Second write: compensated.
            b.emit(op::ADJ_ACCUM, A_WHOLE, 0, &[acc, one], &[], 0, 0, 0);
            b.ops.last_mut().unwrap().flags |= K_COMPENSATED;
            vec![]
        });
        b.cells(fwd, &[acc]);
        let comp_at = b.functions[fwd as usize].n_adj;
        b.functions[fwd as usize].cells.push(comp_at);
        b.functions[fwd as usize].n_adj += 1;
        b.functions[fwd as usize].comp = vec![1, crate::slr1::NONE];
        for oi in loop_idx_before..b.ops.len() {
            if b.ops[oi].kind == op::FOR {
                b.ops[oi].law |= FOR_BLOCK | FOR_CHUNK_REDUCE;
            }
        }
        b.entries[0] = fwd;
        let slr = b.serialize(&offsets());
        let table = callouts();
        let j0 = jit(&slr, 0);
        let j2 = jit(&slr, 2);
        let n_adj = b.functions[fwd as usize].n_adj;
        let mut t0 = TestFrame::new(&b, n_adj, vec![0.0], &table);
        let mut t2 = TestFrame::new(&b, n_adj, vec![0.0], &table);
        t0.adj[0] = 1e16;
        t2.adj[0] = 1e16;
        assert_eq!(t0.run(&j0, 0), 0);
        assert_eq!(t2.run(&j2, 0), 0);
        // Under FOR_CHUNK_REDUCE, both O0 and O2 use canonical 64-lane chunk
        // reduction: plain 1e16 + 64.0 = 1e16 + 64.0, then compensated
        // fold_comp_pair(1e16 + 64.0, 0.0, 64.0, 0.0) = (1e16 + 128.0, 0.0).
        assert_eq!(t0.adj[0], 1e16 + 128.0, "soa={force_soa} O0 adj");
        assert_eq!(t0.adj[1], 0.0, "soa={force_soa} O0 comp");
        assert_eq!(t2.adj[0], 1e16 + 128.0, "soa={force_soa} simd adj");
        assert_eq!(t2.adj[1], 0.0, "soa={force_soa} simd comp");
    }
}

/// Must-Fix #10: BinaryRule::Add with repeated destination (da == db) must
/// preserve exact scalar addition order (starting at 1e16 with seed 1.0 stays
/// 1e16, never regrouping 1+1=2 before adding to 1e16).
#[test]
fn for_block_simd_repeated_dst_in_binary_rule() {
    use crate::slr1_gen::{FOR_BLOCK, FOR_CHUNK_REDUCE};
    for &force_soa in &[false, true] {
        let n = 64usize;
        let mut b = Builder::default();
        let fwd = b.begin_function();
        let acc = b.arg(1, 0);
        let lo = b.konst(0.0);
        let hi = b.konst((n - 1) as f64);
        let one = b.konst(1.0);
        let loop_idx_before = b.ops.len();
        b.for_loop(lo, hi, &[], |b, _iv, _| {
            if force_soa {
                let _l = b.unary(un::LOG, one);
            }
            b.emit(
                op::ADJ_ACCUM,
                adj::BINARY_RULE,
                0,
                &[acc, acc, acc, acc, acc, one],
                &[],
                0,
                0,
                (B_ADD as u32) | (1 << 16) | (1 << 17),
            );
            vec![]
        });
        b.cells(fwd, &[acc]);
        for oi in loop_idx_before..b.ops.len() {
            if b.ops[oi].kind == op::FOR {
                b.ops[oi].law |= FOR_BLOCK | FOR_CHUNK_REDUCE;
            }
        }
        b.entries[0] = fwd;
        let slr = b.serialize(&offsets());
        let table = callouts();
        let j0 = jit(&slr, 0);
        let j2 = jit(&slr, 2);
        let n_adj = b.functions[fwd as usize].n_adj;
        let mut t0 = TestFrame::new(&b, n_adj, vec![0.0], &table);
        let mut t2 = TestFrame::new(&b, n_adj, vec![0.0], &table);
        t0.adj[0] = 1e16;
        t2.adj[0] = 1e16;
        assert_eq!(t0.run(&j0, 0), 0);
        assert_eq!(t2.run(&j2, 0), 0);
        // Under FOR_CHUNK_REDUCE, both O0 and O2 reduce each operand's 64 ones
        // -> 64.0, so 1e16 + 64.0 + 64.0 = 1e16 + 128.0 in both reg-fused and SoA.
        assert_eq!(t0.adj[0], 1e16 + 128.0, "soa={force_soa} O0");
        assert_eq!(t2.adj[0], 1e16 + 128.0, "soa={force_soa} simd");
    }
}

/// Overflow safety (cold sequential fallback) + cross-chunk compensated
/// two_sum: verifies DBL_MAX/-DBL_MAX in lanes (0,1,8,9) and (0,2,8,10) -> 0.0
/// at N=64, and cross-chunk cancellation (1e16 in chunk 0, 1.0 in chunk 1,
/// -1e16 in chunk 2; plus 1e16/-1e16/1.0 across chunks 0/1/2) -> exact 1.0 at
/// N=256 with K_COMPENSATED, bit-identical across O0/O2 and reg-fused/SoA.
/// (Per TESTING.md PR #752 contract `|y - t| <= 20 * U * S`, intra-chunk
/// 64-lane 4xF64X2 plain fadd is ~10x more accurate than sequential sum;
/// outer two_sum handles cross-chunk cancellation.)
#[test]
fn for_block_simd_cancellation_and_overflow() {
    use crate::slr1_gen::{FOR_BLOCK, FOR_CHUNK_REDUCE, K_COMPENSATED};
    for &force_soa in &[false, true] {
        for &comp in &[false, true] {
            let n = 64usize;
            let mut b = Builder::default();
            let fwd = b.begin_function();
            let x = b.arg(n as i32, 0);
            let lo = b.konst(0.0);
            let hi = b.konst((n - 1) as f64);
            let one = b.konst(1.0);
            let from = b.ops.len();
            b.for_loop(lo, hi, &[], |b, iv, _| {
                if force_soa {
                    let _l = b.unary(un::LOG, one);
                }
                let xi = b.extract(x, iv);
                b.target_add(xi);
                if comp {
                    b.ops.last_mut().unwrap().flags |= K_COMPENSATED;
                }
                vec![]
            });
            for oi in from..b.ops.len() {
                if b.ops[oi].kind == op::FOR {
                    b.ops[oi].law |= FOR_BLOCK | FOR_CHUNK_REDUCE;
                }
            }
            b.entries[0] = fwd;
            let slr = b.serialize(&offsets());
            let table = callouts();
            let j0 = jit(&slr, 0);
            let j2 = jit(&slr, 2);

            // Case 1a: DBL_MAX, -DBL_MAX in lanes 0, 1, 8, 9 -> 0.0 (no Inf/NaN).
            let mut d1 = vec![0.0; n];
            d1[0] = f64::MAX;
            d1[1] = -f64::MAX;
            d1[8] = f64::MAX;
            d1[9] = -f64::MAX;
            let mut t0 = TestFrame::new(&b, 0, d1.clone(), &table);
            let mut t2 = TestFrame::new(&b, 0, d1, &table);
            assert_eq!(t0.run(&j0, 0), 0);
            assert_eq!(t2.run(&j2, 0), 0);
            assert_eq!(t0.f.lp + t0.f.lp_comp, 0.0);
            assert_eq!(t2.f.lp + t2.f.lp_comp, 0.0);
            assert_eq!(t0.f.lp.to_bits(), t2.f.lp.to_bits());

            // Case 1b: DBL_MAX, -DBL_MAX in lanes 0, 2, 8, 10 -> 0.0 (no Inf/NaN).
            let mut d1b = vec![0.0; n];
            d1b[0] = f64::MAX;
            d1b[2] = -f64::MAX;
            d1b[8] = f64::MAX;
            d1b[10] = -f64::MAX;
            let mut t0 = TestFrame::new(&b, 0, d1b.clone(), &table);
            let mut t2 = TestFrame::new(&b, 0, d1b, &table);
            assert_eq!(t0.run(&j0, 0), 0);
            assert_eq!(t2.run(&j2, 0), 0);
            assert_eq!(t0.f.lp + t0.f.lp_comp, 0.0);
            assert_eq!(t2.f.lp + t2.f.lp_comp, 0.0);
            assert_eq!(t0.f.lp.to_bits(), t2.f.lp.to_bits());
        }

        // Case 2: Cross-chunk cancellation at N=256 with K_COMPENSATED via
        // outer two_sum (once per 64-lane chunk).
        let n = 256usize;
        let mut b = Builder::default();
        let fwd = b.begin_function();
        let x = b.arg(n as i32, 0);
        let lo = b.konst(0.0);
        let hi = b.konst((n - 1) as f64);
        let one = b.konst(1.0);
        let from = b.ops.len();
        b.for_loop(lo, hi, &[], |b, iv, _| {
            if force_soa {
                let _l = b.unary(un::LOG, one);
            }
            let xi = b.extract(x, iv);
            b.target_add(xi);
            b.ops.last_mut().unwrap().flags |= K_COMPENSATED;
            vec![]
        });
        for oi in from..b.ops.len() {
            if b.ops[oi].kind == op::FOR {
                b.ops[oi].law |= FOR_BLOCK | FOR_CHUNK_REDUCE;
            }
        }
        b.entries[0] = fwd;
        let slr = b.serialize(&offsets());
        let table = callouts();
        let j0 = jit(&slr, 0);
        let j2 = jit(&slr, 2);

        // 2a: 1e16 in chunk 0, -1e16 in chunk 1, 1.0 in chunk 2 -> exact 1.0.
        let mut d2a = vec![0.0; n];
        d2a[0] = 1e16;
        d2a[64] = -1e16;
        d2a[128] = 1.0;
        let mut t0 = TestFrame::new(&b, 0, d2a.clone(), &table);
        let mut t2 = TestFrame::new(&b, 0, d2a, &table);
        assert_eq!(t0.run(&j0, 0), 0);
        assert_eq!(t2.run(&j2, 0), 0);
        assert_eq!(t0.f.lp + t0.f.lp_comp, 1.0);
        assert_eq!(t2.f.lp + t2.f.lp_comp, 1.0);
        assert_eq!(t0.f.lp.to_bits(), t2.f.lp.to_bits());
        assert_eq!(t0.f.lp_comp.to_bits(), t2.f.lp_comp.to_bits());

        // 2b: 1e16 in chunk 0, 1.0 in chunk 1, -1e16 in chunk 2 -> exact 1.0
        // (exercises outer two_sum error preservation across chunks).
        let mut d2b = vec![0.0; n];
        d2b[0] = 1e16;
        d2b[64] = 1.0;
        d2b[128] = -1e16;
        let mut t0 = TestFrame::new(&b, 0, d2b.clone(), &table);
        let mut t2 = TestFrame::new(&b, 0, d2b, &table);
        assert_eq!(t0.run(&j0, 0), 0);
        assert_eq!(t2.run(&j2, 0), 0);
        assert_eq!(t0.f.lp + t0.f.lp_comp, 1.0);
        assert_eq!(t2.f.lp + t2.f.lp_comp, 1.0);
        assert_eq!(t0.f.lp.to_bits(), t2.f.lp.to_bits());
        assert_eq!(t0.f.lp_comp.to_bits(), t2.f.lp_comp.to_bits());
    }
}

/// Marks every For op emitted at or after `from` with FOR_BLOCK.
fn mark_for_block(b: &mut Builder, from: usize) {
    use crate::slr1_gen::FOR_BLOCK;
    for oi in from..b.ops.len() {
        if b.ops[oi].kind == op::FOR {
            b.ops[oi].law |= FOR_BLOCK;
        }
    }
}

/// A bit tape of 4096 bits for a frame, so that no push grows it.
fn give_bit_tape(t: &mut TestFrame, words: &mut [u64]) {
    t.f.tape_bits = words.as_mut_ptr() as usize;
    t.f.bit_cap = (words.len() * 64) as i64;
    t.f.bit_top = 0;
}

/// R2 Must-Fix #1: a value-producing If carrying IF_PUSH_BIT pushes one
/// branch bit per trip. Both SIMD schedules must keep it (by running the
/// scalar loop): 64 trips leave bit_top = 64 and the same bits, and a loop
/// failing at trip 70 leaves the 71 bits of the scalar loop.
#[test]
fn for_block_simd_if_push_bit_keeps_tape() {
    use crate::slr1_gen::IF_PUSH_BIT;
    for &force_soa in &[false, true] {
        for &fail_at in &[None, Some(70usize)] {
            let n = if fail_at.is_some() { 130usize } else { 64 };
            let mut b = Builder::default();
            let fwd = b.begin_function();
            let x = b.arg(n as i32, 0);
            let lo = b.konst(0.0);
            let hi = b.konst((n - 1) as f64);
            let zero = b.konst(0.0);
            let half = b.konst(0.5);
            let one = b.konst(1.0);
            let msg = b.messages.len() as u32;
            b.messages.push(b"neg lane".to_vec());
            let from = b.ops.len();
            b.for_loop(lo, hi, &[], |b, iv, _| {
                let xi = b.extract(x, iv);
                if force_soa {
                    let _l = b.unary(un::LOG, one);
                }
                let cond = b.cmp(C_GT, xi, half);
                let sel = b.if_else(cond, 1, |_| vec![xi], |_| vec![zero]);
                b.ops.last_mut().unwrap().law |= IF_PUSH_BIT;
                b.target_add(sel[0]);
                let bad = b.cmp(cmp::LT, xi, zero);
                b.if_else(
                    bad,
                    0,
                    |b| {
                        b.emit(op::REJECT, 0, 0, &[xi], &[], 0, 0, msg);
                        vec![]
                    },
                    |_| vec![],
                );
                vec![]
            });
            mark_for_block(&mut b, from);
            b.entries[0] = fwd;
            let mut data: Vec<f64> = (0..n).map(|k| 0.1 + 0.02 * (k as f64)).collect();
            if let Some(f) = fail_at {
                data[f] = -1.0;
            }
            let slr = b.serialize(&offsets());
            let table = callouts();
            let j0 = jit(&slr, 0);
            let j2 = jit(&slr, 2);
            let mut w0 = vec![0u64; 64];
            let mut w2 = vec![0u64; 64];
            let mut t0 = TestFrame::new(&b, 0, data.clone(), &table);
            let mut t2 = TestFrame::new(&b, 0, data, &table);
            give_bit_tape(&mut t0, &mut w0);
            give_bit_tape(&mut t2, &mut w2);
            let want_rc = i32::from(fail_at.is_some());
            assert_eq!(t0.run(&j0, 0), want_rc);
            assert_eq!(t2.run(&j2, 0), want_rc);
            let want_bits = fail_at.map_or(64, |f| f as i64 + 1);
            let tag = format!("soa={force_soa} fail={fail_at:?}");
            assert_eq!(t0.f.bit_top, want_bits, "{tag}: scalar bit_top");
            assert_eq!(t2.f.bit_top, want_bits, "{tag}: simd bit_top");
            assert_eq!(w0, w2, "{tag}: bits");
            assert_eq!(t0.f.lp.to_bits(), t2.f.lp.to_bits(), "{tag}: lp");
        }
    }
}

/// R2 Must-Fix #2: an outer AdjAccum::Whole carrying OP_FLAG_ADJ_OVERWRITE
/// stores instead of adding: overwriting with 1 over 64 trips leaves 1, not
/// 64, in both SIMD schedules.
#[test]
fn for_block_simd_adj_overwrite_outer() {
    use crate::slr1_gen::OP_FLAG_ADJ_OVERWRITE;
    for &force_soa in &[false, true] {
        let n = 64usize;
        let mut b = Builder::default();
        let fwd = b.begin_function();
        let acc = b.arg(1, 0);
        let lo = b.konst(0.0);
        let hi = b.konst((n - 1) as f64);
        let one = b.konst(1.0);
        let from = b.ops.len();
        b.for_loop(lo, hi, &[], |b, _iv, _| {
            if force_soa {
                let _l = b.unary(un::LOG, one);
            }
            b.emit(op::ADJ_ACCUM, A_WHOLE, 0, &[acc, one], &[], 0, 0, 0);
            b.ops.last_mut().unwrap().flags |= OP_FLAG_ADJ_OVERWRITE;
            vec![]
        });
        b.cells(fwd, &[acc]);
        mark_for_block(&mut b, from);
        for oi in from..b.ops.len() {
            if b.ops[oi].kind == op::FOR {
                b.ops[oi].law |= crate::slr1_gen::FOR_CHUNK_REDUCE;
            }
        }
        b.entries[0] = fwd;
        let slr = b.serialize(&offsets());
        let table = callouts();
        let j0 = jit(&slr, 0);
        let j2 = jit(&slr, 2);
        let n_adj = b.functions[fwd as usize].n_adj;
        let mut t0 = TestFrame::new(&b, n_adj, vec![0.0], &table);
        let mut t2 = TestFrame::new(&b, n_adj, vec![0.0], &table);
        t0.adj[0] = 5.0;
        t2.adj[0] = 5.0;
        assert_eq!(t0.run(&j0, 0), 0);
        assert_eq!(t2.run(&j2, 0), 0);
        assert_eq!(t0.adj[0], 1.0, "soa={force_soa} scalar");
        assert_eq!(t2.adj[0], 1.0, "soa={force_soa} simd");
    }
}

/// R2 Must-Fix #2: a body-local cell first written by an overwriting
/// AdjAccum::Whole (no AdjZero) must hold exactly that value: the SoA
/// schedule must not add it to an uninitialized tile. lp = sum(1 + x[i]).
#[test]
fn for_block_simd_adj_overwrite_local_cell() {
    use crate::slr1_gen::OP_FLAG_ADJ_OVERWRITE;
    for &force_soa in &[false, true] {
        let n = 64usize;
        let mut b = Builder::default();
        let fwd = b.begin_function();
        let x = b.arg(n as i32, 0);
        let lo = b.konst(0.0);
        let hi = b.konst((n - 1) as f64);
        let one = b.konst(1.0);
        let two = b.konst(2.0);
        let from = b.ops.len();
        let mut cell_vs = vec![];
        b.for_loop(lo, hi, &[], |b, iv, _| {
            if force_soa {
                let _l = b.unary(un::LOG, one);
            }
            let xi = b.extract(x, iv);
            let z = b.binary(B_MUL, xi, two);
            cell_vs.push(z);
            b.emit(op::ADJ_ACCUM, A_WHOLE, 0, &[z, one], &[], 0, 0, 0);
            b.ops.last_mut().unwrap().flags |= OP_FLAG_ADJ_OVERWRITE;
            b.emit(op::ADJ_ACCUM, A_WHOLE, 0, &[z, xi], &[], 0, 0, 0);
            let dz = b.value(1, 0);
            b.emit(op::ADJ_READ, 0, 0, &[z], &[dz], 0, 0, 0);
            b.target_add(dz);
            vec![]
        });
        b.cells(fwd, &cell_vs);
        mark_for_block(&mut b, from);
        for oi in from..b.ops.len() {
            if b.ops[oi].kind == op::FOR {
                b.ops[oi].law |= crate::slr1_gen::FOR_CHUNK_REDUCE;
            }
        }
        b.entries[0] = fwd;
        let data: Vec<f64> = (0..n).map(|k| 0.25 * (k as f64)).collect();
        let want: f64 = data.iter().fold(0.0, |s, &v| s + (1.0 + v));
        let slr = b.serialize(&offsets());
        let table = callouts();
        let j0 = jit(&slr, 0);
        let j2 = jit(&slr, 2);
        let n_adj = b.functions[fwd as usize].n_adj;
        let mut t0 = TestFrame::new(&b, n_adj, data.clone(), &table);
        let mut t2 = TestFrame::new(&b, n_adj, data, &table);
        t0.adj.fill(f64::NAN);
        t2.adj.fill(f64::NAN);
        assert_eq!(t0.run(&j0, 0), 0);
        assert_eq!(t2.run(&j2, 0), 0);
        assert_eq!(t0.f.lp, want, "soa={force_soa} scalar");
        assert_eq!(t2.f.lp.to_bits(), want.to_bits(), "soa={force_soa} simd");
    }
}

/// R2 Must-Fix #4: a SelectRoute whose route is not taken writes nothing in
/// scalar code, so an adjoint of -0.0 stays -0.0 (bit-exact), both for an
/// outer shadow cell and for a body-local cell (observed through 1/d = -inf).
#[test]
fn for_block_simd_select_route_keeps_negative_zero() {
    for &force_soa in &[false, true] {
        let n = 64usize;
        let mut b = Builder::default();
        let fwd = b.begin_function();
        let x = b.arg(n as i32, 0);
        let acc = b.arg(1, n as u32);
        let lo = b.konst(0.0);
        let hi = b.konst((n - 1) as f64);
        let one = b.konst(1.0);
        let zero = b.konst(0.0);
        let nzero = b.konst(-0.0);
        let from = b.ops.len();
        let mut cell_vs = vec![acc];
        b.for_loop(lo, hi, &[], |b, iv, _| {
            if force_soa {
                let _l = b.unary(un::LOG, one);
            }
            let xi = b.extract(x, iv);
            // x is positive, so the route (taken when x < 0) never is.
            let cond = b.cmp(cmp::LT, xi, zero);
            b.emit(
                op::ADJ_ACCUM,
                adj::SELECT_ROUTE,
                0,
                &[acc, cond, xi],
                &[],
                0,
                0,
                1,
            );
            let z = b.binary(B_MUL, xi, one);
            cell_vs.push(z);
            b.emit(op::ADJ_ACCUM, adj::ASSIGN, 0, &[z, nzero], &[], 0, 0, 0);
            b.emit(
                op::ADJ_ACCUM,
                adj::SELECT_ROUTE,
                0,
                &[z, cond, xi],
                &[],
                0,
                0,
                1,
            );
            let dz = b.value(1, 0);
            b.emit(op::ADJ_READ, 0, 0, &[z], &[dz], 0, 0, 0);
            let inv = b.unary(U_INV, dz);
            b.target_add(inv);
            vec![]
        });
        b.cells(fwd, &cell_vs);
        mark_for_block(&mut b, from);
        for oi in from..b.ops.len() {
            if b.ops[oi].kind == op::FOR {
                b.ops[oi].law |= crate::slr1_gen::FOR_CHUNK_REDUCE;
            }
        }
        b.entries[0] = fwd;
        let mut data: Vec<f64> = (0..n).map(|k| 1.0 + (k as f64)).collect();
        data.push(0.0);
        let slr = b.serialize(&offsets());
        let table = callouts();
        let j0 = jit(&slr, 0);
        let j2 = jit(&slr, 2);
        let n_adj = b.functions[fwd as usize].n_adj;
        let mut t0 = TestFrame::new(&b, n_adj, data.clone(), &table);
        let mut t2 = TestFrame::new(&b, n_adj, data, &table);
        t0.adj[0] = -0.0;
        t2.adj[0] = -0.0;
        assert_eq!(t0.run(&j0, 0), 0);
        assert_eq!(t2.run(&j2, 0), 0);
        let tag = format!("soa={force_soa}");
        assert_eq!(
            t0.adj[0].to_bits(),
            (-0.0f64).to_bits(),
            "{tag}: scalar outer"
        );
        assert_eq!(
            t2.adj[0].to_bits(),
            (-0.0f64).to_bits(),
            "{tag}: simd outer"
        );
        assert_eq!(t0.f.lp, f64::NEG_INFINITY, "{tag}: scalar local");
        assert_eq!(t2.f.lp, f64::NEG_INFINITY, "{tag}: simd local");
    }
}

/// R3 Must-Fix #3: a false kCompensated SelectRoute targeting an outer shadow
/// cell must preserve bit-exact -0.0 in BOTH the adjoint cell AND its
/// compensation cell across scalar JIT, reg-fused SIMD, and SoA SIMD.
#[test]
fn for_block_simd_select_route_compensated_keeps_negative_zero() {
    for &force_soa in &[false, true] {
        let n = 64usize;
        let mut b = Builder::default();
        let fwd = b.begin_function();
        let x = b.arg(n as i32, 0);
        let acc = b.arg(1, n as u32);
        let acc_comp = b.scalar();
        let lo = b.konst(0.0);
        let hi = b.konst((n - 1) as f64);
        let one = b.konst(1.0);
        let zero = b.konst(0.0);
        let from = b.ops.len();
        b.for_loop(lo, hi, &[], |b, iv, _| {
            if force_soa {
                let _l = b.unary(un::LOG, one);
            }
            let xi = b.extract(x, iv);
            let cond = b.cmp(cmp::LT, xi, zero);
            b.emit(
                op::ADJ_ACCUM,
                adj::SELECT_ROUTE,
                0,
                &[acc, cond, xi],
                &[],
                0,
                0,
                1,
            );
            b.ops.last_mut().unwrap().flags = K_COMPENSATED;
            vec![]
        });
        b.cells(fwd, &[acc, acc_comp]);
        b.functions[fwd as usize].comp = vec![1, NONE];
        mark_for_block(&mut b, from);
        for oi in from..b.ops.len() {
            if b.ops[oi].kind == op::FOR {
                b.ops[oi].law |= crate::slr1_gen::FOR_CHUNK_REDUCE;
            }
        }
        b.entries[0] = fwd;
        let mut data: Vec<f64> = (0..n).map(|k| 1.0 + (k as f64)).collect();
        data.push(0.0);
        let slr = b.serialize(&offsets());
        let table = callouts();
        let j0 = jit(&slr, 0);
        let j2 = jit(&slr, 2);
        let n_adj = b.functions[fwd as usize].n_adj;
        let mut t0 = TestFrame::new(&b, n_adj, data.clone(), &table);
        let mut t2 = TestFrame::new(&b, n_adj, data, &table);
        t0.adj[0] = -0.0;
        t0.adj[1] = -0.0;
        t2.adj[0] = -0.0;
        t2.adj[1] = -0.0;
        assert_eq!(t0.run(&j0, 0), 0);
        assert_eq!(t2.run(&j2, 0), 0);
        let tag = format!("soa={force_soa}");
        assert_eq!(
            t0.adj[0].to_bits(),
            (-0.0f64).to_bits(),
            "{tag}: scalar adj"
        );
        assert_eq!(
            t0.adj[1].to_bits(),
            (-0.0f64).to_bits(),
            "{tag}: scalar comp"
        );
        assert_eq!(t2.adj[0].to_bits(), (-0.0f64).to_bits(), "{tag}: simd adj");
        assert_eq!(t2.adj[1].to_bits(), (-0.0f64).to_bits(), "{tag}: simd comp");
    }
}

/// R3 Must-Fix #2: a valid wrapped affine index (iv = INT_MIN..INT_MIN+63,
/// idx = IAdd(iv, INT_MIN) -> 0..63) beside block math stays on the SIMD block
/// math schedule instead of falling back to scalar replay.
#[test]
fn for_block_simd_wrapped_affine_index_with_block_math() {
    let n = 64usize;
    let mut b = Builder::default();
    let fwd = b.begin_function();
    let x = b.arg(n as i32, 0);
    let lo = b.konst(i32::MIN as f64);
    let hi = b.konst((i32::MIN + (n as i32) - 1) as f64);
    let from = b.ops.len();
    b.for_loop(lo, hi, &[], |b, iv, _| {
        let off = b.konst(i32::MIN as f64);
        let idx = b.binary(B_IADD, iv, off);
        let xi = b.extract(x, idx);
        let lx = b.unary(un::LOG, xi);
        b.target_add(lx);
        vec![]
    });
    mark_for_block(&mut b, from);
    b.entries[0] = fwd;
    let data = vec![0.02096f64; n];
    let slr = b.serialize(&offsets());
    let table = callouts();
    let j2 = jit(&slr, 2);
    let mut t2 = TestFrame::new(&b, 0, data.clone(), &table);
    assert_eq!(t2.run(&j2, 0), 0);

    // Compare against the same loop without wrapped indexing (iv = 0..63) so
    // both run the exact same block-math schedule.
    let mut b_ref = Builder::default();
    let fwd_ref = b_ref.begin_function();
    let x_ref = b_ref.arg(n as i32, 0);
    let lo_ref = b_ref.konst(0.0);
    let hi_ref = b_ref.konst((n - 1) as f64);
    let from_ref = b_ref.ops.len();
    b_ref.for_loop(lo_ref, hi_ref, &[], |b, iv, _| {
        let xi = b.extract(x_ref, iv);
        let lx = b.unary(un::LOG, xi);
        b.target_add(lx);
        vec![]
    });
    mark_for_block(&mut b_ref, from_ref);
    b_ref.entries[0] = fwd_ref;
    let slr_ref = b_ref.serialize(&offsets());
    let j2_ref = jit(&slr_ref, 2);
    let mut t2_ref = TestFrame::new(&b_ref, 0, data, &table);
    assert_eq!(t2_ref.run(&j2_ref, 0), 0);
    assert_eq!(
        t2.f.lp.to_bits(),
        t2_ref.f.lp.to_bits(),
        "wrapped affine index must stay on block math schedule"
    );
}

/// R2 Must-Fix #3: log/exp/log1p of a scalar from outside the body compute
/// scalar libm once (as the interpreter does, lane by lane), not block math
/// on a broadcast tile, so the sum of 64 trips matches the scalar loop.
#[test]
fn for_block_simd_outer_scalar_block_math() {
    for &sub in &[un::LOG, un::EXP, un::LOG1P] {
        let n = 64usize;
        let mut b = Builder::default();
        let fwd = b.begin_function();
        let s = b.arg(1, 0);
        let lo = b.konst(0.0);
        let hi = b.konst((n - 1) as f64);
        let from = b.ops.len();
        b.for_loop(lo, hi, &[], |b, _iv, _| {
            let l = b.unary(sub, s);
            b.target_add(l);
            vec![]
        });
        mark_for_block(&mut b, from);
        for oi in from..b.ops.len() {
            if b.ops[oi].kind == op::FOR {
                b.ops[oi].law |= crate::slr1_gen::FOR_CHUNK_REDUCE;
            }
        }
        b.entries[0] = fwd;
        let slr = b.serialize(&offsets());
        let table = callouts();
        let j0 = jit(&slr, 0);
        let j2 = jit(&slr, 2);
        let mut t0 = TestFrame::new(&b, 0, vec![0.02096], &table);
        let mut t2 = TestFrame::new(&b, 0, vec![0.02096], &table);
        assert_eq!(t0.run(&j0, 0), 0);
        assert_eq!(t2.run(&j2, 0), 0);
        let x = 0.02096f64;
        let y = match sub {
            un::LOG => x.ln(),
            un::EXP => x.exp(),
            _ => x.ln_1p(),
        };
        let want = chunk_reduce_64_ref(&[y; 64]);
        assert_eq!(t2.f.lp.to_bits(), want.to_bits(), "sub={sub}");
    }
}

/// R2 Should-Fix (#3 coverage): ISub, IMul, INeg and an affine IV offset
/// that wraps (iv + i32::MAX) use wrapping i32 arithmetic in both schedules.
#[test]
fn for_block_simd_int_wrapping_all_ops() {
    let n = 64usize;
    let imax = i32::MAX;
    let imin = i32::MIN;
    let want_sub = 64.0 * f64::from(imin.wrapping_sub(1));
    let want_mul = 64.0 * f64::from(imax.wrapping_mul(2));
    let want_neg = 64.0 * f64::from(imin.wrapping_neg());
    let want_aff: f64 = (0..n as i32).map(|i| f64::from(i.wrapping_add(imax))).sum();
    for &force_soa in &[false, true] {
        for (case, want) in [
            ("isub", want_sub),
            ("imul", want_mul),
            ("ineg", want_neg),
            ("affine", want_aff),
        ] {
            let mut b = Builder::default();
            let fwd = b.begin_function();
            let lo = b.konst(0.0);
            let hi = b.konst((n - 1) as f64);
            let kmax = b.konst(f64::from(imax));
            let kmin = b.konst(f64::from(imin));
            let one = b.konst(1.0);
            let two = b.konst(2.0);
            let from = b.ops.len();
            b.for_loop(lo, hi, &[], |b, iv, _| {
                if force_soa {
                    let _l = b.unary(un::LOG, one);
                }
                let v = match case {
                    "isub" => b.binary(B_ISUB, kmin, one),
                    "imul" => b.binary(B_IMUL, kmax, two),
                    "ineg" => b.unary(un::INEG, kmin),
                    _ => {
                        let c = b.konst(f64::from(imax));
                        b.binary(B_IADD, iv, c)
                    }
                };
                b.target_add(v);
                vec![]
            });
            mark_for_block(&mut b, from);
            b.entries[0] = fwd;
            let slr = b.serialize(&offsets());
            let table = callouts();
            let j0 = jit(&slr, 0);
            let j2 = jit(&slr, 2);
            let mut t0 = TestFrame::new(&b, 0, vec![], &table);
            let mut t2 = TestFrame::new(&b, 0, vec![], &table);
            assert_eq!(t0.run(&j0, 0), 0);
            assert_eq!(t2.run(&j2, 0), 0);
            let tag = format!("soa={force_soa} case={case}");
            assert_eq!(t0.f.lp, want, "{tag}: scalar");
            assert_eq!(t2.f.lp.to_bits(), want.to_bits(), "{tag}: simd");
        }
    }
}

/// R2 Should-Fix (#4 coverage): two body values sharing one adjoint cell
/// (local-cell alias) accumulate into one cell: 1 + 2 per trip, so the
/// sum of the adjoint reads over 64 trips is 192.
#[test]
fn for_block_simd_aliased_local_cells() {
    for &force_soa in &[false, true] {
        let n = 64usize;
        let mut b = Builder::default();
        let fwd = b.begin_function();
        let x = b.arg(n as i32, 0);
        let lo = b.konst(0.0);
        let hi = b.konst((n - 1) as f64);
        let one = b.konst(1.0);
        let two = b.konst(2.0);
        let from = b.ops.len();
        let mut zs = (0, 0);
        b.for_loop(lo, hi, &[], |b, iv, _| {
            if force_soa {
                let _l = b.unary(un::LOG, one);
            }
            let xi = b.extract(x, iv);
            let z1 = b.binary(B_MUL, xi, one);
            let z2 = b.binary(B_MUL, xi, two);
            zs = (z1, z2);
            b.emit(op::ADJ_ZERO, 0, 0, &[z1], &[], 0, 0, 0);
            b.emit(op::ADJ_ACCUM, A_WHOLE, 0, &[z1, one], &[], 0, 0, 0);
            b.emit(op::ADJ_ACCUM, A_WHOLE, 0, &[z2, two], &[], 0, 0, 0);
            let d = b.value(1, 0);
            b.emit(op::ADJ_READ, 0, 0, &[z1], &[d], 0, 0, 0);
            b.target_add(d);
            vec![]
        });
        b.cells(fwd, &[zs.0, zs.1]);
        // Both values share cell 0 (one storage offset).
        b.functions[fwd as usize].val_to_cell[zs.1 as usize] = 0;
        mark_for_block(&mut b, from);
        for oi in from..b.ops.len() {
            if b.ops[oi].kind == op::FOR {
                b.ops[oi].law |= crate::slr1_gen::FOR_CHUNK_REDUCE;
            }
        }
        b.entries[0] = fwd;
        let data: Vec<f64> = (0..n).map(|k| k as f64).collect();
        let slr = b.serialize(&offsets());
        let table = callouts();
        let j0 = jit(&slr, 0);
        let j2 = jit(&slr, 2);
        let n_adj = b.functions[fwd as usize].n_adj;
        let mut t0 = TestFrame::new(&b, n_adj, data.clone(), &table);
        let mut t2 = TestFrame::new(&b, n_adj, data, &table);
        assert_eq!(t0.run(&j0, 0), 0);
        assert_eq!(t2.run(&j2, 0), 0);
        assert_eq!(t0.f.lp, 192.0, "soa={force_soa} scalar");
        assert_eq!(t2.f.lp, 192.0, "soa={force_soa} simd");
    }
}

/// R2 Should-Fix (#4 coverage): two AdjAccum::Index writes to overlapping
/// slices of one outer vector at different offsets (g[i] and g[i + 1]) form
/// a cross-trip dependency, so SIMD must keep the scalar order of additions:
/// g[k] gets 1.0 from trip k - 1 and then 1e16 from trip k.
#[test]
fn for_block_simd_overlapping_index_dsts() {
    for &force_soa in &[false, true] {
        let n = 64usize;
        let mut b = Builder::default();
        let fwd = b.begin_function();
        let g = b.arg(n as i32 + 1, 0);
        let lo = b.konst(0.0);
        let hi = b.konst((n - 1) as f64);
        let one = b.konst(1.0);
        let big = b.konst(1e16);
        let from = b.ops.len();
        b.for_loop(lo, hi, &[], |b, iv, _| {
            if force_soa {
                let _l = b.unary(un::LOG, one);
            }
            let c1 = b.konst(1.0);
            let next = b.binary(B_IADD, iv, c1);
            b.emit(op::ADJ_ACCUM, A_INDEX, 0, &[g, big, iv], &[], 0, 0, 0);
            b.emit(op::ADJ_ACCUM, A_INDEX, 0, &[g, one, next], &[], 0, 0, 0);
            vec![]
        });
        b.cells(fwd, &[g]);
        mark_for_block(&mut b, from);
        for oi in from..b.ops.len() {
            if b.ops[oi].kind == op::FOR {
                b.ops[oi].law |= crate::slr1_gen::FOR_CHUNK_REDUCE;
            }
        }
        b.entries[0] = fwd;
        let slr = b.serialize(&offsets());
        let table = callouts();
        let j0 = jit(&slr, 0);
        let j2 = jit(&slr, 2);
        let n_adj = b.functions[fwd as usize].n_adj;
        let data = vec![0.0; n + 1];
        let mut t0 = TestFrame::new(&b, n_adj, data.clone(), &table);
        let mut t2 = TestFrame::new(&b, n_adj, data, &table);
        t0.adj.fill(1.0);
        t2.adj.fill(1.0);
        assert_eq!(t0.run(&j0, 0), 0);
        assert_eq!(t2.run(&j2, 0), 0);
        // Scalar order: (1 + 1) + 1e16 = 1e16 + 2 for k in 1..n.
        assert_eq!(t0.adj[5], 1e16 + 2.0, "soa={force_soa} scalar");
        for k in 0..=n {
            assert_eq!(
                t0.adj[k].to_bits(),
                t2.adj[k].to_bits(),
                "soa={force_soa} adj[{k}] {} vs {}",
                t0.adj[k],
                t2.adj[k]
            );
        }
    }
}

/// Codex R2 Must-Fix #1: split-accumulator overflow `[DBL_MAX, -DBL_MAX,
/// DBL_MAX, -DBL_MAX]` at lanes `(0, 2, 8, 10)` and `(0, 1, 8, 9)` (both
/// triggering cold sequential fallback -> exact 0.0) plus N=256 cross-chunk
/// cancellation `(1e16, 1.0, -1e16)` across chunks 0/1/2 (exact 1.0 via outer
/// two_sum) in both reg-fused and SoA paths (with `AdjAccum::Index` to verify
/// overflow replay does not double-write).
#[test]
fn for_block_simd_chunk_overflow_and_split_cancel() {
    use crate::slr1_gen::{FOR_BLOCK, FOR_CHUNK_REDUCE, K_COMPENSATED};
    for &force_soa in &[false, true] {
        for &n in &[64usize, 256] {
            for &comp in &[false, true] {
                for &pattern in &[0usize, 1, 2] {
                    if pattern == 2 && (n < 256 || !comp) {
                        continue;
                    }
                    let mut b = Builder::default();
                    let fwd = b.begin_function();
                    let x = b.arg(n as i32, 0);
                    let g = b.arg(n as i32, n as u32);
                    let one = b.konst(1.0);
                    let lo = b.konst(0.0);
                    let hi = b.konst((n - 1) as f64);
                    let from = b.ops.len();
                    b.for_loop(lo, hi, &[], |b, iv, _| {
                        if force_soa {
                            let _l = b.unary(un::LOG, one);
                        }
                        let xi = b.extract(x, iv);
                        let oi = b.ops.len();
                        b.target_add(xi);
                        if comp {
                            b.ops[oi].flags |= K_COMPENSATED;
                        }
                        b.emit(op::ADJ_ACCUM, A_INDEX, 0, &[g, one, iv], &[], 0, 0, 0);
                        vec![]
                    });
                    b.cells(fwd, &[g]);
                    mark_for_block(&mut b, from);
                    for oi in from..b.ops.len() {
                        if b.ops[oi].kind == op::FOR {
                            b.ops[oi].law |= FOR_BLOCK | FOR_CHUNK_REDUCE;
                        }
                    }
                    b.entries[0] = fwd;
                    let mut data = vec![0.0; 2 * n];
                    if pattern == 0 {
                        data[0] = f64::MAX;
                        data[2] = -f64::MAX;
                        data[8] = f64::MAX;
                        data[10] = -f64::MAX;
                    } else if pattern == 1 {
                        data[0] = f64::MAX;
                        data[1] = -f64::MAX;
                        data[8] = f64::MAX;
                        data[9] = -f64::MAX;
                    } else {
                        data[0] = 1e16;
                        data[64] = 1.0;
                        data[128] = -1e16;
                    }
                    let want = if pattern == 2 { 1.0 } else { 0.0 };
                    let slr = b.serialize(&offsets());
                    let table = callouts();
                    let j2 = jit(&slr, 2);
                    let n_adj = b.functions[fwd as usize].n_adj;
                    let mut t2 = TestFrame::new(&b, n_adj, data, &table);
                    assert_eq!(t2.run(&j2, 0), 0);
                    let got = t2.f.lp + if comp { t2.f.lp_comp } else { 0.0 };
                    assert_eq!(
                        got, want,
                        "soa={force_soa} n={n} comp={comp} pat={pattern}: got={got} want={want}"
                    );
                    // Verify AdjAccum::Index was written exactly once per lane (not double-applied).
                    for (k, &v) in t2.adj.iter().enumerate().take(n) {
                        assert_eq!(
                            v.to_bits(),
                            1.0f64.to_bits(),
                            "soa={force_soa} n={n} comp={comp} pat={pattern}: adj[{k}]={v}"
                        );
                    }
                }
            }
        }
    }
}

/// Codex R2 Should-Fix: non-chunk SoA `SelectRoute` shadow flush must use
/// per-lane masks so untaken lanes do not run `two_sum` with `-0.0` (which
/// would flip initial `comp = -0.0` to `+0.0` before a later taken `+Inf`).
#[test]
fn for_block_simd_select_route_per_lane_mask_non_chunk() {
    use crate::slr1_gen::{adj, K_COMPENSATED};
    let n = 64usize;
    let mut b = Builder::default();
    let fwd = b.begin_function();
    let cond = b.arg(n as i32, 0);
    let seed = b.arg(n as i32, n as u32);
    let dst = b.arg(1, (2 * n) as u32);
    let one = b.konst(1.0);
    let lo = b.konst(0.0);
    let hi = b.konst((n - 1) as f64);
    let from = b.ops.len();
    b.for_loop(lo, hi, &[], |b, iv, _| {
        // Force SoA path without FOR_CHUNK_REDUCE.
        let _l = b.unary(un::LOG, one);
        let ci = b.extract(cond, iv);
        let si = b.extract(seed, iv);
        let oi = b.ops.len();
        b.emit(
            op::ADJ_ACCUM,
            adj::SELECT_ROUTE,
            0,
            &[dst, ci, si],
            &[],
            0,
            0,
            1,
        );
        b.ops[oi].flags |= K_COMPENSATED;
        vec![]
    });
    // Set up adjoint cell + compensation cell for dst.
    b.cells(fwd, &[dst]);
    {
        let f = &mut b.functions[fwd as usize];
        let comp_cell = f.cells.len() as u32;
        f.cells.push(f.n_adj);
        f.n_adj += 1;
        f.comp = vec![u32::MAX; f.cells.len()];
        f.comp[0] = comp_cell;
    }
    mark_for_block(&mut b, from);
    b.entries[0] = fwd;
    let mut data = vec![0.0; 2 * n + 1];
    // Lane 0: untaken (cond=0). Lane 1: taken (cond=1), seed=+Inf.
    data[1] = 1.0;
    data[n + 1] = f64::INFINITY;
    let slr = b.serialize(&offsets());
    let table = callouts();
    let j0 = jit(&slr, 0);
    let j2 = jit(&slr, 2);
    let n_adj = b.functions[fwd as usize].n_adj;
    let mut t0 = TestFrame::new(&b, n_adj, data.clone(), &table);
    let mut t2 = TestFrame::new(&b, n_adj, data, &table);
    t0.adj[0] = 1.0;
    t0.adj[1] = -0.0;
    t2.adj[0] = 1.0;
    t2.adj[1] = -0.0;
    assert_eq!(t0.run(&j0, 0), 0);
    assert_eq!(t2.run(&j2, 0), 0);
    assert_eq!(t0.adj[0].to_bits(), f64::INFINITY.to_bits());
    assert_eq!(t0.adj[1].to_bits(), (-0.0f64).to_bits());
    assert_eq!(t2.adj[0].to_bits(), t0.adj[0].to_bits());
    assert_eq!(t2.adj[1].to_bits(), t0.adj[1].to_bits());
}

/// Codex R2 Must-Fix #3: indexed-error replay must flush promoted scalar
/// shadow prefixes (value and compensation) before jumping to `fail`.
#[test]
fn for_block_simd_deferred_index_oob_preserves_scalar_shadow() {
    use crate::slr1_gen::{adj, FOR_BLOCK, FOR_CHUNK_REDUCE, K_COMPENSATED};
    for &force_soa in &[false, true] {
        let n = 128usize;
        let la = 128usize;
        let lb = 100usize;
        let mut b = Builder::default();
        let fwd = b.begin_function();
        let x = b.arg(n as i32, 0);
        let a_vec = b.arg(la as i32, n as u32);
        let b_vec = b.arg(lb as i32, (n + la) as u32);
        let s_dst = b.arg(1, (n + la + lb) as u32);
        let one = b.konst(1.0);
        let lo = b.konst(0.0);
        let hi = b.konst((n - 1) as f64);
        let from = b.ops.len();
        b.for_loop(lo, hi, &[], |b, iv, _| {
            if force_soa {
                let _l = b.unary(un::LOG, one);
            }
            let c20 = b.konst(20.0);
            let xi = b.extract(x, iv);
            let oi = b.ops.len();
            b.emit(op::ADJ_ACCUM, adj::WHOLE, 0, &[s_dst, xi], &[], 0, 0, 0);
            b.ops[oi].flags |= K_COMPENSATED;
            b.emit(op::ADJ_ACCUM, A_INDEX, 0, &[a_vec, xi, iv], &[], 0, 0, 0);
            let iv20 = b.binary(B_IADD, iv, c20);
            b.emit(op::ADJ_ACCUM, A_INDEX, 0, &[b_vec, xi, iv20], &[], 0, 0, 0);
            vec![]
        });
        b.cells(fwd, &[a_vec, b_vec, s_dst]);
        {
            let f = &mut b.functions[fwd as usize];
            let s_cell = f.val_to_cell[s_dst as usize];
            let comp_cell = f.cells.len() as u32;
            f.cells.push(f.n_adj);
            f.n_adj += 1;
            f.comp = vec![u32::MAX; f.cells.len()];
            f.comp[s_cell as usize] = comp_cell;
        }
        mark_for_block(&mut b, from);
        for oi in from..b.ops.len() {
            if b.ops[oi].kind == op::FOR {
                b.ops[oi].law |= FOR_BLOCK | FOR_CHUNK_REDUCE;
            }
        }
        b.entries[0] = fwd;
        let mut data = vec![0.0; n + la + lb + 1];
        for (k, d) in data[..n].iter_mut().enumerate() {
            *d = 1.1 + 0.07 * (k as f64);
        }
        let slr = b.serialize(&offsets());
        let table = callouts();
        let j0 = jit(&slr, 0);
        let j2 = jit(&slr, 2);
        let n_adj = b.functions[fwd as usize].n_adj;
        let mut t0 = TestFrame::new(&b, n_adj, data.clone(), &table);
        let mut t2 = TestFrame::new(&b, n_adj, data, &table);
        assert_eq!(t0.run(&j0, 0), 1);
        assert_eq!(t2.run(&j2, 0), 1);
        let s_off = la + lb;
        let s_comp_off = la + lb + 1;
        // Scalar shadow + its compensation must match O0 (with chunk 0 reduced
        // and chunk 1 replayed up through failing lane 80).
        let mut want_s = 0.0f64;
        let mut want_e = 0.0f64;
        let chunk0: Vec<f64> = (0..64).map(|k| 1.1 + 0.07 * (k as f64)).collect();
        chunk_reduce_64_comp_ref(&chunk0, &mut want_s, &mut want_e);
        for k in 64..=80 {
            fold_add_ref(&mut want_s, 1.1 + 0.07 * (k as f64), &mut want_e);
        }
        assert_eq!(
            t2.adj[s_off].to_bits(),
            want_s.to_bits(),
            "soa={force_soa}: scalar shadow {} vs {}",
            t2.adj[s_off],
            want_s
        );
        assert_eq!(
            t2.adj[s_comp_off].to_bits(),
            want_e.to_bits(),
            "soa={force_soa}: scalar shadow comp {} vs {}",
            t2.adj[s_comp_off],
            want_e
        );
        // Also verify O0 matches O2 bit-for-bit on chunk 0 + OOB replay.
        assert_eq!(t0.adj[s_off].to_bits(), want_s.to_bits());
        assert_eq!(t0.adj[s_comp_off].to_bits(), want_e.to_bits());
    }
}

fn try_jit_with_native_fma(slr: &[u8], level: u32, native_fma: bool) -> Result<Jit, (i32, String)> {
    let opt = Options {
        abi_version: ABI_VERSION,
        flags: crate::FLAG_VERIFY_IR,
        opt_level: level,
        reserved: 0,
    };
    let m = crate::slr1::decode(slr).expect("decode");
    let compiled = crate::lower::compile_with_native_fma(&m, &opt, native_fma)?;
    let mut code = crate::empty_code();
    code.code = compiled.code.as_ptr() as *mut u8;
    code.code_len = compiled.code.len();
    code.n_entries = compiled.entry_offset.len() as u32;
    code.entry_offset = compiled.entry_offset;
    let mut exec = std::ptr::null_mut();
    let rc = unsafe { crate::stanli_jit_exec_install(&code, &mut exec, std::ptr::null_mut(), 0) };
    assert_eq!(rc, 0, "install");
    Ok(Jit { exec })
}

/// Codex R4 Must-Fix #1: Outer `two_sum` producing non-finite compensation
/// even when `ns = dst + cs` is finite must trigger the cold 64-lane scalar
/// replay in both reg-fused and SoA paths (TargetAdd and AdjAccum::Whole).
#[test]
fn for_block_chunk_reduce_outer_twosum_comp_overflow() {
    use crate::slr1_gen::{adj, FOR_BLOCK, FOR_CHUNK_REDUCE, K_COMPENSATED};
    let want = f64::from_bits(0x7fef_ffff_ffff_fffe); // 0x1.ffffffffffffep+1023
    for &force_soa in &[false, true] {
        let n = 256usize;
        let mut b = Builder::default();
        let fwd = b.begin_function();
        let x = b.arg(n as i32, 0);
        let s_dst = b.arg(1, n as u32);
        let one = b.konst(1.0);
        let lo = b.konst(0.0);
        let hi = b.konst((n - 1) as f64);
        let from = b.ops.len();
        b.for_loop(lo, hi, &[], |b, iv, _| {
            if force_soa {
                let _l = b.unary(un::LOG, one);
            }
            let xi = b.extract(x, iv);
            let t_oi = b.ops.len();
            b.target_add(xi);
            b.ops[t_oi].flags |= K_COMPENSATED;
            let a_oi = b.ops.len();
            b.emit(op::ADJ_ACCUM, adj::WHOLE, 0, &[s_dst, xi], &[], 0, 0, 0);
            b.ops[a_oi].flags |= K_COMPENSATED;
            vec![]
        });
        b.cells(fwd, &[s_dst]);
        {
            let f = &mut b.functions[fwd as usize];
            let comp_cell = f.cells.len() as u32;
            f.cells.push(f.n_adj);
            f.n_adj += 1;
            f.comp = vec![u32::MAX; f.cells.len()];
            f.comp[0] = comp_cell;
        }
        mark_for_block(&mut b, from);
        for oi in from..b.ops.len() {
            if b.ops[oi].kind == op::FOR {
                b.ops[oi].law |= FOR_BLOCK | FOR_CHUNK_REDUCE;
            }
        }
        b.entries[0] = fwd;
        let mut data = vec![0.0; n + 1];
        data[0] = -3.0 * (2.0f64).powi(970);
        data[64] = f64::MAX / 2.0;
        data[65] = f64::MAX / 2.0;
        let slr = b.serialize(&offsets());
        let table = callouts();
        let j0 = jit(&slr, 0);
        let j2 = jit(&slr, 2);
        let n_adj = b.functions[fwd as usize].n_adj;
        let mut t0 = TestFrame::new(&b, n_adj, data.clone(), &table);
        let mut t2 = TestFrame::new(&b, n_adj, data, &table);
        assert_eq!(t0.run(&j0, 0), 0);
        assert_eq!(t2.run(&j2, 0), 0);
        let lp0 = t0.f.lp + t0.f.lp_comp;
        let lp2 = t2.f.lp + t2.f.lp_comp;
        let adj0 = t0.adj[0] + t0.adj[1];
        let adj2 = t2.adj[0] + t2.adj[1];
        assert_eq!(
            lp0.to_bits(),
            want.to_bits(),
            "soa={force_soa}: O0 lp={lp0:e}"
        );
        assert_eq!(
            lp2.to_bits(),
            want.to_bits(),
            "soa={force_soa}: O2 lp={lp2:e}"
        );
        assert_eq!(
            adj0.to_bits(),
            want.to_bits(),
            "soa={force_soa}: O0 adj={adj0:e}"
        );
        assert_eq!(
            adj2.to_bits(),
            want.to_bits(),
            "soa={force_soa}: O2 adj={adj2:e}"
        );
    }
}

/// Explicit non-contracted `Fma` (aux = 0) takes the block path at the top of
/// a body when the target has a fused multiply-add, is refused in pure `If`
/// arms, and without native FMA is refused everywhere (the scalar path refuses
/// it too); contracted `Fma` (`FMA_CONTRACTED`) is accepted in both.
#[test]
fn for_block_explicit_fma_needs_native_fma() {
    use crate::slr1_gen::{ternary, FMA_CONTRACTED, FOR_BLOCK, FOR_CHUNK_REDUCE};
    let n = 64usize;
    for &native_fma in &[false, true] {
        for &in_if in &[false, true] {
            for &contracted in &[false, true] {
                let mut b = Builder::default();
                let fwd = b.begin_function();
                let x = b.arg(n as i32, 0);
                let one = b.konst(1.0);
                let zero = b.konst(0.0);
                let lo = b.konst(0.0);
                let hi = b.konst((n - 1) as f64);
                let from = b.ops.len();
                let aux = if contracted { FMA_CONTRACTED } else { 0 };
                b.for_loop(lo, hi, &[], |b, iv, _| {
                    let xi = b.extract(x, iv);
                    let y = if in_if {
                        let cond = b.cmp(C_GT, one, zero);
                        b.if_else(
                            cond,
                            1,
                            |b| {
                                let out = b.scalar();
                                b.emit(
                                    op::TERNARY,
                                    ternary::FMA,
                                    0,
                                    &[xi, one, zero],
                                    &[out],
                                    0,
                                    0,
                                    aux,
                                );
                                vec![out]
                            },
                            |_b| vec![xi],
                        )[0]
                    } else {
                        let out = b.scalar();
                        b.emit(
                            op::TERNARY,
                            ternary::FMA,
                            0,
                            &[xi, one, zero],
                            &[out],
                            0,
                            0,
                            aux,
                        );
                        out
                    };
                    b.target_add(y);
                    vec![]
                });
                mark_for_block(&mut b, from);
                for oi in from..b.ops.len() {
                    if b.ops[oi].kind == op::FOR {
                        b.ops[oi].law |= FOR_BLOCK | FOR_CHUNK_REDUCE;
                    }
                }
                b.entries[0] = fwd;
                // Order-sensitive pattern:
                // - In 64-lane 4xF64X2 chunk order, lanes 0 and 8 share accumulator s[0],
                //   so 1e16 + (-1e16) = 0.0, plus lane 1's 1.0 => exact 1.0.
                // - In scalar order, 1e16 + 1.0 + (-1e16) => exact 0.0.
                let mut data = vec![0.0; n];
                data[0] = 1e16;
                data[1] = 1.0;
                data[8] = -1e16;
                let slr = b.serialize(&offsets());
                let table = callouts();
                let host_has_fma = {
                    #[cfg(target_arch = "aarch64")]
                    {
                        true
                    }
                    #[cfg(target_arch = "x86_64")]
                    {
                        std::is_x86_feature_detected!("fma")
                    }
                    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
                    {
                        false
                    }
                };
                // On x86 hosts without FMA hardware, Cranelift's ISA flags do not
                // enable native FMA lowering, so forcing `native_fma = true` would
                // emit a libcall relocation rejected by the JIT; only run the
                // `native_fma = true` execution path when the host supports FMA.
                if native_fma && !host_has_fma {
                    continue;
                }
                let res = try_jit_with_native_fma(&slr, 2, native_fma);
                if !contracted && !native_fma {
                    // Refused by analyze_block_simd -> falls back to scalar lowering,
                    // which rejects explicit non-contracted Fma without native FMA.
                    let err = res.err().expect("expected ERR_UNSUPPORTED");
                    assert_eq!(
                        err.0,
                        crate::ERR_UNSUPPORTED,
                        "native_fma={native_fma} in_if={in_if} contracted={contracted}: {err:?}"
                    );
                    continue;
                }
                let j2 = res.expect("compile_with_native_fma");
                let n_adj = b.functions[fwd as usize].n_adj;
                let mut t2 = TestFrame::new(&b, n_adj, data, &table);
                assert_eq!(t2.run(&j2, 0), 0);
                // An explicit fma at the top of the body takes the block path
                // with the native instruction; in an If arm it is refused.
                let want: f64 = if contracted || !in_if { 1.0 } else { 0.0 };
                assert_eq!(
                    t2.f.lp.to_bits(),
                    want.to_bits(),
                    "native_fma={native_fma} in_if={in_if} contracted={contracted}: lp={} want={want}",
                    t2.f.lp
                );
            }
        }
    }
}

extern "C" fn cb_kernel_fail_on_neg(ctx: *mut u8, _site: *mut u8, _frame: *mut u8) -> i32 {
    // SAFETY: ctx.in0 points to a single scalar f64 input.
    let in_ptr = unsafe { *(ctx.add(CTX_IN) as *const *const f64) };
    let val = unsafe { *in_ptr };
    if val < 0.0 {
        return 1;
    }
    0
}

/// Codex R4 Should-Fix #1: A status-returning kernel callout (`check(status)`)
/// inside a loop with promoted scalar adjoints must flush dirty promoted
/// adjoints on the cold fail edge so the committed prefix matches O0 bit-for-bit.
#[test]
fn failing_callout_flushes_promoted_adjoints() {
    use crate::slr1_gen::{adj, K_COMPENSATED};
    let n = 10usize;
    let mut b = Builder::new();
    b.sites = vec![SiteRec::default()];
    let fwd = b.begin_function();
    let x = b.arg(n as i32, 0);
    let dst = b.arg(1, n as u32);
    let lo = b.konst(0.0);
    let hi = b.konst((n - 1) as f64);
    b.for_loop(lo, hi, &[], |b, iv, _| {
        let xi = b.extract(x, iv);
        let oi = b.ops.len();
        b.emit(op::ADJ_ACCUM, adj::WHOLE, 0, &[dst, xi], &[], 0, 0, 0);
        b.ops[oi].flags |= K_COMPENSATED;
        let y = b.scalar();
        b.emit(op::CALL_KERNEL, 1, 0, &[xi], &[y], 0, 0, 0);
        b.target_add(y);
        vec![]
    });
    b.cells(fwd, &[dst]);
    {
        let f = &mut b.functions[fwd as usize];
        let comp_cell = f.cells.len() as u32;
        f.cells.push(f.n_adj);
        f.n_adj += 1;
        f.comp = vec![u32::MAX; f.cells.len()];
        f.comp[0] = comp_cell;
    }
    b.entries[0] = fwd;
    let mut data = vec![0.0; n + 1];
    for (k, d) in data[..n].iter_mut().enumerate() {
        *d = if k == 5 {
            -1.0
        } else {
            1.5 + 0.25 * (k as f64)
        };
    }
    let slr = b.serialize(&offsets());
    let mut table = callouts();
    table[fns::CALL_KERNEL as usize] =
        cb_kernel_fail_on_neg as extern "C" fn(*mut u8, *mut u8, *mut u8) -> i32 as usize;
    let j0 = jit(&slr, 0);
    let j2 = jit(&slr, 2);
    let n_adj = b.functions[fwd as usize].n_adj;
    let mut t0 = TestFrame::new(&b, n_adj, data.clone(), &table);
    let mut t2 = TestFrame::new(&b, n_adj, data, &table);
    assert_eq!(t0.run(&j0, 0), 1);
    assert_eq!(t2.run(&j2, 0), 1);
    // Trips 0..=5 ran AdjAccum before CALL_KERNEL failed on trip 5.
    assert_eq!(t2.adj[0].to_bits(), t0.adj[0].to_bits());
    assert_eq!(t2.adj[1].to_bits(), t0.adj[1].to_bits());
    assert_ne!(
        t2.adj[0], 0.0,
        "promoted adjoint prefix must be flushed on fail"
    );
}

/// Regression test for backedge-carried promoted adjoints: when a failing
/// check/callout appears BEFORE `ADJ_ACCUM` in a non-unrolled counted loop
/// body, failing on trip 5 must still flush the adjoint updates accumulated on
/// completed trips 0..5 bit-for-bit.
#[test]
fn failing_callout_before_adj_accum_flushes_prior_trips() {
    use crate::slr1_gen::{adj, K_COMPENSATED, LOG1P_CHECKED, OP_FLAG_MAY_THROW};
    let n = 10usize;
    let mut b = Builder::new();
    let fwd = b.begin_function();
    let x = b.arg(n as i32, 0);
    let dst = b.arg(1, n as u32);
    let hi_arg = b.arg(1, (n + 1) as u32);
    let lo = b.konst(0.0);
    let hi = b.extract(hi_arg, lo);
    b.for_loop(lo, hi, &[], |b, iv, _| {
        let xi = b.extract(x, iv);
        // Failing check runs BEFORE the adjoint accumulation in body order!
        let y = b.scalar();
        b.emit(op::UNARY, U_LOG1P, 0, &[xi], &[y], 0, 0, LOG1P_CHECKED);
        b.ops.last_mut().unwrap().flags = OP_FLAG_MAY_THROW;
        let oi = b.ops.len();
        b.emit(op::ADJ_ACCUM, adj::WHOLE, 0, &[dst, xi], &[], 0, 0, 0);
        b.ops[oi].flags |= K_COMPENSATED;
        b.target_add(y);
        vec![]
    });
    b.cells(fwd, &[dst]);
    {
        let f = &mut b.functions[fwd as usize];
        let comp_cell = f.cells.len() as u32;
        f.cells.push(f.n_adj);
        f.n_adj += 1;
        f.comp = vec![u32::MAX; f.cells.len()];
        f.comp[0] = comp_cell;
    }
    b.entries[0] = fwd;
    let mut data = vec![0.0; n + 2];
    for (k, d) in data[..n].iter_mut().enumerate() {
        *d = if k == 5 {
            -2.0
        } else {
            1.5 + 0.25 * (k as f64)
        };
    }
    data[n + 1] = (n - 1) as f64;
    let slr = b.serialize(&offsets());
    let table = callouts();
    let j0 = jit(&slr, 0);
    let j2 = jit(&slr, 2);
    let n_adj = b.functions[fwd as usize].n_adj;
    let mut t0 = TestFrame::new(&b, n_adj, data.clone(), &table);
    let mut t2 = TestFrame::new(&b, n_adj, data, &table);
    assert_eq!(t0.run(&j0, 0), 1);
    assert_eq!(t2.run(&j2, 0), 1);
    // Completed trips 0..5 accumulated 1.5 + 1.75 + 2.0 + 2.25 + 2.5 = 10.0
    // after LOG1P_CHECKED; failing on trip 5 (x[5] = -2.0) must flush those
    // backedge-carried updates bit-for-bit.
    assert_eq!(t2.adj[0].to_bits(), t0.adj[0].to_bits());
    assert_eq!(t2.adj[1].to_bits(), t0.adj[1].to_bits());
    assert_eq!(
        t2.adj[0], 10.0,
        "completed prior trips' adjoint updates must equal 10.0 on fail"
    );
}

/// Regression test for Codex R2 P1: an earlier loop scope leaves a promoted
/// `Adj` variable in `self.vars`. A subsequent large loop (containing a
/// `CALL_KERNEL` that updates the same adjoint in memory before failing on
/// trip 2) must NOT flush the stale SSA variable from the earlier loop
/// over the newer in-memory adjoint updates.
#[test]
fn non_light_loop_fail_does_not_clobber_adj_with_prior_light_loop_ssa() {
    use crate::slr1_gen::{adj, LOG1P_CHECKED, OP_FLAG_MAY_THROW};
    let n = 4usize;
    let mut b = Builder::new();
    b.sites = vec![SiteRec::default()];
    let fwd = b.begin_function();
    let x1 = b.arg(n as i32, 0);
    let x2 = b.arg(n as i32, n as u32);
    let dst = b.arg(1, (2 * n) as u32);
    let hi_arg = b.arg(1, (2 * n + 1) as u32);
    let lo = b.konst(0.0);
    let hi = b.extract(hi_arg, lo);
    // Loop 1 (small): promotes `dst`'s adjoint cell into `self.vars` and adds
    // 1.0 + 1.0 + 1.0 + 1.0 = 4.0, flushed on after_loop.
    b.for_loop(lo, hi, &[], |b, iv, _| {
        let v = b.extract(x1, iv);
        b.emit(op::ADJ_ACCUM, adj::WHOLE, 0, &[dst, v], &[], 0, 0, 0);
        vec![]
    });
    // Loop 2 (>= WHOLE_OPS = 1024 ops in its body): updates `dst`'s
    // adjoint directly in memory (+10.0 on trips 0 and 1 -> 24.0), then fails
    // on trip 2 via LOG1P_CHECKED(-2.0). Must keep 24.0, NOT clobber back to
    // 4.0 from Loop 1's stale SSA variable in `self.vars`!
    b.for_loop(lo, hi, &[], |b, iv, _| {
        let v = b.extract(x2, iv);
        let mut pad = v;
        for _ in 0..1030 {
            pad = b.binary(B_ADD, pad, lo);
        }
        let z = b.scalar();
        b.emit(op::UNARY, U_LOG1P, 0, &[pad], &[z], 0, 0, LOG1P_CHECKED);
        b.ops.last_mut().unwrap().flags = OP_FLAG_MAY_THROW;
        b.emit(op::ADJ_ACCUM, adj::WHOLE, 0, &[dst, pad], &[], 0, 0, 0);
        vec![]
    });
    b.cells(fwd, &[dst]);
    b.entries[0] = fwd;
    // x1 = [1, 1, 1, 1] (sum = 4.0)
    // x2 = [10, 10, -2, 10] (trips 0..2 add +20.0 -> 24.0; trip 2 fails)
    let data = vec![1.0, 1.0, 1.0, 1.0, 10.0, 10.0, -2.0, 10.0, 0.0, 3.0];
    let slr = b.serialize(&offsets());
    let table = callouts();
    let j0 = jit(&slr, 0);
    let j2 = jit(&slr, 2);
    let n_adj = b.functions[fwd as usize].n_adj;
    let mut t0 = TestFrame::new(&b, n_adj, data.clone(), &table);
    let mut t2 = TestFrame::new(&b, n_adj, data, &table);
    assert_eq!(t0.run(&j0, 0), 1);
    assert_eq!(t2.run(&j2, 0), 1);
    assert_eq!(t0.adj[0], 24.0);
    assert_eq!(
        t2.adj[0].to_bits(),
        t0.adj[0].to_bits(),
        "non-light loop fail must preserve 24.0, not clobber with stale 4.0"
    );
}

/// M2 Part 2: Sub-loop register fusion between `BLOCK_*` callouts keeps
/// intermediate algebraic SSA values in `F64X2` Cranelift registers and only
/// allocates 512-byte stack tiles for values live across stage boundaries
/// (callout inputs/outputs and `TargetAdd` operands), preserving bit-exact
/// parity with scalar lowering.
#[test]
fn for_block_simd_subloop_register_fusion_reduces_tiles() {
    use crate::slr1_gen::{FOR_BLOCK, FOR_CHUNK_REDUCE};
    let n = 131usize;
    let build = |law: u8| {
        let mut b = Builder::new();
        let fwd = b.begin_function();
        let x = b.arg(n as i32, 0);
        let mu = b.arg(1, n as u32);
        let sigma = b.arg(1, (n + 1) as u32);
        let lo = b.konst(0.0);
        let hi = b.konst((n - 1) as f64);
        let half = b.konst(-0.5);
        let one = b.konst(1.0);
        b.for_loop(lo, hi, &[], |b, iv, _| {
            // Pre-callout algebraic run (5 ops -> `sq` and `pos` are live out across BLOCK_LOG!)
            let xi = b.extract(x, iv);
            let diff = b.binary(bin::SUB, xi, mu);
            let z = b.binary(bin::DIV, diff, sigma);
            let sq = b.unary(un::SQUARE, z);
            let pos = b.binary(bin::ADD, sq, one);
            // Barrier: BLOCK_LOG callout
            let lg = b.unary(un::LOG, pos);
            // Post-callout algebraic run (4 ops -> only `term` is live out to TargetAdd!)
            let s1 = b.binary(bin::MUL, half, sq);
            let s2 = b.binary(bin::SUB, s1, lg);
            let s3 = b.unary(un::NEG, s2);
            let term = b.binary(bin::ADD, s3, one);
            b.target_add(term);
            vec![]
        });
        let loop_oi = b.ops.len() - 1;
        b.ops[loop_oi].law |= law;
        b.entries[0] = fwd;
        b
    };

    let b_ref = build(0);
    let b_simd = build(FOR_BLOCK | FOR_CHUNK_REDUCE);
    let slr_ref = b_ref.serialize(&offsets());
    let slr_simd = b_simd.serialize(&offsets());

    // Verify 512-byte stack tile count dropped dramatically via sub-loop fusion:
    // Without fusion: 10 body values + 2 scratch = 12 512-byte slots.
    // With fusion: `pos` (input to BLOCK_LOG), `sq` (crosses BLOCK_LOG barrier),
    // `lg` (output of BLOCK_LOG), `term` (TargetAdd) + 2 scratch = 6 slots!
    let m_simd = crate::slr1::decode(&slr_simd).unwrap();
    let clif = crate::lower::function_clif(&m_simd, 0, 2).unwrap();
    let n_512_slots = clif
        .lines()
        .filter(|l| l.contains("explicit_slot 512"))
        .count();
    assert!(
        n_512_slots <= 6,
        "expected <= 6 512-byte stack slots with sub-loop register fusion, got {n_512_slots}:\n{clif}"
    );

    let mut data = vec![0.0; n + 2];
    for (k, d) in data[..n].iter_mut().enumerate() {
        *d = -2.5 + 0.043 * (k as f64);
    }
    data[n] = 0.35;
    data[n + 1] = 1.75;

    let table = callouts();
    let j_ref = jit(&slr_ref, 2);
    let j_simd = jit(&slr_simd, 2);
    let mut t_ref = TestFrame::new(&b_ref, 0, data.clone(), &table);
    let mut t_simd = TestFrame::new(&b_simd, 0, data, &table);
    assert_eq!(t_ref.run(&j_ref, 0), 0);
    assert_eq!(t_simd.run(&j_simd, 0), 0);
    assert!((t_simd.f.lp - t_ref.f.lp).abs() <= 1e-11 * t_ref.f.lp.abs().max(1.0));

    let b_exact = build(FOR_BLOCK);
    let slr_exact = b_exact.serialize(&offsets());
    let j_exact = jit(&slr_exact, 2);
    let mut t_exact = TestFrame::new(&b_exact, 0, t_ref.data.clone(), &table);
    assert_eq!(t_exact.run(&j_exact, 0), 0);
    assert_eq!(
        t_exact.f.lp.to_bits(),
        t_ref.f.lp.to_bits(),
        "fused sub-loop FOR_BLOCK must match scalar bit-for-bit"
    );
}

/// M2 Part 1: All new `BLOCK_*` math callouts (`LOG1M`, `LGAMMA`, `DIGAMMA`,
/// `ERFC`, `LOG1P_EXP`, `INV_LOGIT`) and `AdjAccum::UnaryRule` (`LOG1M`,
/// `LGAMMA`, `LOG1P_EXP`) lower through `FOR_BLOCK` SIMD and match scalar.
#[test]
fn for_block_simd_expanded_block_math_and_pullbacks() {
    use crate::slr1_gen::{adj, FOR_BLOCK};
    let n = 131usize;
    let mut b = Builder::new();
    let fwd = b.begin_function();
    let x = b.arg(n as i32, 0);
    let p = b.arg(n as i32, n as u32);
    let lo = b.konst(0.0);
    let hi = b.konst((n - 1) as f64);
    let one = b.konst(1.0);
    let mut xi_v = 0u32;
    let mut pi_v = 0u32;
    b.for_loop(lo, hi, &[], |b, iv, _| {
        let xi = b.extract(x, iv);
        let pi = b.extract(p, iv);
        xi_v = xi;
        pi_v = pi;
        let y_log1m = b.unary(un::LOG1M, pi);
        let y_lgamma = b.unary(un::LGAMMA, xi);
        let y_digamma = b.unary(un::DIGAMMA, xi);
        let y_erfc = b.unary(un::ERFC, xi);
        let y_l1pe = b.unary(un::LOG1P_EXP, xi);
        let y_invl = b.unary(un::INV_LOGIT, xi);
        let s1 = b.binary(bin::ADD, y_log1m, y_lgamma);
        let s2 = b.binary(bin::ADD, y_digamma, y_erfc);
        let s3 = b.binary(bin::ADD, y_l1pe, y_invl);
        let s12 = b.binary(bin::ADD, s1, s2);
        let sum = b.binary(bin::ADD, s12, s3);
        b.target_add(sum);
        b.emit(op::ADJ_ZERO, 0, 0, &[pi], &[], 0, 0, 0);
        b.emit(op::ADJ_ZERO, 0, 0, &[xi], &[], 0, 0, 0);
        b.emit(
            op::ADJ_ACCUM,
            adj::UNARY_RULE,
            0,
            &[pi, pi, y_log1m, one],
            &[],
            0,
            0,
            un::LOG1M as u32,
        );
        b.emit(
            op::ADJ_ACCUM,
            adj::UNARY_RULE,
            0,
            &[xi, xi, y_lgamma, one],
            &[],
            0,
            0,
            un::LGAMMA as u32,
        );
        b.emit(
            op::ADJ_ACCUM,
            adj::UNARY_RULE,
            0,
            &[xi, xi, y_l1pe, one],
            &[],
            0,
            0,
            un::LOG1P_EXP as u32,
        );
        let dp = b.scalar();
        b.emit(op::ADJ_READ, 0, 0, &[pi], &[dp], 0, 0, 0);
        let dx = b.scalar();
        b.emit(op::ADJ_READ, 0, 0, &[xi], &[dx], 0, 0, 0);
        b.emit(op::ADJ_ACCUM, adj::INDEX, 0, &[p, dp, iv], &[], 0, 0, 0);
        b.emit(op::ADJ_ACCUM, adj::INDEX, 0, &[x, dx, iv], &[], 0, 0, 0);
        vec![]
    });
    let loop_oi = b.ops.len() - 1;
    b.ops[loop_oi].law |= FOR_BLOCK;
    b.cells(fwd, &[x, p, xi_v, pi_v]);
    b.entries[0] = fwd;

    let slr = b.serialize(&offsets());
    let m = crate::slr1::decode(&slr).unwrap();
    let clif = crate::lower::function_clif(&m, fwd, 2).unwrap();
    assert!(
        clif.contains("explicit_slot 512"),
        "expected FOR_BLOCK SIMD lowering for expanded BLOCK_* ops:\n{clif}"
    );

    let mut data = vec![0.0; 2 * n];
    for k in 0..n {
        data[k] = 0.5 + 0.03 * (k as f64);
        data[n + k] = 0.05 + 0.006 * (k as f64);
    }
    extern "C" fn cb_pb(code: u32, x: f64, _y: f64, seed: f64, acc: f64) -> f64 {
        match (code & 0xFFFF) as u16 {
            un::LOG1M => acc + seed / (x - 1.0),
            un::LGAMMA => acc + seed * (x.ln() - 0.5 / x),
            un::LOG1P_EXP => acc + seed * (1.0 / (1.0 + (-x).exp())),
            _ => acc,
        }
    }
    let mut table = callouts();
    table[fns::UNARY_PULLBACK as usize] =
        cb_pb as extern "C" fn(u32, f64, f64, f64, f64) -> f64 as usize;
    let j = jit(&slr, 2);
    let n_adj = b.functions[fwd as usize].n_adj;
    let mut tf = TestFrame::new(&b, n_adj, data.clone(), &table);
    assert_eq!(tf.run(&j, 0), 0);
    assert!(tf.f.lp.is_finite());
    for k in 0..n {
        let xv = data[k];
        let pv = data[n + k];
        let want_dp = 1.0 / (pv - 1.0);
        let want_dx = (xv.ln() - 0.5 / xv) + (1.0 / (1.0 + (-xv).exp()));
        assert!(
            (tf.adj[n + k] - want_dp).abs() <= 1e-12,
            "dp[{k}] mismatch: {} vs {want_dp}",
            tf.adj[n + k]
        );
        assert!(
            (tf.adj[k] - want_dx).abs() <= 1e-12,
            "dx[{k}] mismatch: {} vs {want_dx}",
            tf.adj[k]
        );
    }
}

#[test]
fn block_simd_indirect_adj_index_unique_dup_and_oob() {
    use crate::slr1_gen::{adj, FOR_BLOCK, FOR_CHUNK_REDUCE};

    // Build a FOR_BLOCK | FOR_CHUNK_REDUCE loop that gathers p[idx[k]],
    // computes log(p_i) + log1m(p_i), and scatters its adjoint via non-affine
    // AdjAccum::Index(p, grad, idx[k]).
    let build = |n_trips: usize, p_len: usize, law: u8| {
        let mut b = Builder::new();
        let fwd = b.begin_function();
        let p = b.arg(p_len as i32, 0);
        let idx_v = b.arg(n_trips as i32, p_len as u32);
        let one = b.konst(1.0);
        let lo = b.konst(0.0);
        let hi = b.konst((n_trips - 1) as f64);
        let mut pi_v = 0u32;
        b.for_loop(lo, hi, &[], |b, iv, _| {
            let k = b.extract(idx_v, iv);
            let pi = b.extract(p, k);
            pi_v = pi;
            let y1 = b.unary(un::LOG, pi);
            let y2 = b.unary(un::LOG1M, pi);
            let s = b.binary(bin::ADD, y1, y2);
            b.target_add(s);
            b.emit(op::ADJ_ZERO, 0, 0, &[pi], &[], 0, 0, 0);
            b.emit(
                op::ADJ_ACCUM,
                adj::UNARY_RULE,
                0,
                &[pi, pi, y1, one],
                &[],
                0,
                0,
                un::LOG as u32,
            );
            b.emit(
                op::ADJ_ACCUM,
                adj::UNARY_RULE,
                0,
                &[pi, pi, y2, one],
                &[],
                0,
                0,
                un::LOG1M as u32,
            );
            let dp = b.scalar();
            b.emit(op::ADJ_READ, 0, 0, &[pi], &[dp], 0, 0, 0);
            b.emit(op::ADJ_ACCUM, adj::INDEX, 0, &[p, dp, k], &[], 0, 0, 0);
            vec![]
        });
        let loop_oi = b.ops.len() - 1;
        b.ops[loop_oi].law |= law;
        b.cells(fwd, &[p, pi_v]);
        b.entries[0] = fwd;
        let slr = b.serialize(&offsets());
        (b, fwd, slr)
    };

    // Case 1: Unique partition indices + duplicate indices (N = 140, p_len = 200).
    let n_trips = 140usize;
    let p_len = 200usize;
    let (b_simd, fwd_simd, slr_simd) = build(n_trips, p_len, FOR_BLOCK | FOR_CHUNK_REDUCE);
    let m = crate::slr1::decode(&slr_simd).unwrap();
    let clif = crate::lower::function_clif(&m, fwd_simd, 2).unwrap();
    assert!(
        clif.contains("explicit_slot 512"),
        "expected 64-lane SIMD lowering for indirect AdjAccum::Index:\n{clif}"
    );
    let (b_sc, _fwd_sc, slr_sc) = build(n_trips, p_len, 0);

    let mut table = callouts();
    extern "C" fn cb_pb(code: u32, x: f64, _y: f64, seed: f64, acc: f64) -> f64 {
        match (code & 0xFFFF) as u16 {
            un::LOG => acc + seed / x,
            un::LOG1M => acc + seed / (x - 1.0),
            _ => acc,
        }
    }
    table[fns::UNARY_PULLBACK as usize] =
        cb_pb as extern "C" fn(u32, f64, f64, f64, f64) -> f64 as usize;

    let j_simd = jit(&slr_simd, 2);
    let j_sc = jit(&slr_sc, 0);

    for with_dups in [false, true] {
        let mut data = vec![0.0; p_len + n_trips];
        for (i, slot) in data.iter_mut().enumerate().take(p_len) {
            *slot = 0.05 + 0.004 * (i as f64);
        }
        for k in 0..n_trips {
            data[p_len + k] = if with_dups {
                ((k * 7) % 19) as f64
            } else {
                (p_len - 1 - k) as f64
            };
        }
        let mut tf_simd = TestFrame::new(&b_simd, b_simd.functions[0].n_adj, data.clone(), &table);
        let mut tf_sc = TestFrame::new(&b_sc, b_sc.functions[0].n_adj, data, &table);
        assert_eq!(tf_simd.run(&j_simd, 0), 0);
        assert_eq!(tf_sc.run(&j_sc, 0), 0);
        // Adjoint scatter-add runs in exact lane order 0..64 -> bit-exact with scalar!
        for i in 0..p_len {
            assert_eq!(
                tf_simd.adj[i].to_bits(),
                tf_sc.adj[i].to_bits(),
                "with_dups={with_dups} adj[{i}] mismatch: {} vs {}",
                tf_simd.adj[i],
                tf_sc.adj[i]
            );
        }
    }

    // Case 2: OOB index in chunk 2 (lane 75) triggers cold_replay cleanly with
    // exact prefix committed and zero double-add on earlier lanes.
    let mut data_oob = vec![0.0; p_len + n_trips];
    for (i, slot) in data_oob.iter_mut().enumerate().take(p_len) {
        *slot = 0.1 + 0.003 * (i as f64);
    }
    for k in 0..n_trips {
        data_oob[p_len + k] = if k == 75 {
            p_len as f64
        } else {
            (k % 37) as f64
        };
    }
    let mut tf_simd = TestFrame::new(&b_simd, b_simd.functions[0].n_adj, data_oob.clone(), &table);
    let mut tf_sc = TestFrame::new(&b_sc, b_sc.functions[0].n_adj, data_oob, &table);
    assert_ne!(tf_simd.run(&j_simd, 0), 0);
    assert_ne!(tf_sc.run(&j_sc, 0), 0);
    for i in 0..p_len {
        assert_eq!(
            tf_simd.adj[i].to_bits(),
            tf_sc.adj[i].to_bits(),
            "oob adj[{i}] mismatch: {} vs {}",
            tf_simd.adj[i],
            tf_sc.adj[i]
        );
    }
}

/// Regression for Codex P2: SIMD `CheckIndex` must enforce Stan's 1-based
/// `[1, size]` range (rejecting 0 and size+1 with scalar parity, accepting 1..=size).
#[test]
fn block_simd_check_index_rejects_zero_and_accepts_size() {
    use crate::slr1_gen::{adj, FOR_BLOCK};
    let n = 64usize;
    let build = |lo_v: f64, hi_v: f64, law: u8| {
        let mut b = Builder::new();
        let fwd = b.begin_function();
        let p = b.arg(n as i32, 0);
        let lo = b.konst(lo_v);
        let hi = b.konst(hi_v);
        let one = b.konst(1.0);
        b.for_loop(lo, hi, &[], |b, iv, _| {
            let checked = b.scalar();
            b.emit(op::CHECK_INDEX, 0, 0, &[iv], &[checked], 0, 0, n as u32);
            let idx0 = b.binary(bin::SUB, checked, one);
            b.emit(op::ADJ_ACCUM, adj::INDEX, 0, &[p, one, idx0], &[], 0, 0, 0);
            vec![]
        });
        let loop_oi = b.ops.len() - 1;
        b.ops[loop_oi].law |= law;
        b.cells(fwd, &[p]);
        b.entries[0] = fwd;
        let slr = b.serialize(&offsets());
        (b, fwd, slr)
    };
    let table = callouts();
    let run = |b: &Builder, slr: &[u8], level: u32| {
        let j = jit(slr, level);
        let mut tf = TestFrame::new(b, b.functions[0].n_adj, vec![0.0; n], &table);
        let rc = tf.run(&j, 0);
        (rc, tf)
    };

    // Case 1: iv in 0..=63 -> lane 0 fails CheckIndex(0, 64) before any write.
    let (b_simd0, fwd_simd0, slr_simd0) = build(0.0, (n - 1) as f64, FOR_BLOCK);
    let m0 = crate::slr1::decode(&slr_simd0).unwrap();
    let clif0 = crate::lower::function_clif(&m0, fwd_simd0, 2).unwrap();
    assert!(
        clif0.contains("explicit_slot 512"),
        "expected 64-lane SIMD lowering for CheckIndex:\n{clif0}"
    );
    let (b_sc0, _, slr_sc0) = build(0.0, (n - 1) as f64, 0);
    let (rc_simd, t_simd) = run(&b_simd0, &slr_simd0, 2);
    let (rc_sc, t_sc) = run(&b_sc0, &slr_sc0, 0);
    assert_ne!(rc_simd, 0, "SIMD CheckIndex must reject 0");
    assert_eq!(rc_simd, rc_sc);
    assert!(!t_simd.errors.is_empty(), "expected check_index error");
    assert_eq!(t_simd.errors, t_sc.errors);
    assert!(
        t_simd.adj.iter().all(|&a| a == 0.0),
        "destination must stay untouched when lane 0 fails CheckIndex"
    );

    // Case 2: iv in 1..=64 -> all 64 lanes valid (including 64 == size).
    let (b_simd1, _, slr_simd1) = build(1.0, n as f64, FOR_BLOCK);
    let (b_sc1, _, slr_sc1) = build(1.0, n as f64, 0);
    let (rc_simd, t_simd) = run(&b_simd1, &slr_simd1, 2);
    let (rc_sc, t_sc) = run(&b_sc1, &slr_sc1, 0);
    assert_eq!(rc_simd, 0, "SIMD CheckIndex must accept 1..=64");
    assert_eq!(rc_sc, 0);
    assert!(t_simd.errors.is_empty());
    assert_eq!(t_simd.adj, t_sc.adj);
    assert!(t_simd.adj.iter().all(|&a| a == 1.0));

    // Case 3: iv in 2..=65 -> lane 63 fails CheckIndex(65, 64), cold_replay commits 2..=64.
    let (b_simd2, _, slr_simd2) = build(2.0, (n + 1) as f64, FOR_BLOCK);
    let (b_sc2, _, slr_sc2) = build(2.0, (n + 1) as f64, 0);
    let (rc_simd, t_simd) = run(&b_simd2, &slr_simd2, 2);
    let (rc_sc, t_sc) = run(&b_sc2, &slr_sc2, 0);
    assert_ne!(rc_simd, 0, "SIMD CheckIndex must reject size + 1");
    assert_eq!(rc_simd, rc_sc);
    assert!(!t_simd.errors.is_empty(), "expected check_index error");
    assert_eq!(t_simd.errors, t_sc.errors);
    assert_eq!(t_simd.adj, t_sc.adj);
    assert_eq!(t_simd.adj[0], 0.0);
    assert!(t_simd.adj[1..].iter().all(|&a| a == 1.0));
}

/// Standalone vector `op::UNARY` and `adj::UNARY_RULE` dispatch to `BLOCK_*`
/// callouts for `n >= 4` and match scalar results bit-for-bit (including full
/// 64-lane chunks plus odd tails, and both accumulate and overwrite modes).
#[test]
fn vector_unary_and_unary_rule_block_callout_parity() {
    use crate::slr1_gen::{adj, OP_FLAG_ADJ_OVERWRITE};
    let n = 135usize; // 2 full 64-lane chunks + odd 7-element tail
    let mut table = callouts();
    extern "C" fn cb_pb(code: u32, x: f64, _y: f64, seed: f64, acc: f64) -> f64 {
        let slope = match (code & 0xFFFF) as u16 {
            un::LOG1P_EXP => {
                if x >= 0.0 {
                    1.0 / (1.0 + (-x).exp())
                } else {
                    let ex = x.exp();
                    ex / (1.0 + ex)
                }
            }
            un::LGAMMA => x.ln() - 0.5 / x,
            _ => 0.0,
        };
        acc + seed * slope
    }
    table[fns::UNARY_PULLBACK as usize] =
        cb_pb as extern "C" fn(u32, f64, f64, f64, f64) -> f64 as usize;

    let mut data = vec![0.0; 2 * n];
    for i in 0..n {
        data[i] = 0.25 + 0.05 * (i as f64); // positive so lgamma stand-in is finite
        data[n + i] = ((i as f64) - 60.0) * 0.125;
    }

    for (uop, ow) in [
        (un::LOG1P_EXP, false),
        (un::LOG1P_EXP, true),
        (un::LGAMMA, false),
        (un::LGAMMA, true),
    ] {
        let mut b = Builder::new();
        let fwd = b.begin_function();
        let x = b.arg(n as i32, 0);
        let seed = b.arg(n as i32, n as u32);
        let y = b.vec(n as i32);
        b.emit(op::UNARY, uop, 0, &[x], &[y], 0, 0, 0);
        b.emit(
            op::ADJ_ACCUM,
            adj::UNARY_RULE,
            0,
            &[x, x, y, seed],
            &[],
            0,
            0,
            uop as u32,
        );
        if ow {
            let last = b.ops.len() - 1;
            b.ops[last].flags |= OP_FLAG_ADJ_OVERWRITE;
        }
        b.cells(fwd, &[x]);
        b.entries[0] = fwd;
        let slr = b.serialize(&offsets());
        let j = jit(&slr, 2);
        let mut tf = TestFrame::new(&b, b.functions[0].n_adj, data.clone(), &table);
        for (i, slot) in tf.adj.iter_mut().enumerate().take(n) {
            *slot = 0.5 * (i as f64) - 10.0;
        }
        assert_eq!(tf.run(&j, 0), 0);

        let y_off = b.types[y as usize].2 as usize;
        for i in 0..n {
            let xv = data[i];
            let sv = data[n + i];
            let exp_y = if uop == un::LOG1P_EXP {
                if xv > 0.0 {
                    xv + (-xv).exp().ln_1p()
                } else {
                    xv.exp().ln_1p()
                }
            } else {
                (xv - 0.5) * xv.ln() - xv
            };
            assert_eq!(
                tf.vals[y_off + i].to_bits(),
                exp_y.to_bits(),
                "uop={uop} ow={ow} y[{i}] mismatch"
            );
            let init_adj = if ow { 0.0 } else { 0.5 * (i as f64) - 10.0 };
            let slope = if uop == un::LOG1P_EXP {
                if xv >= 0.0 {
                    1.0 / (1.0 + (-xv).exp())
                } else {
                    let ex = xv.exp();
                    ex / (1.0 + ex)
                }
            } else {
                xv.ln() - 0.5 / xv
            };
            let exp_adj = if ow {
                sv * slope
            } else {
                init_adj + sv * slope
            };
            assert_eq!(
                tf.adj[i].to_bits(),
                exp_adj.to_bits(),
                "uop={uop} ow={ow} adj[{i}] mismatch"
            );
        }
    }
}

/// Regression: `pop_scope()` must only skip dirty `Sp::Vals` stores when
/// checking `local_slots()`, never a promoted `Sp::Adj` cell whose `adj`
/// offset happens to equal a loop-local `Sp::Vals` offset.
#[test]
fn pop_scope_keeps_adj_on_vals_offset_collision() {
    let table = callouts();
    for opt in [0, 1, 2] {
        let mut b = Builder::new();
        let fwd = b.begin_function();
        let lo = b.konst(0.0);
        let hi = b.konst(4.0);
        let one = b.konst(1.0);
        let cond = b.arg(1, 0);
        let delta = b.arg(1, 1);
        // Reserve dummy cells so `target` sits at an `adj` offset equal to the
        // loop-local scalar `tmp` in `Sp::Vals`.
        let mut pad = Vec::new();
        let target = b.arg(1, 2);
        let mut tmp_val_off: Option<i64> = None;

        b.for_loop(lo, hi, &[], |b, iv, _| {
            // Inner 1-trip loop disables peeling (`!nests_loop`), so the outer
            // light loop executes with `peeled == false` at all opt levels.
            b.for_loop(lo, one, &[], |_b, _, _| vec![]);
            // Loop-local scalar in `Sp::Vals` whose offset collides with
            // `target`'s `Sp::Adj` offset.
            let tmp = b.binary(bin::ADD, iv, delta);
            tmp_val_off = Some(b.types[tmp as usize].2);
            b.if_else(
                cond,
                0,
                |b| {
                    b.emit(op::ADJ_ACCUM, adj::WHOLE, 0, &[target, tmp], &[], 0, 0, 0);
                    vec![]
                },
                |_b| vec![],
            );
            vec![]
        });

        let target_off = tmp_val_off.expect("loop-local scalar offset") as usize;
        for _ in 0..target_off {
            pad.push(b.scalar());
        }
        let mut cell_vals = pad;
        cell_vals.push(target);
        b.cells(fwd, &cell_vals);
        assert_eq!(
            b.functions[0].cells[target_off], target_off as i64,
            "target Sp::Adj offset must collide with loop-local Sp::Vals offset"
        );
        b.entries[0] = fwd;

        let slr = b.serialize(&offsets());
        let j = jit(&slr, opt);
        // For bounds [0, 4] are inclusive: sum_{iv=0..=4} (iv + 2.0) = 20.0
        let mut tf = TestFrame::new(&b, b.functions[0].n_adj, vec![1.0, 2.0, 0.0], &table);
        tf.adj[target_off] = 0.5;
        assert_eq!(tf.run(&j, 0), 0);
        assert_eq!(
            tf.adj[target_off].to_bits(),
            (0.5_f64 + 20.0).to_bits(),
            "opt={opt}: pop_scope dropped promoted Sp::Adj store on vals-offset collision"
        );
    }
}

/// Regression: aliased adjoint cells in `binary_rule` (`via_runtime`, e.g.
/// `bin::LBETA`) and `TERNARY_LOG_MIX` must accumulate every active operand's
/// delta via `put_adj` (including `K_COMPENSATED`) instead of overwriting.
#[test]
fn aliased_binary_pullback_and_log_mix_accumulate() {
    use crate::slr1_gen::{ternary, K_COMPENSATED, OP_FLAG_ADJ_OVERWRITE};

    extern "C" fn cb_bin_pb(
        _op: u32,
        _law: u32,
        a: f64,
        b: f64,
        _y: f64,
        seed: f64,
        adj: *mut f64,
    ) {
        unsafe {
            *adj.add(0) += seed * (a + 1.0);
            *adj.add(1) += seed * (2.0 * b + 3.0);
        }
    }
    extern "C" fn cb_spec_pb(_id: u32, a: f64, b: f64, c: f64, _y: f64, seed: f64, adj: *mut f64) {
        unsafe {
            *adj.add(0) += seed * (a + 0.5);
            *adj.add(1) += seed * (b - 1.5);
            *adj.add(2) += seed * (c * 2.0);
        }
    }

    let mut table = callouts();
    table[fns::BINARY_PULLBACK as usize] =
        cb_bin_pb as extern "C" fn(u32, u32, f64, f64, f64, f64, *mut f64) as usize;
    table[fns::SPECIAL_PULLBACK as usize] =
        cb_spec_pb as extern "C" fn(u32, f64, f64, f64, f64, f64, *mut f64) as usize;

    let two_sum = |s: f64, e: f64, x: f64| -> (f64, f64) {
        let next = s + x;
        let v = next - s;
        let err = (s - (next - v)) + (x - v);
        (next, if next.is_finite() { e + err } else { e })
    };

    // 1) Aliased bin::LBETA (uncompensated and K_COMPENSATED).
    for (comp, opt) in [(false, 0), (false, 1), (true, 0), (true, 1)] {
        let mut b = Builder::new();
        let fwd = b.begin_function();
        let x = b.arg(1, 0);
        let y = b.arg(1, 1);
        let seed = b.arg(1, 2);
        let comp_slot = b.scalar();
        b.emit(
            op::ADJ_ACCUM,
            adj::BINARY_RULE,
            0,
            &[x, x, x, x, y, seed],
            &[],
            0,
            0,
            (bin::LBETA as u32) | (1 << 16) | (1 << 17),
        );
        if comp {
            let last = b.ops.len() - 1;
            b.ops[last].flags |= K_COMPENSATED;
            b.cells(fwd, &[x, comp_slot]);
            b.functions[0].comp = vec![1, NONE];
        } else {
            b.cells(fwd, &[x]);
        }
        b.entries[0] = fwd;

        let slr = b.serialize(&offsets());
        let j = jit(&slr, opt);
        let (xv, sv) = (1.5, 2.0);
        let mut tf = TestFrame::new(&b, b.functions[0].n_adj, vec![xv, 0.0, sv], &table);
        tf.adj[0] = if comp { 1e16 } else { 0.25 };
        assert_eq!(tf.run(&j, 0), 0);

        let da = sv * (xv + 1.0);
        let db = sv * (2.0 * xv + 3.0);
        if comp {
            let (s1, e1) = two_sum(1e16, 0.0, da);
            let (s2, e2) = two_sum(s1, e1, db);
            assert_eq!(tf.adj[0].to_bits(), s2.to_bits(), "lbeta comp s opt={opt}");
            assert_eq!(tf.adj[1].to_bits(), e2.to_bits(), "lbeta comp e opt={opt}");
        } else {
            let want = (0.25 + da) + db;
            assert_eq!(tf.adj[0].to_bits(), want.to_bits(), "lbeta opt={opt}");
        }
    }

    // 2) Aliased TERNARY_LOG_MIX (all 3 operands alias cell `x`, uncompensated
    // and K_COMPENSATED).
    for (comp, opt) in [(false, 0), (false, 1), (true, 0), (true, 1)] {
        let mut b = Builder::new();
        let fwd = b.begin_function();
        let x = b.arg(1, 0);
        let y = b.arg(1, 1);
        let seed = b.arg(1, 2);
        let comp_slot = b.scalar();
        b.emit(
            op::ADJ_ACCUM,
            adj::TERNARY_RULE,
            0,
            &[x, x, x, x, x, x, y, seed],
            &[],
            0,
            0,
            (ternary::LOG_MIX as u32) | (1 << 16) | (1 << 17) | (1 << 18),
        );
        if comp {
            let last = b.ops.len() - 1;
            b.ops[last].flags |= K_COMPENSATED;
            b.cells(fwd, &[x, comp_slot]);
            b.functions[0].comp = vec![1, NONE];
        } else {
            b.cells(fwd, &[x]);
        }
        b.entries[0] = fwd;

        let slr = b.serialize(&offsets());
        let j = jit(&slr, opt);
        let (xv, sv) = (0.4, 3.0);
        let mut tf = TestFrame::new(&b, b.functions[0].n_adj, vec![xv, 0.0, sv], &table);
        tf.adj[0] = if comp { 1e16 } else { -0.5 };
        assert_eq!(tf.run(&j, 0), 0);

        let d0 = sv * (xv + 0.5);
        let d1 = sv * (xv - 1.5);
        let d2 = sv * (xv * 2.0);
        if comp {
            let (s1, e1) = two_sum(1e16, 0.0, d0);
            let (s2, e2) = two_sum(s1, e1, d1);
            let (s3, e3) = two_sum(s2, e2, d2);
            assert_eq!(
                tf.adj[0].to_bits(),
                s3.to_bits(),
                "log_mix comp s opt={opt}"
            );
            assert_eq!(
                tf.adj[1].to_bits(),
                e3.to_bits(),
                "log_mix comp e opt={opt}"
            );
        } else {
            let want = ((-0.5 + d0) + d1) + d2;
            assert_eq!(tf.adj[0].to_bits(), want.to_bits(), "log_mix opt={opt}");
        }
    }

    // 3) Non-aliased overwrite (`OP_FLAG_ADJ_OVERWRITE`) for both rules.
    {
        let mut b = Builder::new();
        let fwd = b.begin_function();
        let a = b.arg(1, 0);
        let bb = b.arg(1, 1);
        let c = b.arg(1, 2);
        let y = b.arg(1, 3);
        let seed = b.arg(1, 4);
        b.emit(
            op::ADJ_ACCUM,
            adj::BINARY_RULE,
            0,
            &[a, bb, a, bb, y, seed],
            &[],
            0,
            0,
            (bin::LBETA as u32) | (1 << 16) | (1 << 17),
        );
        let oi = b.ops.len() - 1;
        b.ops[oi].flags |= OP_FLAG_ADJ_OVERWRITE;
        b.emit(
            op::ADJ_ACCUM,
            adj::TERNARY_RULE,
            0,
            &[a, bb, c, a, bb, c, y, seed],
            &[],
            0,
            0,
            (ternary::LOG_MIX as u32) | (1 << 18),
        );
        let oi2 = b.ops.len() - 1;
        b.ops[oi2].flags |= OP_FLAG_ADJ_OVERWRITE;
        b.cells(fwd, &[a, bb, c]);
        b.entries[0] = fwd;

        let slr = b.serialize(&offsets());
        let j = jit(&slr, 1);
        let mut tf = TestFrame::new(
            &b,
            b.functions[0].n_adj,
            vec![1.0, 2.0, 3.0, 0.0, 0.5],
            &table,
        );
        tf.adj[0] = 999.0;
        tf.adj[1] = 888.0;
        tf.adj[2] = 777.0;
        assert_eq!(tf.run(&j, 0), 0);
        assert_eq!(tf.adj[0].to_bits(), (0.5_f64 * (1.0 + 1.0)).to_bits());
        assert_eq!(tf.adj[1].to_bits(), (0.5_f64 * (2.0 * 2.0 + 3.0)).to_bits());
        assert_eq!(tf.adj[2].to_bits(), (0.5_f64 * (3.0 * 2.0)).to_bits());
    }
}

/// `lazy_select` must not defer throwing `Unary(LOG1P, LOG1P_CHECKED)` ops in
/// a peeled counted `For` loop, while unchecked `Unary(LOG1P, 0)` stays lazy.
#[test]
fn lazy_select_does_not_defer_checked_log1p() {
    use crate::slr1_gen::LOG1P_CHECKED;
    use crate::ERR_RUNTIME;

    let build = |checked: bool| {
        let mut b = Builder::new();
        let fwd = b.begin_function();
        let x = b.arg(3, 0);
        let cond = b.arg(1, 0);
        let lo = b.konst(0.0);
        let hi = b.konst(2.0);
        let z = b.konst(0.0);
        let fallback = b.konst(42.0);
        let out = b.for_loop(lo, hi, &[z], |b, iv, c| {
            let xi = b.extract(x, iv);
            let y = b.unary(U_LOG1P, xi);
            if checked {
                b.ops.last_mut().unwrap().aux = LOG1P_CHECKED;
            }
            let v = b.select(cond, fallback, y);
            vec![b.binary(B_ADD, c[0], v)]
        });
        b.target_add(out[0]);
        b.entries[0] = fwd;
        b
    };

    // Checked LOG1P with x[0] = -2.0 must execute and trap even when cond == 1.
    {
        let b = build(true);
        let slr = b.serialize(&offsets());
        let j = jit(&slr, 1);
        let table = callouts();
        let mut tf = TestFrame::new(&b, 0, vec![-2.0, 0.5, 0.5, 1.0], &table);
        assert_eq!(tf.run(&j, 0), ERR_RUNTIME);
    }

    // Unchecked LOG1P (aux == 0) remains eligible for lazy_select: when
    // cond == 1, the dead branch is deferred and never produces NaN/errors.
    {
        let b = build(false);
        let slr = b.serialize(&offsets());
        let j = jit(&slr, 1);
        let table = callouts();
        let mut tf = TestFrame::new(&b, 0, vec![-2.0, 0.5, 0.5, 1.0], &table);
        assert_eq!(tf.run(&j, 0), 0);
        assert_eq!(tf.f.lp, 126.0);
        assert!(tf.errors.is_empty());
    }
}

/// Regression test for `OP_FLAG_MAY_THROW` bitmask alignment: bit 1
/// (`slr1_gen::OP_FLAG_MAY_THROW`) must disqualify SIMD block planning (both
/// top-level and inside pure `IF` arms), while bit 0 (`OP_FLAG_EFFECT`) must
/// not be mistaken for `OP_FLAG_MAY_THROW`.
#[test]
fn for_block_op_flag_may_throw_uses_bit1_not_bit0() {
    use crate::slr1_gen::{FOR_BLOCK, FOR_CHUNK_REDUCE, OP_FLAG_EFFECT, OP_FLAG_MAY_THROW};
    assert_eq!(OP_FLAG_EFFECT, 1 << 0);
    assert_eq!(OP_FLAG_MAY_THROW, 1 << 1);
    let n = 64usize;
    for &in_if in &[false, true] {
        for &(flag, expect_simd) in &[(OP_FLAG_MAY_THROW, false), (OP_FLAG_EFFECT, true)] {
            let mut b = Builder::default();
            let fwd = b.begin_function();
            let x = b.arg(n as i32, 0);
            let lo = b.konst(0.0);
            let hi = b.konst((n - 1) as f64);
            let one = b.konst(1.0);
            let zero = b.konst(0.0);
            let from = b.ops.len();
            b.for_loop(lo, hi, &[], |b, iv, _| {
                let xi = b.extract(x, iv);
                let y = if in_if {
                    let cond = b.cmp(C_GT, one, zero);
                    b.if_else(
                        cond,
                        1,
                        |b| {
                            let y = b.unary(un::NEG, xi);
                            b.ops.last_mut().unwrap().flags |= flag;
                            vec![y]
                        },
                        |_| vec![xi],
                    )[0]
                } else {
                    let y = b.unary(un::NEG, xi);
                    b.ops.last_mut().unwrap().flags |= flag;
                    y
                };
                b.target_add(y);
                vec![]
            });
            for oi in from..b.ops.len() {
                if b.ops[oi].kind == op::FOR {
                    b.ops[oi].law |= FOR_BLOCK | FOR_CHUNK_REDUCE;
                }
            }
            b.entries[0] = fwd;
            let slr = b.serialize(&offsets());
            let mut data = vec![0.0; n];
            data[0] = -1e16;
            data[1] = -1.0;
            data[8] = 1e16;
            let table = callouts();
            let j2 = jit(&slr, 2);
            let m = crate::slr1::decode(&slr).expect("decode");
            let clif = crate::lower::function_clif(&m, 0, 2).expect("function_clif");
            assert_eq!(
                clif.contains("f64x2"),
                expect_simd,
                "in_if={in_if} flag={flag:#x} expect_simd={expect_simd}\n{clif}"
            );
            let mut tf = TestFrame::new(&b, 0, data, &table);
            assert_eq!(tf.run(&j2, 0), 0);
            let want: f64 = if expect_simd { 1.0 } else { 0.0 };
            assert_eq!(
                tf.f.lp.to_bits(),
                want.to_bits(),
                "in_if={in_if} flag={flag:#x}: lp={} want={want}",
                tf.f.lp
            );
        }
    }
}

/// Regression test for `zero_cells` invalidation: `ADJ_ZERO c; ADJ_ACCUM WHOLE c += v;
/// ADJ_ACCUM LP c` must yield `v + seed` (not `seed` alone) on both the register-fused
/// and tile-stage SIMD paths.
#[test]
fn for_block_simd_adj_zero_whole_then_lp_accumulates() {
    use crate::slr1_gen::{adj, FOR_CHUNK_REDUCE};
    let n = 64usize;
    let seed = 2.5_f64;
    let v_val = 3.0_f64;
    for &force_soa in &[false, true] {
        let mut b = Builder::default();
        let fwd = b.begin_function();
        let x = b.arg(n as i32, 0);
        let lo = b.konst(0.0);
        let hi = b.konst((n - 1) as f64);
        let one = b.konst(1.0);
        let from = b.ops.len();
        let mut cell_v = 0u32;
        b.for_loop(lo, hi, &[], |b, iv, _| {
            if force_soa {
                let _l = b.unary(un::LOG, one);
            }
            let xi = b.extract(x, iv);
            let c = b.binary(B_MUL, xi, one);
            cell_v = c;
            b.emit(op::ADJ_ZERO, 0, 0, &[c], &[], 0, 0, 0);
            b.emit(op::ADJ_ACCUM, A_WHOLE, 0, &[c, xi], &[], 0, 0, 0);
            b.emit(op::ADJ_ACCUM, adj::LP, 0, &[c], &[], 0, 0, 0);
            let d = b.value(1, 0);
            b.emit(op::ADJ_READ, 0, 0, &[c], &[d], 0, 0, 0);
            b.target_add(d);
            vec![]
        });
        b.cells(fwd, &[cell_v]);
        mark_for_block(&mut b, from);
        for oi in from..b.ops.len() {
            if b.ops[oi].kind == op::FOR {
                b.ops[oi].law |= FOR_CHUNK_REDUCE;
            }
        }
        b.entries[0] = fwd;
        let slr = b.serialize(&offsets());
        let m = crate::slr1::decode(&slr).expect("decode");
        let clif = crate::lower::function_clif(&m, 0, 2).expect("function_clif");
        assert!(
            clif.contains("f64x2"),
            "force_soa={force_soa} should use SIMD"
        );
        let data = vec![v_val; n];
        let table = callouts();
        let j0 = jit(&slr, 0);
        let j2 = jit(&slr, 2);
        let n_adj = b.functions[fwd as usize].n_adj;
        let mut t0 = TestFrame::new(&b, n_adj, data.clone(), &table);
        let mut t2 = TestFrame::new(&b, n_adj, data, &table);
        t0.f.lp_adj = seed;
        t2.f.lp_adj = seed;
        assert_eq!(t0.run(&j0, 0), 0);
        assert_eq!(t2.run(&j2, 0), 0);
        let want = (n as f64) * (v_val + seed);
        assert_eq!(t0.f.lp, want, "force_soa={force_soa} O0");
        assert_eq!(t2.f.lp, want, "force_soa={force_soa} O2");
    }
}

/// Loops containing `DOT_RUN` stay light: `plan` pins the op's own scalar
/// operands while loop-carried scalars remain promoted in Cranelift SSA
/// registers and match across O0 and O2 bit-for-bit.
#[test]
fn dot_run_keeps_loop_light_and_promotes_carried_scalar() {
    let n = 4usize;
    let mut b = Builder::new();
    let fwd = b.begin_function();
    let a = b.arg(n as i32, 0);
    let bv = b.arg(n as i32, n as u32);
    let lo = b.konst(0.0);
    let nb = b.arg(1, (2 * n) as u32);
    let hi = b.extract(nb, lo);
    let zero = b.konst(0.0);
    let ys = b.for_loop(lo, hi, &[zero], |b, iv, carried| {
        let d = b.scalar();
        b.emit(
            op::DOT_RUN,
            0,
            0,
            &[a, zero, bv, zero],
            &[d],
            0,
            0,
            n as u32,
        );
        let s = b.binary(B_ADD, carried[0], d);
        let s = b.binary(B_ADD, s, iv);
        vec![s]
    });
    b.target_add(ys[0]);
    b.entries[0] = fwd;

    let slr = b.serialize(&offsets());
    let m = crate::slr1::decode(&slr).unwrap();
    let clif = crate::lower::function_clif(&m, fwd, 2).unwrap();
    assert!(
        clif.lines()
            .any(|l| l.starts_with("block") && l.contains(": f64")),
        "expected promoted f64 SSA loop parameter despite DOT_RUN:\n{clif}"
    );

    let data = vec![1.0, 2.0, 3.0, 4.0, 0.5, -1.0, 2.5, 1.5, 5.0];
    let table = callouts();
    let j0 = jit(&slr, 0);
    let j2 = jit(&slr, 2);
    let mut t0 = TestFrame::new(&b, 0, data.clone(), &table);
    let mut t2 = TestFrame::new(&b, 0, data, &table);
    assert_eq!(t0.run(&j0, 0), 0);
    assert_eq!(t2.run(&j2, 0), 0);
    let dot = 1.0 * 0.5 + -2.0 + 3.0 * 2.5 + 4.0 * 1.5;
    let mut want = 0.0f64;
    for i in 0..6 {
        want = (want + dot) + (i as f64);
    }
    assert_eq!(t0.f.lp.to_bits(), want.to_bits());
    assert_eq!(t2.f.lp.to_bits(), t0.f.lp.to_bits());
}

/// Loops containing `ADJ_ACCUM::DOT_RULE` stay light: carried scalars remain
/// promoted in SSA registers and adjoints match across O0 and O2 bit-for-bit.
#[test]
fn dot_rule_keeps_loop_light_and_promotes_carried_scalar() {
    use crate::slr1_gen::adj;
    let n = 4usize;
    let mut b = Builder::new();
    let bwd = b.begin_function();
    let a = b.arg(n as i32, 0);
    let bv = b.arg(n as i32, n as u32);
    let seed = b.arg(1, (2 * n) as u32);
    let nb = b.arg(1, (2 * n + 1) as u32);
    let lo = b.konst(0.0);
    let hi = b.extract(nb, lo);
    let zero = b.konst(0.0);
    b.cells(bwd, &[a, bv]);
    let ys = b.for_loop(lo, hi, &[zero], |b, iv, carried| {
        b.emit(
            op::ADJ_ACCUM,
            adj::DOT_RULE,
            3,
            &[a, bv, a, zero, bv, zero, seed],
            &[],
            0,
            0,
            n as u32,
        );
        let s = b.binary(B_ADD, carried[0], iv);
        vec![s]
    });
    b.target_add(ys[0]);
    b.entries[1] = bwd;

    let slr = b.serialize(&offsets());
    let m = crate::slr1::decode(&slr).unwrap();
    let clif = crate::lower::function_clif(&m, bwd, 2).unwrap();
    assert!(
        clif.lines()
            .any(|l| l.starts_with("block") && l.contains(": f64")),
        "expected promoted f64 SSA loop parameter despite DOT_RULE:\n{clif}"
    );

    let data = vec![1.0, 2.0, 3.0, 4.0, 0.5, -1.0, 2.5, 1.5, 2.0, 4.0];
    let table = callouts();
    let n_adj = b.functions[bwd as usize].n_adj;
    let j0 = jit(&slr, 0);
    let j2 = jit(&slr, 2);
    let mut t0 = TestFrame::new(&b, n_adj, data.clone(), &table);
    let mut t2 = TestFrame::new(&b, n_adj, data, &table);
    assert_eq!(t0.run(&j0, 1), 0);
    assert_eq!(t2.run(&j2, 1), 0);
    assert_eq!(t0.f.lp.to_bits(), 10.0f64.to_bits());
    assert_eq!(t2.f.lp.to_bits(), t0.f.lp.to_bits());
    assert_eq!(t2.adj.len(), t0.adj.len());
    let a_vals = [1.0, 2.0, 3.0, 4.0];
    let b_vals = [0.5, -1.0, 2.5, 1.5];
    let mut want_adj = vec![0.0f64; 2 * n];
    for _ in 0..5 {
        for k in 0..n {
            want_adj[k] += 2.0 * b_vals[k];
            want_adj[n + k] += 2.0 * a_vals[k];
        }
    }
    for (k, ((&got2, &got0), &want)) in t2
        .adj
        .iter()
        .zip(t0.adj.iter())
        .zip(want_adj.iter())
        .enumerate()
    {
        assert_eq!(got0.to_bits(), want.to_bits(), "O0 adj[{k}] mismatch");
        assert_eq!(got2.to_bits(), got0.to_bits(), "O2 adj[{k}] mismatch");
    }
}

/// Loops containing `op::RNG` stay light: `plan` pins the RNG op's own scalar
/// operands (so a varying per-trip input is visible in memory and the output
/// written by the callout is read back) while loop-carried scalars remain
/// promoted in Cranelift SSA registers and match across O0 and O2 bit-for-bit.
#[test]
fn rng_keeps_loop_light_and_promotes_carried_scalar() {
    let mut b = Builder::new();
    b.sites = vec![SiteRec::default()];
    let fwd = b.begin_function();
    let x = b.arg(1, 0);
    let nb = b.arg(1, 1);
    let lo = b.konst(0.0);
    let hi = b.extract(nb, lo);
    let zero = b.konst(0.0);
    let ys = b.for_loop(lo, hi, &[zero], |b, iv, carried| {
        let mu = b.binary(B_ADD, x, iv);
        let r = b.scalar();
        b.emit(op::RNG, 0, 0, &[mu], &[r], 0, 0, 0);
        let s = b.binary(B_ADD, carried[0], r);
        vec![s]
    });
    b.target_add(ys[0]);
    b.entries[0] = fwd;

    let slr = b.serialize(&offsets());
    let m = crate::slr1::decode(&slr).unwrap();
    let clif = crate::lower::function_clif(&m, fwd, 2).unwrap();
    assert!(
        clif.lines()
            .any(|l| l.starts_with("block") && l.contains(": f64")),
        "expected promoted f64 SSA loop parameter despite op::RNG:\n{clif}"
    );

    // Reads ctx.in[0].data[0] (offset 0) and writes 2*in0 + 1 into ctx.out.data[0] (offset 104).
    extern "C" fn cb_rng_step(ctx: *mut u8, _fn_ptr: *mut u8, _frame: *mut u8) -> i32 {
        unsafe {
            let in_ptr = *(ctx as *const *const f64);
            let out_ptr = *(ctx.add(104) as *const *mut f64);
            *out_ptr = 2.0 * (*in_ptr) + 1.0;
        }
        0
    }
    let mut table = callouts();
    table[fns::CALL_KERNEL as usize] =
        cb_rng_step as extern "C" fn(*mut u8, *mut u8, *mut u8) -> i32 as usize;
    let j0 = jit(&slr, 0);
    let j2 = jit(&slr, 2);
    let mut t0 = TestFrame::new(&b, 0, vec![1.5, 5.0], &table);
    let mut t2 = TestFrame::new(&b, 0, vec![1.5, 5.0], &table);
    assert_eq!(t0.run(&j0, 0), 0);
    assert_eq!(t2.run(&j2, 0), 0);
    let mut want = 0.0f64;
    for i in 0..=5 {
        want += 2.0 * (1.5 + i as f64) + 1.0;
    }
    assert_eq!(t0.f.lp.to_bits(), want.to_bits());
    assert_eq!(t2.f.lp.to_bits(), t0.f.lp.to_bits());
}

/// Loops containing vector `PRINT`, `REJECT`, and `FATAL_ERROR` stay light:
/// multi-element values are never promoted and scalar operands are copied to
/// the stack in `message_op`, so loop-carried scalars remain in SSA registers.
#[test]
fn vector_messages_keep_loops_light_and_promote_carried_scalar() {
    let xs = [0.5, -1.25, 2.0, 3.5, -0.75, 1.5];
    let vec_arg = [10.0, 20.0, 30.0];
    for (kind, k) in [(op::PRINT, 0), (op::REJECT, 1), (op::FATAL_ERROR, 2)] {
        let mut b = Builder::new();
        b.messages = vec![b"m".to_vec()];
        let fwd = b.begin_function();
        let x = b.arg(xs.len() as i32, 0);
        let v = b.arg(vec_arg.len() as i32, xs.len() as u32);
        let lo = b.konst(0.0);
        let nb = b.arg(1, (xs.len() + vec_arg.len()) as u32);
        let hi = b.extract(nb, lo);
        let z = b.konst(0.0);
        let limit = b.konst(4.0);
        let out = b.for_loop(lo, hi, &[z], |b, iv, c| {
            let xi = b.extract(x, iv);
            let s = b.binary(B_ADD, c[0], xi);
            let big = b.cmp(C_GT, s, limit);
            b.if_else(
                big,
                0,
                |b| {
                    b.emit(kind, 0, 0, &[v, s], &[], 0, 0, 0);
                    vec![]
                },
                |_| vec![],
            );
            vec![s]
        });
        b.target_add(out[0]);
        b.entries[0] = fwd;
        let slr = b.serialize(&offsets());
        let m = crate::slr1::decode(&slr).unwrap();
        let clif = crate::lower::function_clif(&m, fwd, 2).unwrap();
        assert!(
            clif.lines()
                .any(|l| l.starts_with("block") && l.contains(": f64")),
            "expected promoted f64 SSA loop parameter despite vector message kind={k}:\n{clif}"
        );
        let mut data = xs.to_vec();
        data.extend_from_slice(&vec_arg);
        data.push((xs.len() - 1) as f64);
        let table = callouts();
        let j0 = jit(&slr, 0);
        let j2 = jit(&slr, 2);
        let mut t0 = TestFrame::new(&b, 0, data.clone(), &table);
        let mut t2 = TestFrame::new(&b, 0, data, &table);
        let rc0 = t0.run(&j0, 0);
        let rc2 = t2.run(&j2, 0);
        assert_eq!(rc2, rc0, "kind={k} rc mismatch");
        assert_eq!(t2.errors, t0.errors, "kind={k} messages mismatch");
        assert_eq!(t2.f.lp.to_bits(), t0.f.lp.to_bits(), "kind={k} lp mismatch");
        assert!(!t2.errors.is_empty(), "kind={k} expected message to fire");
    }
}

/// Non-light functions exceeding `CHUNK_INSTS` are partitioned into chunks by
/// the O(N) `Planner` cost estimator and match across O0 and O2 bit-for-bit.
#[test]
fn planner_chunks_large_non_light_function_and_matches_o0_o2() {
    let mut b = Builder::new();
    let fwd = b.begin_function();
    let x = b.arg(1, 0);
    let inc = b.konst(0.25);
    let mut acc = x;
    // > WHOLE_OPS (1024) ops so `Planner` may split the function, and it
    // exceeds CHUNK_INSTS.
    for _ in 0..1100 {
        acc = b.binary(B_ADD, acc, inc);
    }
    b.target_add(acc);
    b.entries[0] = fwd;

    let slr = b.serialize(&offsets());
    let m = crate::slr1::decode(&slr).unwrap();
    let compiled = crate::lower::compile(
        &m,
        &crate::Options {
            abi_version: crate::slr1::ABI_VERSION,
            flags: crate::FLAG_VERIFY_IR,
            opt_level: 2,
            reserved: 0,
        },
    )
    .expect("compile chunked function");
    assert!(
        compiled
            .symbols
            .iter()
            .any(|(_, _, name)| name.contains("_r")),
        "expected Planner to emit region chunks, got symbols: {:?}",
        compiled.symbols.iter().map(|s| &s.2).collect::<Vec<_>>()
    );

    let table = callouts();
    let j0 = jit(&slr, 0);
    let j2 = jit(&slr, 2);
    let mut t0 = TestFrame::new(&b, 0, vec![1.5], &table);
    let mut t2 = TestFrame::new(&b, 0, vec![1.5], &table);
    assert_eq!(t0.run(&j0, 0), 0);
    assert_eq!(t2.run(&j2, 0), 0);
    assert_eq!(t0.f.lp.to_bits(), (1.5f64 + 1100.0 * 0.25).to_bits());
    assert_eq!(t2.f.lp.to_bits(), t0.f.lp.to_bits());
}

/// A loop too large to keep whole is split into chunks, and each chunk keeps
/// its scalars in variables (see `Promo`). Values that one chunk defines and a
/// later chunk reads, and the value carried around the backedge, cross the
/// chunk boundaries through memory and keep their bits.
#[test]
fn split_loop_chunks_promote_and_carry_values_across_chunks() {
    const ADDS: usize = 1100;
    let mut b = Builder::new();
    let fwd = b.begin_function();
    let x = b.arg(1, 0);
    let n = b.arg(1, 1);
    let lo = b.konst(0.0);
    let inc = b.konst(0.25);
    let two = b.konst(2.0);
    let out = b.for_loop(lo, n, &[x], |b, _, carried| {
        // `first` is defined in the first chunk and read in the last.
        let first = b.binary(B_MUL, carried[0], two);
        let mut t = carried[0];
        for _ in 0..ADDS {
            t = b.binary(B_ADD, t, inc);
        }
        vec![b.binary(B_ADD, t, first)]
    });
    b.target_add(out[0]);
    b.entries[0] = fwd;

    let slr = b.serialize(&offsets());
    let m = crate::slr1::decode(&slr).unwrap();
    for level in [0, 2] {
        let compiled = crate::lower::compile(
            &m,
            &crate::Options {
                abi_version: crate::slr1::ABI_VERSION,
                flags: crate::FLAG_VERIFY_IR,
                opt_level: level,
                reserved: 0,
            },
        )
        .expect("compile split loop");
        let chunks = compiled
            .symbols
            .iter()
            .filter(|s| s.2.contains("_r"))
            .count();
        assert!(chunks >= 2, "level {level}: expected a split loop body");
    }
    // Each chunk reads the chain from variables: it loads only the values
    // that an earlier chunk or trip left in memory, not one per add.
    for clif in crate::lower::chunk_clifs(&m, fwd, 2).unwrap() {
        let loads = clif.matches("load.f64").count();
        assert!(loads <= 4, "{loads} f64 loads in a chunk:\n{clif}");
    }
    // For bounds are inclusive: trips 0, 1, 2 and 3.
    let mut want = 1.5f64;
    for _ in 0..=3 {
        let first = want * 2.0;
        let mut t = want;
        for _ in 0..ADDS {
            t += 0.25;
        }
        want = t + first;
    }
    let table = callouts();
    for level in [0, 2] {
        let j = jit(&slr, level);
        let mut t = TestFrame::new(&b, 0, vec![1.5, 3.0], &table);
        assert_eq!(t.run(&j, 0), 0);
        assert_eq!(t.f.lp.to_bits(), want.to_bits(), "level {level}");
    }
}

/// A Const scalar is read from the pool (`SlotFacts::sources`), but its
/// adjoint cell lives in `IrFrame::adj` like any other. A scope that keeps
/// the cell in a variable loads it before the first adjoint op, so an
/// accumulation adds to the seeded value, whether the read that follows runs
/// in the same function or in a later chunk.
#[test]
fn source_backed_scalar_keeps_its_live_adjoint() {
    for split in [false, true] {
        let mut b = Builder::new();
        let fwd = b.begin_function();
        let x = b.arg(1, 0);
        let c = b.konst(2.0);
        let one = b.konst(1.0);
        let inc = b.konst(0.25);
        b.cells(fwd, &[c]);
        b.adj(A_WHOLE, &[c, one]);
        let mut pad = x;
        if split {
            // > WHOLE_OPS (1024) ops, so `Planner` puts the read in a later
            // chunk than the accumulation.
            for _ in 0..1100 {
                pad = b.binary(B_ADD, pad, inc);
            }
        }
        let dc = b.emit1(op::ADJ_READ, 0, &[c], 1);
        b.target_add(dc);
        b.target_add(pad);
        b.entries[0] = fwd;
        let n_adj = b.functions[fwd as usize].n_adj;
        assert_eq!(n_adj, 1);

        let slr = b.serialize(&offsets());
        if split {
            let m = crate::slr1::decode(&slr).unwrap();
            let chunks = crate::lower::chunk_clifs(&m, fwd, 2).unwrap();
            assert!(chunks.len() >= 2, "expected a split body");
        }
        let pad_want = if split { 1.5 + 1100.0 * 0.25 } else { 1.5 };
        let table = callouts();
        for level in [0, 2] {
            let j = jit(&slr, level);
            let mut t = TestFrame::new(&b, n_adj, vec![1.5], &table);
            t.adj[0] = 7.0;
            assert_eq!(t.run(&j, 0), 0);
            assert_eq!(t.adj[0], 8.0, "split {split} level {level}: adjoint");
            assert_eq!(t.f.lp, 8.0 + pad_want, "split {split} level {level}: lp");
        }
    }
}

/// An `ADJ_ZERO_PREFIX` in one arm of an If defines a variable for each
/// promoted cell below its count. A loop in the other arm that reads only
/// primal values and then rejects must not spill that variable on its
/// failure edge: on this path nothing defined it, and the store would
/// overwrite the untouched adjoint with 0.0.
#[test]
fn reject_does_not_spill_an_adjoint_from_a_sibling_arm() {
    use crate::slr1_gen::ADJ_ZERO_PREFIX;
    let mut b = Builder::new();
    b.messages = vec![b"bad".to_vec()];
    let fwd = b.begin_function();
    let x = b.arg(4, 0);
    let flag = b.arg(1, 4);
    let lo = b.konst(0.0);
    let zero = b.konst(0.0);
    // A trip count from data keeps the loop rolled (`counted_loop`).
    let hi_arg = b.arg(1, 5);
    let hi = b.extract(hi_arg, lo);
    let s = b.extract(x, lo);
    b.cells(fwd, &[s]);
    let take_zero = b.cmp(cmp::GT, flag, zero);
    b.if_else(
        take_zero,
        0,
        |b| {
            b.emit(op::ADJ_ZERO, 0, ADJ_ZERO_PREFIX, &[], &[], 0, 0, 1);
            vec![]
        },
        |b| {
            let out = b.for_loop(lo, hi, &[zero], |b, iv, c| {
                let xi = b.extract(x, iv);
                let neg = b.cmp(cmp::LT, xi, zero);
                b.if_else(
                    neg,
                    0,
                    |b| {
                        b.emit(op::REJECT, 0, 0, &[xi], &[], 0, 0, 0);
                        vec![]
                    },
                    |_| vec![],
                );
                let t = b.binary(B_ADD, c[0], s);
                vec![b.binary(B_ADD, t, xi)]
            });
            b.target_add(out[0]);
            vec![]
        },
    );
    b.entries[0] = fwd;
    let n_adj = b.functions[fwd as usize].n_adj;
    assert_eq!(n_adj, 1);

    let slr = b.serialize(&offsets());
    let table = callouts();
    for level in [0, 2] {
        let j = jit(&slr, level);
        // The loop arm rejects on trip 2 and leaves the adjoint alone.
        let mut t = TestFrame::new(&b, n_adj, vec![1.0, 2.0, -3.0, 4.0, 0.0, 3.0], &table);
        t.adj[0] = 7.0;
        assert_eq!(t.run(&j, 0), 1, "level {level}");
        assert_eq!(
            t.errors,
            vec!["message kind=1 id=0 [-3.0]"],
            "level {level}"
        );
        assert_eq!(t.adj[0], 7.0, "level {level}: untouched adjoint");
        // The zeroing arm clears it.
        let mut t = TestFrame::new(&b, n_adj, vec![1.0, 2.0, -3.0, 4.0, 1.0, 3.0], &table);
        t.adj[0] = 7.0;
        assert_eq!(t.run(&j, 0), 0, "level {level}");
        assert_eq!(t.adj[0], 0.0, "level {level}: zeroed adjoint");
    }
}

/// Mixed vector + promoted-scalar `REJECT` inside a light loop flushes the
/// observable promoted adjoint prefix accumulated on prior trips before aborting.
#[test]
fn vector_reject_flushes_promoted_adjoint_prefix() {
    use crate::slr1_gen::adj;
    let xs = [1.0, 2.0, -5.0, 4.0];
    let vec_arg = [7.0, 8.0, 9.0];
    let mut b = Builder::new();
    b.messages = vec![b"bad".to_vec()];
    let bwd = b.begin_function();
    let x = b.arg(xs.len() as i32, 0);
    let v = b.arg(vec_arg.len() as i32, xs.len() as u32);
    let dst = b.arg(1, (xs.len() + vec_arg.len()) as u32);
    let nb = b.arg(1, (xs.len() + vec_arg.len() + 1) as u32);
    let lo = b.konst(0.0);
    let hi = b.extract(nb, lo);
    let zero = b.konst(0.0);
    b.cells(bwd, &[dst]);
    let out = b.for_loop(lo, hi, &[zero], |b, iv, c| {
        let xi = b.extract(x, iv);
        let s = b.binary(B_ADD, c[0], xi);
        let neg = b.cmp(cmp::LT, xi, zero);
        b.if_else(
            neg,
            0,
            |b| {
                b.emit(op::REJECT, 0, 0, &[v, s], &[], 0, 0, 0);
                vec![]
            },
            |_| vec![],
        );
        b.emit(op::ADJ_ACCUM, adj::WHOLE, 0, &[dst, xi], &[], 0, 0, 0);
        vec![s]
    });
    b.target_add(out[0]);
    b.entries[1] = bwd;

    let slr = b.serialize(&offsets());
    let m = crate::slr1::decode(&slr).unwrap();
    let clif = crate::lower::function_clif(&m, bwd, 2).unwrap();
    assert!(
        clif.lines()
            .any(|l| l.starts_with("block") && l.contains(": f64")),
        "expected promoted f64 SSA loop parameter despite vector REJECT:\n{clif}"
    );

    let mut data = xs.to_vec();
    data.extend_from_slice(&vec_arg);
    data.push(0.0); // dst
    data.push((xs.len() - 1) as f64);
    let table = callouts();
    let n_adj = b.functions[bwd as usize].n_adj;
    let j0 = jit(&slr, 0);
    let j2 = jit(&slr, 2);
    let mut t0 = TestFrame::new(&b, n_adj, data.clone(), &table);
    let mut t2 = TestFrame::new(&b, n_adj, data, &table);
    assert_eq!(t0.run(&j0, 1), 1);
    assert_eq!(t2.run(&j2, 1), 1);
    assert_eq!(
        t0.errors,
        vec!["message kind=1 id=0 [7.0, 8.0, 9.0] [-2.0]"]
    );
    assert_eq!(t2.errors, t0.errors);
    // Trips 0 and 1 accumulated 1.0 + 2.0 = 3.0 into dst's adjoint cell before trip 2 rejected.
    assert_eq!(t0.adj[0].to_bits(), 3.0f64.to_bits());
    assert_eq!(t2.adj[0].to_bits(), t0.adj[0].to_bits());
}

/// 64-operand `TAPE_PUSH_F64` ops emit per-operand reserve/copy code; the
/// weighted `whole_body` gate and `Planner` estimator must chunk sequences of
/// wide tape pushes rather than underestimating them into one giant function.
#[test]
fn planner_chunks_wide_tape_push_f64_accurately() {
    let mut b = Builder::new();
    let fwd = b.begin_function();
    let x = b.arg(1, 0);
    let args = vec![x; 64];
    // 60 ops * (1 + 4*64) > WHOLE_OPS, and each 64-operand push emits ~1800+
    // Cranelift insts, so Planner must split into many chunks.
    for _ in 0..60 {
        b.emit(op::TAPE_PUSH_F64, 0, 0, &args, &[], 0, 0, 0);
    }
    b.target_add(x);
    b.entries[0] = fwd;

    let slr = b.serialize(&offsets());
    let m = crate::slr1::decode(&slr).unwrap();
    let compiled = crate::lower::compile(
        &m,
        &crate::Options {
            abi_version: crate::slr1::ABI_VERSION,
            flags: crate::FLAG_VERIFY_IR,
            opt_level: 2,
            reserved: 0,
        },
    )
    .expect("compile wide TAPE_PUSH_F64");
    let n_chunks = compiled
        .symbols
        .iter()
        .filter(|(_, _, name)| name.contains("_r"))
        .count();
    assert!(
        n_chunks >= 40,
        "expected Planner to split 60x 64-op TAPE_PUSH_F64 into many chunks, got {n_chunks}"
    );

    let table = callouts();
    let j0 = jit(&slr, 0);
    let j2 = jit(&slr, 2);
    let mut t0 = TestFrame::new(&b, 0, vec![2.5], &table);
    let mut t2 = TestFrame::new(&b, 0, vec![2.5], &table);
    assert_eq!(t0.run(&j0, 0), 0);
    assert_eq!(t2.run(&j2, 0), 0);
    assert_eq!(t0.f.f64_top, 60 * 64);
    assert_eq!(t2.f.f64_top, t0.f.f64_top);
    assert_eq!(t2.f.lp.to_bits(), t0.f.lp.to_bits());
}

/// Repeated `PRINT` ops reuse a single `ExplicitSlot` per function (preventing
/// O(N) stack-frame blowup), and functions with many wide `PRINT` ops are
/// disqualified from `whole_body` and chunked by `Planner`.
#[test]
fn wide_print_reuses_stack_slot_and_chunks_when_large() {
    // Part A: Light function with 20 PRINT ops x 16 operands allocates only 1 explicit_slot.
    {
        let mut b = Builder::new();
        b.messages = vec![b"m".to_vec()];
        let fwd = b.begin_function();
        let x = b.arg(1, 0);
        let args = vec![x; 16];
        for _ in 0..20 {
            b.emit(op::PRINT, 0, 0, &args, &[], 0, 0, 0);
        }
        b.target_add(x);
        b.entries[0] = fwd;
        let slr = b.serialize(&offsets());
        let m = crate::slr1::decode(&slr).unwrap();
        let clif = crate::lower::function_clif(&m, fwd, 2).unwrap();
        // 1 slot for `msg_slot` (frame check text) + 1 shared `msg_args_slot`
        // (24 * 16 = 384 bytes) reused across all 20 PRINT ops.
        let n_args_slots = clif.matches("explicit_slot 384").count();
        assert_eq!(
            n_args_slots, 1,
            "expected 20 PRINT ops to share 1 384-byte msg_args_slot, got {n_args_slots}:\n{clif}"
        );
    }

    // Part B: 120 PRINT ops x 64 operands (< WHOLE_OPS raw ops, > WHOLE_OPS weighted)
    // must be chunked by Planner rather than compiled as one huge body.
    {
        let mut b = Builder::new();
        b.messages = vec![b"m".to_vec()];
        let fwd = b.begin_function();
        let x = b.arg(1, 0);
        let args = vec![x; 64];
        for _ in 0..120 {
            b.emit(op::PRINT, 0, 0, &args, &[], 0, 0, 0);
        }
        b.target_add(x);
        b.entries[0] = fwd;
        let slr = b.serialize(&offsets());
        let m = crate::slr1::decode(&slr).unwrap();
        let compiled = crate::lower::compile(
            &m,
            &crate::Options {
                abi_version: crate::slr1::ABI_VERSION,
                flags: crate::FLAG_VERIFY_IR,
                opt_level: 2,
                reserved: 0,
            },
        )
        .expect("compile wide PRINT function");
        let n_chunks = compiled
            .symbols
            .iter()
            .filter(|(_, _, name)| name.contains("_r"))
            .count();
        assert!(
            n_chunks >= 10,
            "expected Planner to chunk 120x 64-op PRINT function, got {n_chunks} chunks"
        );
        let table = callouts();
        let j2 = jit(&slr, 2);
        let mut t2 = TestFrame::new(&b, 0, vec![3.0], &table);
        assert_eq!(t2.run(&j2, 0), 0);
        assert_eq!(t2.errors.len(), 120);
        assert_eq!(t2.f.lp.to_bits(), 3.0f64.to_bits());
    }
}

/// Narrow-then-wide `PRINT` ops in one function share a single `msg_args_slot`
/// sized to that function's widest message (10 operands = 240 bytes), and a
/// wide `PRINT` (64 operands) in another function does not bloat the narrow
/// function's stack frame.
#[test]
fn message_args_slot_scoped_per_function_and_reuses_narrow_then_wide() {
    let mut b = Builder::new();
    b.messages = vec![b"m".to_vec()];

    // Function 0: narrow (2 operands) then wide (10 operands) -> single 240-byte slot.
    let f0 = b.begin_function();
    let x0 = b.arg(1, 0);
    let y0 = b.arg(1, 1);
    let narrow = vec![x0, y0];
    let wide10 = vec![x0, y0, x0, y0, x0, y0, x0, y0, x0, y0];
    b.emit(op::PRINT, 0, 0, &narrow, &[], 0, 0, 0);
    b.emit(op::PRINT, 0, 0, &wide10, &[], 0, 0, 0);
    b.target_add(x0);
    b.entries[0] = f0;

    // Function 1: very wide (64 operands = 1536 bytes) in a separate entry.
    let f1 = b.begin_function();
    let x1 = b.arg(1, 0);
    let wide64 = vec![x1; 64];
    b.emit(op::PRINT, 0, 0, &wide64, &[], 0, 0, 0);
    b.target_add(x1);
    b.entries[1] = f1;

    let slr = b.serialize(&offsets());
    let m = crate::slr1::decode(&slr).unwrap();

    // f0 must allocate a single 240-byte slot (10*24) — no separate 48-byte
    // slot for the 2-operand PRINT, and no 1536-byte bloat from f1.
    let clif0 = crate::lower::function_clif(&m, f0, 2).unwrap();
    assert_eq!(
        clif0.matches("explicit_slot 240").count(),
        1,
        "expected f0 to reuse one 240-byte msg_args_slot:\n{clif0}"
    );
    assert!(
        !clif0.contains("explicit_slot 48"),
        "narrow 2-operand PRINT must reuse the 240-byte slot, not allocate a 48-byte slot:\n{clif0}"
    );
    assert!(
        !clif0.contains("explicit_slot 1536"),
        "f1's 64-operand PRINT must not bloat f0's stack frame:\n{clif0}"
    );

    let table = callouts();
    let j2 = jit(&slr, 2);
    let mut t = TestFrame::new(&b, 0, vec![1.5, 2.5], &table);
    assert_eq!(t.run(&j2, 0), 0);
    assert_eq!(
        t.errors,
        vec![
            "message kind=0 id=0 [1.5] [2.5]",
            "message kind=0 id=0 [1.5] [2.5] [1.5] [2.5] [1.5] [2.5] [1.5] [2.5] [1.5] [2.5]",
        ]
    );
}

/// When a child region is split into chunks by `Planner`, wide `PRINT` ops
/// inside that child region must not bloat the parent function's own
/// `msg_args_slot` (the parent only emits `call_chunk` for the child).
#[test]
fn parent_message_args_slot_ignores_chunked_child_region() {
    let mut b = Builder::new();
    b.messages = vec![b"m".to_vec()];
    let fwd = b.begin_function();
    let x = b.arg(1, 0);
    let y = b.arg(1, 1);
    let zero = b.konst(0.0);
    let cond = b.cmp(C_GT, x, zero);
    // Parent has only a narrow 2-operand PRINT (48 bytes).
    b.emit(op::PRINT, 0, 0, &[x, y], &[], 0, 0, 0);
    // Child `If` arm has 40 wide 64-operand PRINTs -> chunked by Planner.
    let wide64 = vec![x; 64];
    b.if_else(
        cond,
        0,
        |b| {
            for _ in 0..40 {
                b.emit(op::PRINT, 0, 0, &wide64, &[], 0, 0, 0);
            }
            vec![]
        },
        |_| vec![],
    );
    b.target_add(x);
    b.entries[0] = fwd;

    let slr = b.serialize(&offsets());
    let m = crate::slr1::decode(&slr).unwrap();
    let clif = crate::lower::planned_function_clif(&m, fwd, 2).unwrap();
    assert_eq!(
        clif.matches("explicit_slot 48").count(),
        1,
        "expected parent to allocate only a 48-byte msg_args_slot:\n{clif}"
    );
    assert!(
        !clif.contains("explicit_slot 1536"),
        "chunked child region's 64-operand PRINT must not bloat parent's stack frame:\n{clif}"
    );

    let table = callouts();
    let j2 = jit(&slr, 2);
    let mut t = TestFrame::new(&b, 0, vec![1.0, 2.0], &table);
    assert_eq!(t.run(&j2, 0), 0);
    assert_eq!(t.errors.len(), 41);
    assert_eq!(t.errors[0], "message kind=0 id=0 [1.0] [2.0]");
}

#[test]
fn large_stack_frame_probestack() {
    // Swapping two carried N-element vectors in a dynamic-trip For loop
    // triggers an overlapping parallel assignment (`assign`), allocating a
    // single 2 * N * 8-byte ExplicitSlot in Cranelift (a constant 3-trip loop
    // would unroll 3x):
    //   - N = 1024 -> 16,384 B (16 KiB < 20 KiB, x86-64 unrolled inline probe;
    //     AArch64 unrolls at most three 4 KiB probes)
    //   - N = 2048 -> 32,768 B (32 KiB >= x86-64 20 KiB cutoff, looped probe)
    // Well past Windows' 4 KB guard page / 8 KB __chkstk threshold.
    for &(n, expected_slot_bytes) in &[(1024usize, 16384u32), (2048usize, 32768u32)] {
        let mut b = Builder::default();
        let fwd = b.begin_function();
        let x = b.arg(n as i32, 0);
        let y = b.arg(n as i32, n as u32);
        let hi = b.arg(1, (2 * n) as u32);
        let lo = b.konst(1.0);
        let iv = b.scalar();
        let ca = b.vec(n as i32);
        let cb = b.vec(n as i32);
        let r = b.region(vec![iv, ca, cb]);
        b.cur.push(r);
        b.yield_(&[cb, ca]);
        b.cur.pop();
        let out_a = b.vec(n as i32);
        let out_b = b.vec(n as i32);
        b.emit(op::FOR, 0, 0, &[lo, hi, x, y], &[out_a, out_b], r, 1, 0);
        let swapped = [out_a, out_b];
        let zero = b.konst(0.0);
        let nm1 = b.konst((n - 1) as f64);
        let sum = b.for_loop(zero, nm1, &[zero], |b, iv, c| {
            let a = b.extract(swapped[0], iv);
            let bv = b.extract(swapped[1], iv);
            let two = b.konst(2.0);
            let scaled = b.binary(B_MUL, bv, two);
            let term = b.binary(B_ADD, a, scaled);
            vec![b.binary(B_ADD, c[0], term)]
        })[0];
        b.target_add(sum);
        b.entries[0] = fwd;

        let slr = b.serialize(&offsets());
        let m = crate::slr1::decode(&slr).expect("decode");
        let clif = crate::lower::function_clif(&m, 0, 1).expect("function_clif");
        let total_slot_bytes: u32 = clif
            .lines()
            .filter_map(|line| {
                let (_, rest) = line.split_once("explicit_slot ")?;
                rest.split(|c: char| !c.is_ascii_digit())
                    .next()?
                    .parse::<u32>()
                    .ok()
            })
            .sum();
        let slot_marker = format!("explicit_slot {expected_slot_bytes}");
        assert!(
            clif.contains(&slot_marker),
            "expected `{slot_marker}` in CLIF for N={n}, got:\n{clif}"
        );
        // N = 1024 must stay strictly below Cranelift's x86-64 20 KiB loop
        // threshold (PROBE_MAX_UNROLL = 4 * 4 KiB; AArch64 unrolls at most
        // three 4 KiB probes) so x86-64 exercises unrolled inline probes;
        // N = 2048 must stay >= 32 KiB so both architectures use the loop.
        let max_expected = if expected_slot_bytes < 20480 {
            20480
        } else {
            expected_slot_bytes + 4096
        };
        assert!(
            total_slot_bytes >= expected_slot_bytes && total_slot_bytes < max_expected,
            "expected total explicit_slot bytes in [{expected_slot_bytes}, {max_expected}) for N={n}, got {total_slot_bytes}:\n{clif}"
        );

        let mut data = Vec::with_capacity(2 * n + 1);
        let mut want = 0.0f64;
        for i in 0..n {
            let xi = 0.25 + 0.001 * (i as f64);
            let yi = -0.5 + 0.002 * (i as f64);
            data.push(xi);
            want += yi + xi * 2.0;
        }
        for i in 0..n {
            data.push(-0.5 + 0.002 * (i as f64));
        }
        data.push(3.0);

        // Execute on a fresh thread so Windows starts with minimal committed
        // stack pages and genuinely exercises inline stack probing.
        for opt_level in [0u32, 1, 2] {
            let got = std::thread::scope(|s| {
                s.spawn(|| {
                    let table = callouts();
                    let j = jit(&slr, opt_level);
                    let mut tf = TestFrame::new(&b, 0, data.clone(), &table);
                    assert_eq!(tf.run(&j, 0), 0);
                    tf.f.lp
                })
                .join()
                .expect("worker thread panicked")
            });
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "N={n} opt_level={opt_level}: got {got}, want {want}"
            );
        }
    }
}

/// A gather whose index an Extract reads from a Const table of integers (as
/// preparation stores a data index such as `y[i]` or `g[i]`) runs without
/// the index checks when every entry of the table is in range, in both the
/// FOR_BLOCK and the scalar lowering, and keeps them otherwise: the results
/// and errors are those of the same loop reading its indices from data.
#[test]
fn table_read_indices_skip_checks_only_when_every_entry_fits() {
    use crate::slr1_gen::{FOR_BLOCK, FOR_CHUNK_REDUCE};
    let n_trips = 70usize;
    let p_len = 40usize;
    // from_table: the indices are a Const of `entries`; otherwise an Arg
    // after p in the data.
    let build = |entries: &[f64], from_table: bool, law: u8| {
        let mut b = Builder::new();
        let fwd = b.begin_function();
        let p = b.arg(p_len as i32, 0);
        let idx = if from_table {
            b.konst_vec(entries)
        } else {
            b.arg(entries.len() as i32, p_len as u32)
        };
        let lo = b.konst(0.0);
        let hi = b.konst((n_trips - 1) as f64);
        let mut k_v = 0u32;
        b.for_loop(lo, hi, &[], |b, iv, _| {
            let k = b.extract(idx, iv);
            k_v = k;
            let pi = b.extract(p, k);
            let l = b.unary(un::LOG, pi);
            b.target_add(l);
            vec![]
        });
        let loop_oi = b.ops.len() - 1;
        assert_eq!(b.ops[loop_oi].kind, op::FOR);
        b.ops[loop_oi].law |= law;
        b.entries[0] = fwd;
        let slr = b.serialize(&offsets());
        (b, fwd, k_v, slr)
    };
    let fits: Vec<f64> = (0..n_trips).map(|k| ((k * 7) % p_len) as f64).collect();
    let mut past = fits.clone();
    past[65] = p_len as f64;
    let mut half = fits.clone();
    half[3] = 2.5;
    // Every entry fits, but the loop reads past the end of the table: the
    // failed read of the table must stop the loop before the unchecked
    // gather uses its result.
    let short = fits[..50].to_vec();
    let p: Vec<f64> = (0..p_len).map(|i| 0.5 + 0.01 * i as f64).collect();
    let table = callouts();
    let conversions = |clif: &str| clif.matches("fcvt_from_sint").count();

    for law in [FOR_BLOCK | FOR_CHUNK_REDUCE, 0] {
        // Only a table whose every entry is in range drops the checks.
        let mut counts = Vec::new();
        for (entries, in_range) in [
            (&fits, true),
            (&past, false),
            (&half, false),
            (&short, false),
        ] {
            let (bt, ft, k, slr_t) = build(entries, true, law);
            let (ba, _, _, slr_a) = build(entries, false, law);
            let mt = crate::slr1::decode(&slr_t).unwrap();
            let ma = crate::slr1::decode(&slr_a).unwrap();
            let ranges = crate::lower::table_read_ranges(&mt);
            let range_of = |v: u32| ranges.iter().find(|r| r.0 == v).map(|r| r.1);
            let whole = entries.iter().all(|&x| x == x.trunc());
            let want = whole.then(|| (0, entries.iter().fold(0.0f64, |a, &x| a.max(x)) as i64));
            assert_eq!(range_of(k), want, "law={law}");
            assert!(crate::lower::table_read_ranges(&ma).is_empty());
            let ct = crate::lower::function_clif(&mt, ft, 2).unwrap();
            counts.push(conversions(&ct));
            for level in [0, 2] {
                let jt = jit(&slr_t, level);
                let ja = jit(&slr_a, level);
                let mut tt = TestFrame::new(&bt, 0, p.clone(), &table);
                let data = [p.clone(), entries.clone()].concat();
                let mut ta = TestFrame::new(&ba, 0, data, &table);
                let (rt, ra) = (tt.run(&jt, 0), ta.run(&ja, 0));
                assert_eq!(rt, ra, "law={law} level={level}");
                assert_eq!(rt == 0, in_range, "law={law} level={level}");
                assert_eq!(
                    tt.f.lp.to_bits(),
                    ta.f.lp.to_bits(),
                    "law={law} level={level}"
                );
                assert_eq!(tt.errors, ta.errors, "law={law} level={level}");
            }
        }
        assert!(
            counts[0] < counts[1],
            "law={law}: the index checks stayed {counts:?}"
        );
        assert!(
            counts[0] < counts[2],
            "law={law}: the index checks stayed {counts:?}"
        );
    }

    // Two Extracts from the table may write the value (the Fwd and FwdBwd
    // functions of a model do); any other writer removes it.
    for other in [false, true] {
        let mut b = Builder::new();
        let f0 = b.begin_function();
        let t = b.konst_vec(&fits);
        let i0 = b.konst(3.0);
        let k = b.extract(t, i0);
        b.target_add(k);
        let f1 = b.begin_function();
        if other {
            b.emit(op::CONST, 0, 0, &[], &[k], 0, 0, 0);
        } else {
            b.emit(op::EXTRACT, 0, 0, &[t, i0], &[k], 0, 0, 0);
        }
        b.target_add(k);
        b.entries[0] = f0;
        b.entries[1] = f1;
        let m = crate::slr1::decode(&b.serialize(&offsets())).unwrap();
        let ranges = crate::lower::table_read_ranges(&m);
        let got = ranges.iter().find(|r| r.0 == k).map(|r| r.1);
        let want = (!other).then_some((0, (p_len - 1) as i64));
        assert_eq!(got, want, "other={other}");
    }
}

/// Where `table_gather` writes the index `k` that its loop gathers with.
#[derive(Clone, Copy, Debug, PartialEq)]
enum IndexAt {
    /// Each trip reads `k = t[iv]` before the gather, in the loop body.
    PerTrip,
    /// `k = t[0]` before the loop, then `alias` (if any) overwrites the slot
    /// of `k` through another value.
    Hoisted,
    /// As `Hoisted`, but the other value is a vector of three whose middle
    /// element is the slot of `k`.
    HoistedWide,
    /// `alias` writes the slot of `k`, then an IF arm that does not run
    /// writes `k = t[0]`: the table read does not dominate the loop.
    IfArm,
    /// `alias` writes the slot of `k`, then an outer loop runs the gathering
    /// loop and writes `k = t[0]` after it, for its next trip.
    AfterLoop,
}

const TG_P_LEN: usize = 40;

/// `for iv in 0..=hi: target += log(p[k])`, with p the first TG_P_LEN data
/// values and the indices `entries` a Const table (`from_table`) or the data
/// after p. `hi` is a Const, or with `dyn_hi` the data value after the
/// entries. Returns the builder, `k`, and the SLR1 bytes.
fn table_gather(
    entries: &[f64],
    from_table: bool,
    law: u8,
    at: IndexAt,
    alias: Option<f64>,
    dyn_hi: bool,
) -> (Builder, u32, Vec<u8>) {
    let at_kind = at;
    let at_wide = |a: IndexAt| a == IndexAt::HoistedWide;
    let mut b = Builder::new();
    let fwd = b.begin_function();
    let p = b.arg(TG_P_LEN as i32, 0);
    let t = if from_table {
        b.konst_vec(entries)
    } else {
        b.arg(entries.len() as i32, TG_P_LEN as u32)
    };
    let lo = b.konst(0.0);
    let zero = b.konst(0.0);
    let hi = if dyn_hi {
        let h = b.arg(1, (TG_P_LEN + entries.len()) as u32);
        b.extract(h, zero)
    } else {
        b.konst((entries.len() - 1) as f64)
    };
    // The scalars around `k` give a wide alias room on both sides.
    b.scalar();
    let k = b.scalar();
    b.scalar();
    let write_alias = |b: &mut Builder| {
        let Some(x) = alias else {
            return;
        };
        let at = b.pool.len() as u32;
        let a = if at_wide(at_kind) {
            let off = b.types[k as usize].2;
            b.types.push((1, 3, off - 1));
            b.pool.extend_from_slice(&[1.0, x, 2.0]);
            (b.types.len() - 1) as u32
        } else {
            b.pool.push(x);
            b.same_slots(k)
        };
        b.emit(op::CONST, 0, 0, &[], &[a], 0, 0, at);
    };
    let gather_loop = |b: &mut Builder| {
        b.for_loop(lo, hi, &[], |b, iv, _| {
            if at == IndexAt::PerTrip {
                b.emit(op::EXTRACT, 0, 0, &[t, iv], &[k], 0, 0, 0);
            }
            let pi = b.extract(p, k);
            let l = b.unary(un::LOG, pi);
            b.target_add(l);
            vec![]
        });
        let loop_oi = b.ops.len() - 1;
        assert_eq!(b.ops[loop_oi].kind, op::FOR);
        b.ops[loop_oi].law |= law;
    };
    match at {
        IndexAt::PerTrip => gather_loop(&mut b),
        IndexAt::Hoisted | IndexAt::HoistedWide => {
            b.emit(op::EXTRACT, 0, 0, &[t, zero], &[k], 0, 0, 0);
            write_alias(&mut b);
            gather_loop(&mut b);
        }
        IndexAt::IfArm => {
            write_alias(&mut b);
            let never = b.konst(0.0);
            b.if_else(
                never,
                0,
                |b| {
                    b.emit(op::EXTRACT, 0, 0, &[t, zero], &[k], 0, 0, 0);
                    vec![]
                },
                |_| vec![],
            );
            gather_loop(&mut b);
        }
        IndexAt::AfterLoop => {
            write_alias(&mut b);
            let one = b.konst(1.0);
            b.for_loop(lo, one, &[], |b, _, _| {
                gather_loop(b);
                b.emit(op::EXTRACT, 0, 0, &[t, zero], &[k], 0, 0, 0);
                vec![]
            });
        }
    }
    b.entries[0] = fwd;
    let slr = b.serialize(&offsets());
    (b, k, slr)
}

/// Runs `table_gather` with the indices in a Const table and in data, at
/// opt levels 0 and 2, and checks that both give the same status, target
/// and errors. Returns the status and whether the range that
/// `SlotFacts::table_reads` has for `k` fits p, so that the gather may skip
/// its checks where nothing else rules that out.
fn table_gather_matches_data(
    entries: &[f64],
    law: u8,
    at: IndexAt,
    alias: Option<f64>,
    hi: Option<f64>,
) -> (i32, bool) {
    let (bt, k, slr_t) = table_gather(entries, true, law, at, alias, hi.is_some());
    let (ba, _, slr_a) = table_gather(entries, false, law, at, alias, hi.is_some());
    let mt = crate::slr1::decode(&slr_t).unwrap();
    let fact = crate::lower::table_read_ranges(&mt)
        .iter()
        .any(|&(v, (lo, hi))| v == k && lo >= 0 && hi < TG_P_LEN as i64);
    // Only a table read in each trip of the block itself lets the gather
    // skip its checks.
    let skipped = crate::lower::unchecked_simd_gathers(&mt, bt.entries[0]);
    let block = law & crate::slr1_gen::FOR_BLOCK != 0;
    let want = usize::from(at == IndexAt::PerTrip && block && fact);
    assert_eq!(
        skipped, want,
        "law={law} at={at:?} alias={alias:?} hi={hi:?}"
    );
    // A block law must give a SIMD block, so that a check that it keeps is
    // a check of the block and not of a scalar fallback; law 0 gives none.
    let clif = crate::lower::function_clif(&mt, bt.entries[0], 2).unwrap();
    assert_eq!(
        clif.contains("f64x2"),
        block,
        "law={law} at={at:?} alias={alias:?} hi={hi:?}: f64x2 only in a block"
    );
    let p: Vec<f64> = (0..TG_P_LEN).map(|i| 0.5 + 0.01 * i as f64).collect();
    let data = [p, entries.to_vec(), hi.into_iter().collect()].concat();
    let table = callouts();
    let what = format!("law={law} at={at:?} alias={alias:?} hi={hi:?}");
    let mut status = None;
    for level in [0, 2] {
        let (jt, ja) = (jit(&slr_t, level), jit(&slr_a, level));
        let mut tt = TestFrame::new(&bt, 0, data.clone(), &table);
        let mut ta = TestFrame::new(&ba, 0, data.clone(), &table);
        let (rt, ra) = (tt.run(&jt, 0), ta.run(&ja, 0));
        assert_eq!(rt, ra, "{what} level={level}");
        assert_eq!(tt.f.lp.to_bits(), ta.f.lp.to_bits(), "{what} level={level}");
        assert_eq!(tt.errors, ta.errors, "{what} level={level}");
        assert!(status.is_none_or(|s| s == rt), "{what} level={level}");
        status = Some(rt);
    }
    (status.unwrap(), fact)
}

/// Out-of-range and non-integer index values: negative, NaN, infinite,
/// very large, one past the end and fractional.
const TG_BAD: [f64; 9] = [
    -1.0,
    f64::NAN,
    f64::INFINITY,
    f64::NEG_INFINITY,
    1e300,
    9007199254740992.0,
    -9007199254740992.0,
    TG_P_LEN as f64,
    2.5,
];

/// A table whose every entry fits p.
fn tg_fits(n: usize) -> Vec<f64> {
    (0..n).map(|k| ((k * 7) % TG_P_LEN) as f64).collect()
}

/// A SIMD gather reads a loop-invariant index from its frame slot. SLR1
/// lets the slots of different values overlap, so a write through another
/// value (a scalar in the same slot, or a longer vector that covers it) can
/// put any number there after the table read. The gather must keep its
/// checks although `table_reads` has a range for the index; so must the
/// scalar lowering (law 0), whose integer shadow of the index belongs to
/// the slot.
#[test]
fn table_read_index_overwritten_through_an_alias_keeps_checks() {
    use crate::slr1_gen::{FOR_BLOCK, FOR_CHUNK_REDUCE};
    let fits = tg_fits(70);
    for law in [FOR_BLOCK | FOR_CHUNK_REDUCE, FOR_BLOCK, 0] {
        for at in [IndexAt::Hoisted, IndexAt::HoistedWide] {
            for bad in TG_BAD {
                let (rc, fact) = table_gather_matches_data(&fits, law, at, Some(bad), None);
                assert!(
                    fact,
                    "law={law} at={at:?} bad={bad}: the test needs the fact"
                );
                assert_ne!(rc, 0, "law={law} at={at:?} bad={bad}");
            }
            // A good value written through the alias reads like the table did.
            let (rc, _) = table_gather_matches_data(&fits, law, at, Some(3.0), None);
            assert_eq!(rc, 0, "law={law} at={at:?}");
        }
    }
}

/// A table read that does not dominate the gather (in an IF arm that does
/// not run, or after the gathering loop in an outer loop, for its next
/// trip) leaves whatever an alias wrote in the slot. The gather keeps its
/// checks.
#[test]
fn table_read_that_does_not_dominate_the_gather_keeps_checks() {
    use crate::slr1_gen::{FOR_BLOCK, FOR_CHUNK_REDUCE};
    let fits = tg_fits(70);
    for law in [FOR_BLOCK | FOR_CHUNK_REDUCE, FOR_BLOCK, 0] {
        for at in [IndexAt::IfArm, IndexAt::AfterLoop] {
            for bad in TG_BAD {
                let (rc, fact) = table_gather_matches_data(&fits, law, at, Some(bad), None);
                assert!(
                    fact,
                    "law={law} at={at:?} bad={bad}: the test needs the fact"
                );
                assert_ne!(rc, 0, "law={law} at={at:?} bad={bad}");
            }
        }
    }
}

/// A table with a negative, NaN, infinite, very large or fractional entry
/// gets no range that fits p, so every gather through it keeps its checks
/// and fails like the same loop that reads its indices from data.
#[test]
fn table_with_a_bad_entry_keeps_checks() {
    use crate::slr1_gen::{FOR_BLOCK, FOR_CHUNK_REDUCE};
    for law in [FOR_BLOCK | FOR_CHUNK_REDUCE, FOR_BLOCK, 0] {
        for bad in TG_BAD {
            for at_entry in [0usize, 5, 63, 64, 69] {
                let mut entries = tg_fits(70);
                entries[at_entry] = bad;
                let (rc, fact) =
                    table_gather_matches_data(&entries, law, IndexAt::PerTrip, None, None);
                assert!(!fact, "law={law} bad={bad} at={at_entry}");
                assert_ne!(rc, 0, "law={law} bad={bad} at={at_entry}");
            }
        }
    }
}

/// A trip count from data that is less than the table (and less than the
/// 64 lanes of a block tile) runs only the live trips. The tile lanes past
/// them are never gathered, and table entries past them are never read.
#[test]
fn table_read_indices_with_a_dynamic_trip_count() {
    use crate::slr1_gen::{FOR_BLOCK, FOR_CHUNK_REDUCE};
    let n_tab = 70usize;
    let fits = tg_fits(n_tab);
    for law in [FOR_BLOCK | FOR_CHUNK_REDUCE, FOR_BLOCK, 0] {
        for trips in [1usize, 3, 4, 7, 17, 63, 64, 65, 67, 70] {
            let hi = Some((trips - 1) as f64);
            let (rc, fact) = table_gather_matches_data(&fits, law, IndexAt::PerTrip, None, hi);
            assert!(fact, "law={law} trips={trips}");
            assert_eq!(rc, 0, "law={law} trips={trips}");
            // A bad entry past the live trips is never read, but the range
            // no longer fits, so the gathers that do run keep their checks.
            if trips < n_tab {
                let mut tail = fits.clone();
                tail[trips..].fill(TG_P_LEN as f64);
                let (rc, fact) = table_gather_matches_data(&tail, law, IndexAt::PerTrip, None, hi);
                assert!(!fact, "law={law} trips={trips}");
                assert_eq!(rc, 0, "law={law} trips={trips}");
            }
            // More trips than the table: the failed read of the table stops
            // the loop before an unchecked gather uses its result.
            if trips > 1 {
                let short = tg_fits(trips - 1);
                let (rc, _) = table_gather_matches_data(&short, law, IndexAt::PerTrip, None, hi);
                assert_ne!(rc, 0, "law={law} trips={trips}");
            }
        }
    }
}

/// A value whose slot lies inside the slots of the Const table `t` can
/// change an element of `t` after its Const op: SLR1 lets the slots of
/// different values overlap. `fixed_values` then leaves `t` out of
/// `SlotFacts::consts`, so the loop reads `t` from its frame slots, gets no
/// range for `k = t[iv]`, and every gather by `k` keeps its checks.
#[test]
fn alias_over_table() {
    use crate::slr1_gen::{FOR_BLOCK, FOR_CHUNK_REDUCE};
    let fits = tg_fits(70);
    // `alias`: the element of `t` to overwrite and the value to put there.
    let build = |from_table: bool, law: u8, alias: Option<(i64, f64)>| {
        let mut b = Builder::new();
        let fwd = b.begin_function();
        let p = b.arg(TG_P_LEN as i32, 0);
        let t = if from_table {
            b.konst_vec(&fits)
        } else {
            b.arg(fits.len() as i32, TG_P_LEN as u32)
        };
        if let Some((at, x)) = alias {
            let off = b.types[t as usize].2 + at;
            b.types.push((0, 1, off));
            let a = (b.types.len() - 1) as u32;
            let pool_at = b.pool.len() as u32;
            b.pool.push(x);
            b.emit(op::CONST, 0, 0, &[], &[a], 0, 0, pool_at);
        }
        let lo = b.konst(0.0);
        let hi = b.konst((fits.len() - 1) as f64);
        let mut k_v = 0;
        b.for_loop(lo, hi, &[], |b, iv, _| {
            let k = b.extract(t, iv);
            k_v = k;
            let pi = b.extract(p, k);
            let l = b.unary(un::LOG, pi);
            b.target_add(l);
            vec![]
        });
        let loop_oi = b.ops.len() - 1;
        assert_eq!(b.ops[loop_oi].kind, op::FOR);
        b.ops[loop_oi].law |= law;
        b.entries[0] = fwd;
        let slr = b.serialize(&offsets());
        (b, fwd, k_v, slr)
    };
    let p: Vec<f64> = (0..TG_P_LEN).map(|i| 0.5 + 0.01 * i as f64).collect();
    let data = [p, fits.clone()].concat();
    let table = callouts();
    for law in [FOR_BLOCK | FOR_CHUNK_REDUCE, FOR_BLOCK, 0] {
        let mut cases = vec![None, Some((5, 3.0))];
        for at in [0, 5, 63, 64, 69] {
            cases.extend(TG_BAD.iter().map(|&x| Some((at, x))));
        }
        for alias in cases {
            let what = format!("law={law} alias={alias:?}");
            let (bt, ft, k, slr_t) = build(true, law, alias);
            let (ba, _, _, slr_a) = build(false, law, alias);
            let mt = crate::slr1::decode(&slr_t).unwrap();
            let fact = crate::lower::table_read_ranges(&mt)
                .iter()
                .any(|&(v, _)| v == k);
            assert_eq!(fact, alias.is_none(), "{what}");
            if law & FOR_BLOCK != 0 {
                let (nt, simd) = unchecked_simd_gathers(&slr_t, ft);
                assert!(simd, "{what}: the loop must run as a block");
                assert_eq!(nt, usize::from(alias.is_none()), "{what}");
            }
            let good = alias.is_none_or(|(_, x)| fits.contains(&x));
            for level in [0, 2] {
                let (jt, ja) = (jit(&slr_t, level), jit(&slr_a, level));
                let mut tt = TestFrame::new(&bt, 0, data.clone(), &table);
                let mut ta = TestFrame::new(&ba, 0, data.clone(), &table);
                let (rt, ra) = (tt.run(&jt, 0), ta.run(&ja, 0));
                assert_eq!(rt, ra, "{what} level={level}");
                assert_eq!(rt == 0, good, "{what} level={level}");
                assert_eq!(tt.f.lp.to_bits(), ta.f.lp.to_bits(), "{what} level={level}");
                assert_eq!(tt.errors, ta.errors, "{what} level={level}");
            }
        }
    }
}

/// The gathers in the SIMD blocks of function `f` of `slr` that skip their
/// index checks at opt level 2, and whether a loop ran as a SIMD block (its
/// two-lane vectors).
fn unchecked_simd_gathers(slr: &[u8], f: u32) -> (usize, bool) {
    let m = crate::slr1::decode(slr).unwrap();
    let clif = crate::lower::function_clif(&m, f, 2).unwrap();
    (
        crate::lower::unchecked_simd_gathers(&m, f),
        clif.contains("f64x2"),
    )
}

/// In a SIMD block, a gather skips its checks only when a table read
/// earlier in the same block wrote its index, and nothing else in the body
/// writes it. A gather that comes before the table read in the body reads
/// the index of the trip before (or of the read before the loop), and a
/// second writer may leave another value in the tile; both keep their
/// checks. (The scalar lowering of the trips after the last block may still
/// skip them: its integer shadow of the index follows each write.)
#[test]
fn table_read_after_the_gather_or_written_twice_keeps_checks() {
    use crate::slr1_gen::{FOR_BLOCK, FOR_CHUNK_REDUCE};
    let fits = tg_fits(70);
    let build = |from_table: bool, shape: u8| {
        let mut b = Builder::new();
        let fwd = b.begin_function();
        let p = b.arg(TG_P_LEN as i32, 0);
        let t = if from_table {
            b.konst_vec(&fits)
        } else {
            b.arg(fits.len() as i32, TG_P_LEN as u32)
        };
        let lo = b.konst(0.0);
        let zero = b.konst(0.0);
        let hi = b.konst((fits.len() - 1) as f64);
        let k = b.scalar();
        b.emit(op::EXTRACT, 0, 0, &[t, zero], &[k], 0, 0, 0);
        b.for_loop(lo, hi, &[], |b, iv, _| {
            if shape != 1 {
                b.emit(op::EXTRACT, 0, 0, &[t, iv], &[k], 0, 0, 0);
            }
            let pi = b.extract(p, k);
            if shape != 0 {
                b.emit(op::EXTRACT, 0, 0, &[t, iv], &[k], 0, 0, 0);
            }
            let l = b.unary(un::LOG, pi);
            b.target_add(l);
            vec![]
        });
        let loop_oi = b.ops.len() - 1;
        b.ops[loop_oi].law |= FOR_BLOCK | FOR_CHUNK_REDUCE;
        b.entries[0] = fwd;
        (fwd, b.serialize(&offsets()))
    };
    // 0: the table read comes first (the checks go); 1: after the gather;
    // 2: before and after it.
    for shape in [0u8, 1, 2] {
        let (ft, slr_t) = build(true, shape);
        let (fa, slr_a) = build(false, shape);
        let (nt, simd_t) = unchecked_simd_gathers(&slr_t, ft);
        let (na, simd_a) = unchecked_simd_gathers(&slr_a, fa);
        assert!(
            simd_t && simd_a,
            "shape={shape}: the loop must run as a block"
        );
        assert_eq!(na, 0, "shape={shape}: the data form skipped a check");
        assert_eq!(nt, usize::from(shape == 0), "shape={shape}");
    }
}

/// A gather base whose live extent is less than its capacity: a kernel site
/// with dynamic lengths fills 5 of the 8 elements of its result y. An
/// Extract checks its index against the capacity, as the interpreter does,
/// so table entries in [5, 8) pass the checks, and the gather that skips
/// them reads the same elements as the gather that keeps them.
#[test]
fn table_read_indices_into_a_base_with_a_dynamic_extent() {
    use crate::slr1_gen::{FOR_BLOCK, FOR_CHUNK_REDUCE};
    let entries: Vec<f64> = (0..70).map(|i| (5 + i % 3) as f64).collect();
    let build = |from_table: bool, law: u8| {
        let mut b = Builder::new();
        b.sites = vec![SiteRec {
            dyn_lengths: 0b101,
            dyn_extent_in: 1,
            dyn_capacity: 8,
            ..Default::default()
        }];
        let fwd = b.begin_function();
        let v = b.arg(8, 0);
        let n = b.konst(5.0);
        let y = b.vec(8);
        b.emit(op::CALL_KERNEL, 0, 0, &[v, n], &[y], 0, 0, 0);
        let t = if from_table {
            b.konst_vec(&entries)
        } else {
            b.arg(entries.len() as i32, 8)
        };
        let lo = b.konst(0.0);
        let hi = b.konst((entries.len() - 1) as f64);
        b.for_loop(lo, hi, &[], |b, iv, _| {
            let k = b.extract(t, iv);
            let yk = b.extract(y, k);
            b.target_add(yk);
            vec![]
        });
        let loop_oi = b.ops.len() - 1;
        b.ops[loop_oi].law |= law;
        b.entries[0] = fwd;
        let slr = b.serialize(&offsets());
        (b, fwd, slr)
    };
    let data: Vec<f64> = (0..8)
        .map(|k| 1.0 + k as f64)
        .chain(entries.iter().copied())
        .collect();
    let table = callouts();
    for law in [FOR_BLOCK | FOR_CHUNK_REDUCE, FOR_BLOCK, 0] {
        let (bt, ft, slr_t) = build(true, law);
        let (ba, fa, slr_a) = build(false, law);
        if law != 0 {
            let (nt, simd) = unchecked_simd_gathers(&slr_t, ft);
            let (na, _) = unchecked_simd_gathers(&slr_a, fa);
            assert!(simd, "law={law}: the loop must run as a block");
            assert_eq!((nt, na), (1, 0), "law={law}");
        }
        for level in [0, 2] {
            let (jt, ja) = (jit(&slr_t, level), jit(&slr_a, level));
            let mut tt = TestFrame::new(&bt, 0, data.clone(), &table);
            let mut ta = TestFrame::new(&ba, 0, data.clone(), &table);
            let (rt, ra) = (tt.run(&jt, 0), ta.run(&ja, 0));
            assert_eq!(rt, 0, "law={law} level={level}");
            assert_eq!(rt, ra, "law={law} level={level}");
            assert_eq!(
                tt.f.lp.to_bits(),
                ta.f.lp.to_bits(),
                "law={law} level={level}"
            );
            assert_eq!(tt.errors, ta.errors, "law={law} level={level}");
        }
    }
}

/// A checked callout branches to a cold block of its own when it fails,
/// never straight to the shared failure exit. That exit stores the tape
/// cursors, so a branch to it would carry them as block arguments, and
/// every checked call on the hot path would get a split edge with copies.
/// In a loop with many checks, those copies raised register pressure on
/// x86_64 until the tape pointers were spilled and reloaded on every push.
#[test]
fn failing_checks_pass_no_arguments_from_hot_code() {
    let xs = [0.5, -1.25, 2.0, 3.5];
    let mut b = Builder::new();
    b.messages = vec![b"m".to_vec()];
    let fwd = b.begin_function();
    let x = b.arg(xs.len() as i32, 0);
    let lo = b.konst(0.0);
    let hi = b.konst((xs.len() - 1) as f64);
    b.for_loop(lo, hi, &[], |b, iv, _| {
        let xi = b.extract(x, iv);
        b.push(xi);
        b.emit(op::PRINT, 0, 0, &[xi], &[], 0, 0, 0);
        b.push(xi);
        vec![]
    });
    b.target_add(lo);
    b.entries[0] = fwd;
    let m = crate::slr1::decode(&b.serialize(&offsets())).unwrap();
    let clif = crate::lower::function_clif(&m, fwd, 2).unwrap();
    let cold: std::collections::HashSet<&str> = clif
        .lines()
        .filter(|l| l.ends_with(" cold:"))
        .filter_map(|l| l.split(['(', ' ']).next())
        .collect();
    assert!(!cold.is_empty(), "no cold block:\n{clif}");
    for l in clif.lines().filter(|l| l.trim_start().starts_with("brif ")) {
        for target in l.split(", ").skip(1) {
            let (name, args) = target.split_once('(').unwrap_or((target, ")"));
            assert!(
                !cold.contains(name) || args.starts_with(')'),
                "a branch passes arguments to cold block {name}: {l}\n{clif}"
            );
        }
    }
    let (rc, t) = run_once(&b, &xs, &|_| {});
    assert_eq!(rc, 0);
    let want: Vec<String> = xs
        .iter()
        .map(|x| format!("message kind=0 id=0 [{x:?}]"))
        .collect();
    assert_eq!(t.errors, want);
}

// ---- AVX block kernels (x86_simd, lower/avx_block.rs) -----------------------

/// Compiles at opt level 2 with AVX block kernels on or off. Returns the JIT
/// and the number of distinct kernels in the code.
fn jit_avx(slr: &[u8], on: bool) -> (Jit, usize) {
    let opt = Options {
        abi_version: ABI_VERSION,
        flags: crate::FLAG_VERIFY_IR,
        opt_level: 2,
        reserved: 0,
    };
    let m = crate::slr1::decode(slr).expect("decode");
    let compiled = crate::lower::compile_with_avx(&m, &opt, on).expect("compile");
    let kernels = compiled
        .symbols
        .iter()
        .filter(|s| s.2.starts_with("avx_block_"))
        .count();
    let mut code = crate::empty_code();
    code.code = compiled.code.as_ptr() as *mut u8;
    code.code_len = compiled.code.len();
    code.n_entries = compiled.entry_offset.len() as u32;
    code.entry_offset = compiled.entry_offset;
    let mut exec = std::ptr::null_mut();
    let rc = unsafe { crate::stanli_jit_exec_install(&code, &mut exec, std::ptr::null_mut(), 0) };
    assert_eq!(rc, 0, "install");
    (Jit { exec }, kernels)
}

/// Runs entry 0 of `b` with AVX kernels on and off on the same data and
/// requires the same status and the same bits everywhere. Returns the number
/// of kernels in the AVX build (0 on hosts without AVX2 and FMA, and for
/// loops that lower without block code).
fn avx_same(b: &Builder, n_adj: i64, data: &[f64], what: &str) -> usize {
    let (k_on, _table, t_off, t_on) = avx_runs(b, n_adj, data, what);
    assert_eq!(t_off.state(), t_on.state(), "{what}: frame");
    assert_eq!(
        t_off.f.lp_comp.to_bits(),
        t_on.f.lp_comp.to_bits(),
        "{what}: lp_comp"
    );
    k_on
}

/// The number of kernels in the AVX build, the callout table that the
/// frames point at, and the frames run with AVX off and on.
type AvxRuns = (usize, Vec<usize>, Box<TestFrame>, Box<TestFrame>);

/// Runs entry 0 of `b` with AVX kernels off and on and checks the status.
fn avx_runs(b: &Builder, n_adj: i64, data: &[f64], what: &str) -> AvxRuns {
    let slr = b.serialize(&offsets());
    let table = callouts();
    let (j_off, k_off) = jit_avx(&slr, false);
    let (j_on, k_on) = jit_avx(&slr, true);
    assert_eq!(k_off, 0, "{what}: kernels with AVX off");
    let mut t_off = TestFrame::new(b, n_adj, data.to_vec(), &table);
    let mut t_on = TestFrame::new(b, n_adj, data.to_vec(), &table);
    let rc_off = t_off.run(&j_off, 0);
    let rc_on = t_on.run(&j_on, 0);
    assert_eq!(rc_off, rc_on, "{what}: status");
    if !crate::x86_simd::host_supports() {
        assert_eq!(k_on, 0, "{what}: AVX kernels on a host without AVX2");
    }
    (k_on, table, t_off, t_on)
}

/// On a host with AVX2 and FMA, a test's cases must have run some kernels.
fn assert_some_kernels(n: usize) {
    if crate::x86_simd::host_supports() {
        assert!(n > 0, "no AVX kernel was emitted");
    }
}

/// Data for `n` lanes: smooth values, or ones with signed zeros,
/// infinities, a NaN and subnormals mixed in.
fn avx_data(n: usize, special: bool) -> Vec<f64> {
    (0..n)
        .map(|k| {
            let x = 0.75 + 0.031 * (k as f64) - 0.002 * ((k * k) % 17) as f64;
            if !special {
                return x;
            }
            match k % 23 {
                3 => -0.0,
                5 => 0.0,
                7 => f64::INFINITY,
                11 => f64::NEG_INFINITY,
                13 => f64::NAN,
                17 => 4.9e-324,
                19 => -x,
                _ => x,
            }
        })
        .collect()
}

/// A body that uses every lane op of the kernels: compares, selects,
/// masks, square roots, divisions, contracted multiply-adds, the lane
/// index and outer scalars, summed into the target. With `tile` a callout
/// splits it into fused runs over stack tiles; without, it runs in
/// registers with reduction accumulators.
#[test]
fn avx_block_forward_matches_f64x2() {
    use crate::slr1_gen::K_COMPENSATED;
    use crate::slr1_gen::{ternary, FMA_CONTRACTED, FMA_NEG_ADDEND, FOR_BLOCK, FOR_CHUNK_REDUCE};
    let mut kernels = 0;
    for tile in [false, true] {
        for comp in [false, true] {
            for special in [false, true] {
                for n in [64usize, 68, 70, 127, 128, 130, 256, 300] {
                    let mut b = Builder::default();
                    let fwd = b.begin_function();
                    let x = b.arg(n as i32, 0);
                    let y = b.arg(n as i32, n as u32);
                    let s = b.arg(1, 2 * n as u32);
                    let lo = b.konst(0.0);
                    let hi = b.konst((n - 1) as f64);
                    let half = b.konst(0.5);
                    let k3 = b.konst(3.0);
                    let from = b.ops.len();
                    b.for_loop(lo, hi, &[], |b, iv, _| {
                        let xi = b.extract(x, iv);
                        let yi = b.extract(y, iv);
                        let s0 = b.extract(s, lo);
                        let d = b.binary(B_SUB, xi, yi);
                        let q = b.binary(bin::DIV, d, s0);
                        let q2 = b.unary(un::SQUARE, q);
                        let ax = b.unary(un::FABS, xi);
                        let r = b.unary(un::SQRT, ax);
                        let lt = b.cmp(cmp::LT, xi, yi);
                        let ge = b.cmp(cmp::GE, r, half);
                        let both = b.binary(bin::AND, lt, ge);
                        let either = b.binary(bin::OR, lt, ge);
                        let nb = b.unary(un::NOT, both);
                        let sel = b.select(both, q2, r);
                        let sel2 = b.select(nb, sel, d);
                        let ne = b.cmp(cmp::NE, xi, yi);
                        let eq = b.cmp(cmp::EQ, xi, yi);
                        let le = b.cmp(cmp::LE, xi, k3);
                        let gt = b.cmp(C_GT, yi, k3);
                        let m1 = b.binary(B_ADD, ne, eq);
                        let m2 = b.binary(B_MUL, le, gt);
                        let m3 = b.binary(B_ADD, m1, m2);
                        let m4 = b.binary(B_ADD, m3, either);
                        let inv = b.unary(U_INV, yi);
                        let ng = b.unary(U_NEG, inv);
                        let ivh = b.binary(B_MUL, iv, half);
                        let fm = b.scalar();
                        b.emit(
                            op::TERNARY,
                            ternary::FMA,
                            0,
                            &[ivh, inv, sel2],
                            &[fm],
                            0,
                            0,
                            FMA_CONTRACTED | FMA_NEG_ADDEND,
                        );
                        let t1 = b.binary(B_ADD, fm, ng);
                        let t2 = b.binary(B_ADD, t1, m4);
                        let t3 = if tile {
                            let l = b.unary(un::LOG, ax);
                            let lh = b.binary(B_MUL, l, half);
                            b.binary(B_ADD, t2, lh)
                        } else {
                            t2
                        };
                        let oi = b.ops.len();
                        b.target_add(t3);
                        if comp {
                            b.ops[oi].flags |= K_COMPENSATED;
                        }
                        vec![]
                    });
                    for oi in from..b.ops.len() {
                        if b.ops[oi].kind == op::FOR {
                            b.ops[oi].law |= FOR_BLOCK | FOR_CHUNK_REDUCE;
                        }
                    }
                    b.entries[0] = fwd;
                    let mut data = avx_data(n, special);
                    data.extend(avx_data(n, false).iter().map(|v| 1.5 - v));
                    data.push(0.375);
                    let what = format!("tile={tile} comp={comp} special={special} n={n}");
                    kernels += avx_same(&b, 0, &data, &what);
                }
            }
        }
    }
    assert_some_kernels(kernels);
}

/// Adjoint accumulation in block bodies: a compensated shadow write into
/// an outer cell, contiguous `ADJ_ACCUM::INDEX` adds into two arrays, and
/// a body-local cell, in registers and over tiles.
#[test]
fn avx_block_adjoints_match_f64x2() {
    use crate::slr1_gen::{FOR_BLOCK, FOR_CHUNK_REDUCE, K_COMPENSATED};
    let mut kernels = 0;
    for tile in [false, true] {
        for n in [64usize, 68, 100, 128, 192] {
            let la = n;
            let mut b = Builder::default();
            let fwd = b.begin_function();
            let x = b.arg(n as i32, 0);
            let a_vec = b.arg(la as i32, n as u32);
            let b_vec = b.arg(la as i32, (n + la) as u32);
            let s_dst = b.arg(1, (n + 2 * la) as u32);
            let one = b.konst(1.0);
            let lo = b.konst(0.0);
            let hi = b.konst((n - 1) as f64);
            let from = b.ops.len();
            b.for_loop(lo, hi, &[], |b, iv, _| {
                let xi = b.extract(x, iv);
                let g = if tile {
                    let l = b.unary(un::LOG, xi);
                    b.binary(B_ADD, l, one)
                } else {
                    b.binary(B_ADD, xi, one)
                };
                let sq = b.unary(un::SQUARE, g);
                let oi = b.ops.len();
                b.emit(op::ADJ_ACCUM, adj::WHOLE, 0, &[s_dst, sq], &[], 0, 0, 0);
                b.ops[oi].flags |= K_COMPENSATED;
                b.emit(op::ADJ_ACCUM, A_INDEX, 0, &[a_vec, g, iv], &[], 0, 0, 0);
                let h = b.binary(bin::DIV, one, g);
                b.emit(op::ADJ_ACCUM, A_INDEX, 0, &[b_vec, h, iv], &[], 0, 0, 0);
                vec![]
            });
            b.cells(fwd, &[a_vec, b_vec, s_dst]);
            {
                let f = &mut b.functions[fwd as usize];
                let s_cell = f.val_to_cell[s_dst as usize];
                let comp_cell = f.cells.len() as u32;
                f.cells.push(f.n_adj);
                f.n_adj += 1;
                f.comp = vec![u32::MAX; f.cells.len()];
                f.comp[s_cell as usize] = comp_cell;
            }
            mark_for_block(&mut b, from);
            for oi in from..b.ops.len() {
                if b.ops[oi].kind == op::FOR {
                    b.ops[oi].law |= FOR_BLOCK | FOR_CHUNK_REDUCE;
                }
            }
            b.entries[0] = fwd;
            let mut data = vec![0.0; n + 2 * la + 1];
            for (k, d) in data[..n].iter_mut().enumerate() {
                *d = 1.1 + 0.07 * (k as f64);
            }
            let n_adj = b.functions[fwd as usize].n_adj;
            kernels += avx_same(&b, n_adj, &data, &format!("tile={tile} n={n}"));
        }
    }
    assert_some_kernels(kernels);
}

/// A block body with no reductions (no `FOR_CHUNK_REDUCE`) runs its whole
/// groups of 4 lanes in a kernel and the rest in `F64X2` pairs and a scalar
/// tail, for static and data-dependent trip counts.
#[test]
fn avx_block_elementwise_matches_f64x2() {
    let mut kernels = 0;
    for from_data in [false, true] {
        for n in [4usize, 5, 6, 7, 8, 10, 13, 63, 64, 70, 130] {
            let mut b = Builder::default();
            let fwd = b.begin_function();
            let x = b.arg(n as i32, 0);
            let a_vec = b.arg(n as i32, n as u32);
            let b_vec = b.arg(n as i32, 2 * n as u32);
            let one = b.konst(1.0);
            let half = b.konst(0.5);
            let lo = b.konst(0.0);
            let hi = if from_data {
                let nb = b.arg(1, 3 * n as u32);
                b.extract(nb, lo)
            } else {
                b.konst((n - 1) as f64)
            };
            let from = b.ops.len();
            b.for_loop(lo, hi, &[], |b, iv, _| {
                let xi = b.extract(x, iv);
                let sq = b.binary(B_MUL, xi, xi);
                let g = b.binary(B_ADD, sq, one);
                let r = b.unary(un::SQRT, g);
                let ivh = b.binary(B_MUL, iv, half);
                let h = b.binary(bin::DIV, ivh, r);
                b.emit(op::ADJ_ACCUM, A_INDEX, 0, &[a_vec, g, iv], &[], 0, 0, 0);
                b.emit(op::ADJ_ACCUM, A_INDEX, 0, &[b_vec, h, iv], &[], 0, 0, 0);
                vec![]
            });
            b.cells(fwd, &[a_vec, b_vec]);
            mark_for_block(&mut b, from);
            b.entries[0] = fwd;
            let mut data = vec![0.0; 3 * n + 1];
            for (k, d) in data[..n].iter_mut().enumerate() {
                *d = -1.3 + 0.11 * (k as f64);
            }
            data[3 * n] = (n - 1) as f64;
            let n_adj = b.functions[fwd as usize].n_adj;
            let what = format!("from_data={from_data} n={n}");
            kernels += avx_same(&b, n_adj, &data, &what);
        }
    }
    assert_some_kernels(kernels);
}

/// A register-fused body with `n_targets` target adds of `x[i] * k`. Each
/// target add takes one reduction accumulator, and past the 13 free vector
/// registers each accumulator takes 64 bytes of the kernel's stack frame.
fn many_target_adds(n: usize, n_targets: usize) -> Builder {
    use crate::slr1_gen::{FOR_BLOCK, FOR_CHUNK_REDUCE};
    let mut b = Builder::default();
    let fwd = b.begin_function();
    let x = b.arg(n as i32, 0);
    let lo = b.konst(0.0);
    let hi = b.konst((n - 1) as f64);
    let ks: Vec<u32> = (0..n_targets).map(|t| b.konst(1.0 + t as f64)).collect();
    let from = b.ops.len();
    b.for_loop(lo, hi, &[], |b, iv, _| {
        let xi = b.extract(x, iv);
        for &k in &ks {
            let y = b.binary(B_MUL, xi, k);
            b.target_add(y);
        }
        vec![]
    });
    for oi in from..b.ops.len() {
        if b.ops[oi].kind == op::FOR {
            b.ops[oi].law |= FOR_BLOCK | FOR_CHUNK_REDUCE;
        }
    }
    b.entries[0] = fwd;
    b
}

/// A body with so many target adds that the kernel's frame would pass
/// `x86_simd::kernel::MAX_FRAME` (one page with no stack probes) keeps the
/// `F64X2` loop: it compiles, runs and gives the same bits, with no kernel.
/// The counts straddle the frame limit: 40 target adds fit, and without the
/// frame guard the planner would still emit kernels for 64 and 100 (it
/// stops on its own somewhere above 100), so only the guard keeps them out.
#[test]
fn avx_block_oversized_frame_falls_back_to_f64x2() {
    let n = 128;
    let data: Vec<f64> = (0..n).map(|k| 0.5 + 0.01 * k as f64).collect();
    let small = avx_same(&many_target_adds(n, 40), 0, &data, "40 target adds");
    assert_some_kernels(small);
    for t in [64, 100] {
        let what = format!("{t} target adds");
        let big = avx_same(&many_target_adds(n, t), 0, &data, &what);
        assert_eq!(big, 0, "{what}: a kernel with a frame past MAX_FRAME");
    }
}

/// `ADJ_ACCUM::INDEX` adds `x[i] + y[i]` and `x[i] * y[i]` into two arrays
/// where `x` and `y` hold NaNs with different payloads (and some lanes where
/// only one side is NaN). x86 returns the first operand's NaN, and Cranelift
/// may commute an add or multiply to fold a load, so the payloads may
/// differ between the paths. Every adjoint must still be NaN on both paths
/// where either is, and every other value must have the same bits.
#[test]
fn avx_block_indexed_adjoint_nans_stay_nan() {
    let nan_a = f64::from_bits(0x7FF8_0000_0000_0A0A);
    let nan_b = f64::from_bits(0xFFF8_0000_0000_0B0B);
    let mut kernels = 0;
    for n in [8usize, 13, 64, 70] {
        let mut b = Builder::default();
        let fwd = b.begin_function();
        let x = b.arg(n as i32, 0);
        let y = b.arg(n as i32, n as u32);
        let a_vec = b.arg(n as i32, 2 * n as u32);
        let m_vec = b.arg(n as i32, 3 * n as u32);
        let lo = b.konst(0.0);
        let hi = b.konst((n - 1) as f64);
        let from = b.ops.len();
        b.for_loop(lo, hi, &[], |b, iv, _| {
            let xi = b.extract(x, iv);
            let yi = b.extract(y, iv);
            let s = b.binary(B_ADD, xi, yi);
            let p = b.binary(B_MUL, yi, xi);
            b.emit(op::ADJ_ACCUM, A_INDEX, 0, &[a_vec, s, iv], &[], 0, 0, 0);
            b.emit(op::ADJ_ACCUM, A_INDEX, 0, &[m_vec, p, iv], &[], 0, 0, 0);
            vec![]
        });
        b.cells(fwd, &[a_vec, m_vec]);
        mark_for_block(&mut b, from);
        b.entries[0] = fwd;
        let mut data = vec![0.0; 4 * n];
        for k in 0..n {
            let (xv, yv) = match k % 4 {
                0 => (nan_a, nan_b),
                1 => (nan_b, nan_a),
                2 => (nan_a, 1.5 + k as f64),
                _ => (0.25 * k as f64, -0.5),
            };
            data[k] = xv;
            data[n + k] = yv;
        }
        let n_adj = b.functions[fwd as usize].n_adj;
        let what = format!("n={n}");
        let (k_on, _table, t_off, t_on) = avx_runs(&b, n_adj, &data, &what);
        kernels += k_on;
        assert_eq!(t_off.adj.len(), t_on.adj.len(), "{what}: adjoints");
        let mut n_nan = 0;
        for (j, (x0, x1)) in t_off.adj.iter().zip(&t_on.adj).enumerate() {
            if x0.is_nan() || x1.is_nan() {
                assert!(
                    x0.is_nan() && x1.is_nan(),
                    "{what}: adjoint {j}: {x0} vs {x1}"
                );
                n_nan += 1;
            } else {
                assert_eq!(x0.to_bits(), x1.to_bits(), "{what}: adjoint {j}");
            }
        }
        // Lanes 0..3 of each group of 4 give NaN in both arrays.
        assert_eq!(n_nan, 2 * (3 * (n / 4) + (n % 4).min(3)), "{what}: NaNs");
        assert_eq!(t_off.vals.len(), t_on.vals.len());
        assert_eq!(t_off.f.lp.to_bits(), t_on.f.lp.to_bits(), "{what}: lp");
    }
    assert_some_kernels(kernels);
}

/// The `fadd` copies (`x + -0.0`, `Lower::split_live_range`) in `clif`.
fn live_range_copies(clif: &str) -> usize {
    fn code(l: &str) -> &str {
        l.split("  ;").next().unwrap().trim()
    }
    let nz: std::collections::HashSet<&str> = clif
        .lines()
        .filter_map(|l| code(l).strip_suffix(" = f64const -0.0"))
        .collect();
    clif.lines()
        .filter_map(|l| code(l).split_once(" = fadd.f64 "))
        .filter(|(_, args)| args.split(", ").nth(1).is_some_and(|v| nz.contains(v)))
        .count()
}

/// A block loop that adds into a promoted outer scalar's adjoint copies
/// the cell for its lane-by-lane flush exactly when its stages make a
/// call outside the cold blocks: a block math callout, or an AVX kernel
/// next to a CheckIndex barrier. The same CheckIndex loop without AVX
/// calls nothing and makes no copies. A register-fused chunk loop makes
/// none either, even when it calls an AVX kernel, because its variables
/// carry the sums across the call anyway. The staged loops sum like the
/// scalar loop, and the chunk loop sums like itself without AVX.
#[test]
fn block_loop_copies_promoted_accumulators_only_around_calls() {
    use crate::slr1_gen::{FOR_BLOCK, FOR_CHUNK_REDUCE};
    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Body {
        Log,
        CheckIndex,
        Plain,
    }
    let n = 64usize;
    let build = |body: Body, block: bool| {
        let mut b = Builder::default();
        let fwd = b.begin_function();
        let x = b.arg(n as i32, 0);
        let a = b.arg(1, n as u32);
        let lo0 = b.konst(0.0);
        let hi0 = b.konst(2.0);
        let lo = b.konst(0.0);
        let hi = b.konst((n - 1) as f64);
        let one = b.konst(1.0);
        let from = b.ops.len();
        b.for_loop(lo0, hi0, &[], |b, _, _| {
            b.for_loop(lo, hi, &[], |b, iv, _| {
                let xi = b.extract(x, iv);
                let v = match body {
                    Body::Log => b.unary(un::LOG, xi),
                    Body::CheckIndex => {
                        let i1 = b.binary(B_ADD, iv, one);
                        let checked = b.scalar();
                        b.emit(op::CHECK_INDEX, 0, 0, &[i1], &[checked], 0, 0, n as u32);
                        b.binary(B_MUL, checked, xi)
                    }
                    Body::Plain => b.binary(B_MUL, xi, xi),
                };
                b.emit(op::ADJ_ACCUM, A_WHOLE, 0, &[a, v], &[], 0, 0, 0);
                vec![]
            });
            vec![]
        });
        // Only the inner loop, which the builder emits first, runs in blocks.
        if block {
            let inner = (from..b.ops.len())
                .find(|&oi| b.ops[oi].kind == op::FOR)
                .unwrap();
            b.ops[inner].law |= FOR_BLOCK;
            if body == Body::Plain {
                b.ops[inner].law |= FOR_CHUNK_REDUCE;
            }
        }
        b.cells(fwd, &[a]);
        b.entries[0] = fwd;
        (b, fwd)
    };
    let table = callouts();
    let data: Vec<f64> = (0..=n).map(|k| 0.5 + 0.03 * k as f64).collect();
    let avx_host = crate::x86_simd::host_supports();
    for (body, avx, want_copies) in [
        (Body::Log, false, true),
        (Body::CheckIndex, false, false),
        (Body::CheckIndex, true, avx_host),
        (Body::Plain, true, false),
    ] {
        let what = format!("{body:?} avx={avx}");
        let (b, fwd) = build(body, true);
        let slr = b.serialize(&offsets());
        let m = crate::slr1::decode(&slr).unwrap();
        let clif = crate::lower::function_clif_with_avx(&m, fwd, 2, avx).unwrap();
        // The staged loops keep their lanes in 512-byte tiles.
        let staged = body != Body::Plain;
        assert_eq!(
            clif.contains("explicit_slot 512"),
            staged,
            "{what}:\n{clif}"
        );
        let copies = live_range_copies(&clif);
        assert_eq!(copies > 0, want_copies, "{what}: {copies} copies:\n{clif}");

        let (j2, kernels) = jit_avx(&slr, avx);
        assert_eq!(kernels > 0, avx && avx_host, "{what}: AVX kernels");
        let scalar = build(body, false).0;
        let (b0, j0) = if staged {
            (&scalar, jit(&scalar.serialize(&offsets()), 0))
        } else {
            (&b, jit_avx(&slr, false).0)
        };
        let n_adj = b.functions[fwd as usize].n_adj;
        let mut t0 = TestFrame::new(b0, n_adj, data.clone(), &table);
        let mut t2 = TestFrame::new(&b, n_adj, data.clone(), &table);
        assert_eq!(t0.run(&j0, 0), 0, "{what}: reference");
        assert_eq!(t2.run(&j2, 0), 0, "{what}: block");
        assert_ne!(t2.adj[0], 0.0, "{what}");
        assert_eq!(t0.adj[0].to_bits(), t2.adj[0].to_bits(), "{what}");
    }
}
