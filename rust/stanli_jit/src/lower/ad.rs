use super::*;

impl<'a, 'b> Lower<'a, 'b> {
    // ---- adjoints ----

    pub(super) fn put_adj(&mut self, ow: bool, m: Mem, i: Ix, x: Value) {
        if ow {
            self.st(m, i, x);
        } else {
            self.acc(m, i, x);
        }
    }

    pub(super) fn put_adj_neg(&mut self, ow: bool, m: Mem, i: Ix, x: Value) {
        if ow {
            let z = self.b.ins().f64const(0.0);
            let nx = self.b.ins().fsub(z, x);
            self.st(m, i, nx);
        } else {
            self.dec(m, i, x);
        }
    }

    pub(super) fn adj_accum(&mut self, oi: u32, o: &Op) -> Result<(), Fail> {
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
                if ld == 1 {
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
                // A broadcast operand's cell takes an addition on every trip
                // (as in `binary_rule`): hold it when no other active cell
                // overlaps it.
                let ext: Vec<i64> = (0..3).map(|k| self.len(self.m.input(o, k))).collect();
                let held: Vec<Mem> = if ow {
                    Vec::new()
                } else {
                    (0..3)
                        .filter_map(|k| {
                            let c = cells[k].filter(|_| [la, lb, lc][k] == 1)?;
                            (0..3)
                                .all(|j| {
                                    j == k
                                        || cells[j].is_none_or(|d| {
                                            (d.sp, d.off) == (c.sp, c.off)
                                                || Self::apart(c, 1, d, ext[j])
                                        })
                                })
                                .then_some(c)
                        })
                        .collect()
                };
                let reads = Self::bcast_reads(&[(am, la), (bm, lb), (cm, lc)], (ym, 0));
                self.each_held(n, &held, &reads, &mut |l, i| {
                    let t = l.ld(sm, i);
                    let (ia, ib) = (bix(la, i), bix(lb, i));
                    if top == TERNARY_LOG_MIX {
                        // Compute pure per-operand deltas through
                        // special_pullback (seeding -0.0 when accumulating so
                        // -0.0 + d == d, or 0.0 on overwrite), then apply each
                        // via put_adj so aliased cells accumulate rather than
                        // overwrite and kCompensated folds each term (ld reads
                        // -0.0 and st calls fold_add).
                        let ic = bix(lc, i);
                        let slot = l.tmp_slot();
                        let init = l.fconst(if ow { 0.0 } else { -0.0 });
                        for k in 0..3 {
                            l.b.ins().stack_store(PTR, init, slot, 8 * k);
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
                                l.put_adj(ow, cl, at, x);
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

    /// The term `t * dy/dx` that a UnaryRule adds to the cell, for the rules
    /// whose scalar form is written here rather than in the runtime. The
    /// block path (block_simd.rs) uses it lane by lane, so the two agree.
    pub(super) fn unary_rule_term(
        &mut self,
        op_: u16,
        t: Value,
        xv: Value,
        yv: Value,
    ) -> Option<Value> {
        Some(match op_ {
            un::EXP => self.b.ins().fmul(t, yv),
            un::LOG => self.b.ins().fdiv(t, xv),
            un::LOG1P => {
                let one = self.fconst(1.0);
                let d = self.b.ins().fadd(one, xv);
                self.b.ins().fdiv(t, d)
            }
            un::LOG1M => {
                let one = self.fconst(1.0);
                let d = self.b.ins().fsub(xv, one);
                self.b.ins().fdiv(t, d)
            }
            un::SIN => {
                let cs = self.call_un(fns::COS, xv);
                self.b.ins().fmul(t, cs)
            }
            un::COS => {
                let s = self.call_un(fns::SIN, xv);
                let ns = self.b.ins().fneg(s);
                self.b.ins().fmul(t, ns)
            }
            un::TAN => {
                let yy = self.b.ins().fmul(yv, yv);
                let one = self.fconst(1.0);
                let d = self.b.ins().fadd(one, yy);
                self.b.ins().fmul(t, d)
            }
            un::SQUARE => {
                let two = self.fconst(2.0);
                let t2 = self.b.ins().fmul(t, two);
                self.b.ins().fmul(t2, xv)
            }
            un::TANH => {
                let ch = self.call_un(fns::COSH, xv);
                let d = self.b.ins().fmul(ch, ch);
                self.b.ins().fdiv(t, d)
            }
            un::SINH => {
                let ch = self.call_un(fns::COSH, xv);
                self.b.ins().fmul(t, ch)
            }
            un::COSH => {
                let sh = self.call_un(fns::SINH, xv);
                self.b.ins().fmul(t, sh)
            }
            un::ATAN => {
                // Match table_pullback(OP_ATAN):
                // std::isfinite(x * x) ? seed / (1.0 + (x * x)) : (seed / x) / x
                let xx = self.b.ins().fmul(xv, xv);
                let dmax = self.fconst(f64::MAX);
                let fin = self.b.ins().fcmp(FloatCC::LessThanOrEqual, xx, dmax);
                let one = self.fconst(1.0);
                let denom = self.b.ins().fadd(one, xx);
                let fin_term = self.b.ins().fdiv(t, denom);
                let tx = self.b.ins().fdiv(t, xv);
                let nonfin_term = self.b.ins().fdiv(tx, xv);
                self.b.ins().select(fin, fin_term, nonfin_term)
            }
            un::LOGIT => {
                let xx = self.b.ins().fmul(xv, xv);
                let d = self.b.ins().fsub(xv, xx);
                self.b.ins().fdiv(t, d)
            }
            un::ERFC => {
                // seed * erfc_slope(x) (optable.hpp), operation for operation:
                // (-2/sqrt(pi)) * exp(-x^2), with the rounding error e of x^2
                // put back as exp(-x^2) * (1 - e) for |x| > 2, and -0.0 where
                // exp(-x^2) underflows.
                let xx = self.b.ins().fmul(xv, xv);
                let nxx = self.b.ins().fneg(xx);
                let ex = self.call_un(fns::EXP, nxx);
                let k = self.fconst(-std::f64::consts::FRAC_2_SQRT_PI);
                let near = self.b.ins().fmul(k, ex);
                let split = self.fconst(134_217_729.0);
                let c = self.b.ins().fmul(split, xv);
                let cx = self.b.ins().fsub(c, xv);
                let xh = self.b.ins().fsub(c, cx);
                let xl = self.b.ins().fsub(xv, xh);
                let hh = self.b.ins().fmul(xh, xh);
                let d = self.b.ins().fsub(hh, xx);
                let two = self.fconst(2.0);
                let txh = self.b.ins().fmul(two, xh);
                let hl = self.b.ins().fmul(txh, xl);
                let d = self.b.ins().fadd(d, hl);
                let ll = self.b.ins().fmul(xl, xl);
                let e = self.b.ins().fadd(d, ll);
                let one = self.fconst(1.0);
                let ome = self.b.ins().fsub(one, e);
                let exe = self.b.ins().fmul(ex, ome);
                let far = self.b.ins().fmul(k, exe);
                let ax = self.b.ins().fabs(xv);
                let two_ = self.fconst(2.0);
                let is_near = self.b.ins().fcmp(FloatCC::LessThanOrEqual, ax, two_);
                let slope = self.b.ins().select(is_near, near, far);
                let zero = self.fconst(0.0);
                let under = self.b.ins().fcmp(FloatCC::Equal, ex, zero);
                let nzero = self.fconst(-0.0);
                let slope = self.b.ins().select(under, nzero, slope);
                self.b.ins().fmul(t, slope)
            }
            _ => return None,
        })
    }

    pub(super) fn unary_rule(&mut self, oi: u32, o: &Op) -> Result<(), Fail> {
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
        if !un::has_pullback(op_) {
            return Ok(());
        }
        // The interpreter's unary_pullback for the rules that are Stan Math
        // functions (digamma, logistic_slope) or graph table
        // rows (Inv, Expm1, Erf, Erfc, Atan, Asin, Acos and Table), whose
        // arithmetic groups differently from the textbook form.
        let via_runtime = un::pullback_via_runtime(op_);
        let n = self.len(seed);
        for v in [dst, x, y] {
            if self.len(v) < n {
                return bad(oi, o, "operand shorter than the seed");
            }
        }
        let c = self.cell(oi, o, dst)?;
        let (xm, ym, sm) = (self.vm(x), self.vm(y), self.vm(seed));
        let ow = (o.flags & OP_FLAG_ADJ_OVERWRITE) != 0;
        // Vectorized block pullback for unary ops with a registered block slope
        // callout on uncompensated `n >= 4` vectors: computes 64 slopes per C++
        // call into stack scratch and accumulates
        // `c[i] = (ow ? 0 : c[i]) + seed[i] * slope[i]` in `F64X2` pairs.
        let block_slope_fid = block_callout::adj_unary_slope_fn_id(op_);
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
                let slope_slot = stack_slot(&mut self.b, 512);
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
                            // As in the scalar path: an overwritten cell
                            // holds 0.0 + term, never -0.0.
                            let out = if ow {
                                let z = l.b.ins().f64const(0.0);
                                let z = l.b.ins().splat(F64X2, z);
                                l.b.ins().fadd(z, d)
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
                            let z = l.fconst(0.0);
                            l.b.ins().fadd(z, d)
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
                un::EXP
                | un::LOG
                | un::LOG1P
                | un::LOG1M
                | un::SIN
                | un::COS
                | un::TAN
                | un::SQUARE
                | un::TANH
                | un::SINH
                | un::COSH
                | un::ATAN
                | un::LOGIT
                | un::ERFC => {
                    let yv = if matches!(op_, un::EXP | un::TAN) {
                        l.ld(ym, i)
                    } else {
                        xv
                    };
                    let v = l.unary_rule_term(op_, t, xv, yv).expect("listed above");
                    // The interpreter overwrites a cell with 0.0 + term, so a
                    // -0.0 term (t = 0 and x = 0 for log1m, for one) stores
                    // +0.0. Storing the term as is would keep its sign.
                    let v = if ow {
                        let z = l.fconst(0.0);
                        l.b.ins().fadd(z, v)
                    } else {
                        v
                    };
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
                _ => {}
            }
            Ok(())
        })
    }

    pub(super) fn binary_rule(&mut self, oi: u32, o: &Op) -> Result<(), Fail> {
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
        if !bin::has_pullback(bop) {
            return Ok(()); // integer and logical ops have no pullback
        }
        let via_runtime = bin::pullback_via_runtime(bop);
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
        // The cells are adjoints and the operands values: apart.
        let reads = Self::bcast_reads(&[(am, la), (bm, lb)], (ym, 0));
        self.each_held(n, &held, &reads, &mut |l, i| {
            let (ia, ib) = (bix(la, i), bix(lb, i));
            let av = l.ld(am, ia);
            let bv = l.ld(bm, ib);
            let t = l.ld(sm, i);
            if via_runtime {
                // Compute pure per-operand deltas through binary_pullback
                // (seeding -0.0 when accumulating so -0.0 + d == d, or 0.0 on
                // overwrite), then apply each via put_adj so aliased cells
                // (e.g. lbeta(x, x)) accumulate rather than overwrite and
                // kCompensated folds each term (ld reads -0.0 and st calls
                // fold_add).
                let slot = l.tmp_slot();
                let init = l.fconst(if ow { 0.0 } else { -0.0 });
                l.b.ins().stack_store(PTR, init, slot, 0);
                l.b.ins().stack_store(PTR, init, slot, 8);
                let adjp = l.b.ins().stack_addr(PTR, slot, 0);
                let yv = l.ld(ym, i);
                let f = l.fn_ptr(fns::BINARY_PULLBACK);
                let k = l.b.ins().iconst(I32, bop as i64);
                let lw = l.b.ins().iconst(I32, law as i64);
                l.b.ins()
                    .call_indirect(l.sigs.binary_pb, f, &[k, lw, av, bv, yv, t, adjp]);
                if let Some(c) = ca {
                    let x = l.b.ins().stack_load(PTR, F64, slot, 0);
                    l.put_adj(ow, c, ia, x);
                }
                if let Some(c) = cb {
                    let x = l.b.ins().stack_load(PTR, F64, slot, 8);
                    l.put_adj(ow, c, ib, x);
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
                bin::MULTIPLY_LOG => {
                    if ca.is_some() {
                        let lb = l.call_un(fns::LOG, bv);
                        let da = l.b.ins().fmul(t, lb);
                        add_a(l, da);
                    }
                    if cb.is_some() {
                        let ta = l.b.ins().fmul(t, av);
                        let db = l.b.ins().fdiv(ta, bv);
                        add_b(l, db);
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
    pub(super) fn pow_rule(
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
            let y_tiny = self.b.ins().fcmp(FloatCC::LessThan, y_abs, dbl_min);
            // As adjoint_rules.hpp's pow_rule: a nonzero t * y that is
            // subnormal also takes t * b * pow(a, b - 1).
            let m_abs = self.b.ins().fabs(m);
            let m_tiny = self.b.ins().fcmp(FloatCC::LessThan, m_abs, dbl_min);
            let t_nz = self.b.ins().fcmp(FloatCC::NotEqual, t, z);
            let m_uf = self.b.ins().band(m_tiny, t_nz);
            let y_sub = self.b.ins().bor(y_tiny, m_uf);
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
            let x_fin = self.b.ins().select(bp_fin, t_bp, tp_b);
            // As adjoint_rules.hpp's pow_rule: when pow(a, b - 1) overflows,
            // b == 0 gives t * b (the partial is 0), and any other b splits
            // the power into two equal factors q and scales t and b by one
            // each: (t * q) * (b * q). Neither product underflows or
            // overflows unless the partial does.
            let p_abs = self.b.ins().fabs(p);
            let p_fin = self.b.ins().fcmp(FloatCC::LessThan, p_abs, inf);
            let fin_blk = self.b.create_block();
            let ovf_blk = self.b.create_block();
            self.b.ins().brif(p_fin, fin_blk, &[], ovf_blk, &[]);

            self.b.switch_to_block(fin_blk);
            self.put_adj(ow, c, ia, x_fin);
            self.b.ins().jump(ca_done, &[]);

            self.b.switch_to_block(ovf_blk);
            let half = self.fconst(0.5);
            let hb = self.b.ins().fmul(half, bm1);
            let q = self.call_bin(fns::POW, av, hb);
            let tq = self.b.ins().fmul(t, q);
            let bq = self.b.ins().fmul(bv, q);
            let split = self.b.ins().fmul(tq, bq);
            let t_b = self.b.ins().fmul(t, bv);
            let b_zero = self.b.ins().fcmp(FloatCC::Equal, bv, z);
            let x_ovf = self.b.ins().select(b_zero, t_b, split);
            self.put_adj(ow, c, ia, x_ovf);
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
}
