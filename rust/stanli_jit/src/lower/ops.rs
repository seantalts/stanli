use super::*;

impl<'a, 'b> Lower<'a, 'b> {
    // ---- ops ----

    pub(super) fn op(&mut self, oi: u32, o: &Op) -> Result<(), Fail> {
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
                let reads = Self::bcast_reads(&[(am, la), (bm, lb), (cm, lc)], (ym, n));
                self.each_held(n, &[], &reads, &mut |l, i| {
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
                let y = self.m.output(o, 0);
                let at = self.flat_index(oi, o, 1, o.n_in as usize - 1, x)?;
                let xm = self.vm(x);
                let v = self.ld(xm, at);
                if let Some(&r) = self.facts.table_reads.get(&y) {
                    // An element of a table of integers: its shadow lets an
                    // index that it is in range for skip the checks
                    // (`index_of`).
                    let s = self.as_i64(v);
                    self.st_int(y, s, v, r);
                } else {
                    let ym = self.vm(y);
                    self.st(ym, Ix::C(0), v);
                }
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
                        if self.promo_depth > 0 {
                            let zero_keys: Vec<(Sp, i64)> = self
                                .promo
                                .slots
                                .iter()
                                .copied()
                                .filter(|&(sp, off)| sp == Sp::Adj && off < count)
                                .filter(|k| !self.memory_slots.contains(k))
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
    pub(super) fn bcast(&self, oi: u32, o: &Op, vs: &[u32], n: i64) -> Result<(), Fail> {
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
    pub(super) fn message_op(&mut self, oi: u32, o: &Op, kind: i64) -> Result<Value, Fail> {
        if o.aux as usize >= self.m.messages.len() {
            return bad(oi, o, format!("message {} does not exist", o.aux));
        }
        let n = o.n_in as i64;
        let (values, lens) = if n > 0 {
            let need = 24 * n;
            if need > MAX_MSG_ARGS_STACK_BUF {
                return Err((
                    ERR_UNSUPPORTED,
                    format!(
                        "a message of {n} operands exceeds {MAX_MSG_ARGS_STACK_BUF}-byte stack cap"
                    ),
                ));
            }
            let slot = match self.msg_args_slot {
                Some((s, size)) if size as i64 >= need => s,
                _ => {
                    // One reusable buffer per compiled function/chunk, sized
                    // for the widest message operand list in this `FnBody`
                    // (messages are leaf callouts and never nest).
                    let bytes = (24 * self.max_msg_in).min(MAX_MSG_ARGS_STACK_BUF).max(need) as u32;
                    let s = stack_slot(&mut self.b, bytes);
                    self.msg_args_slot = Some((s, bytes));
                    s
                }
            };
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
    pub(super) fn call_value(&mut self, id: u32, code: i64, args: &[Value]) -> Value {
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
    pub(super) fn tmp_slot(&mut self) -> cranelift_codegen::ir::StackSlot {
        if let Some(s) = self.tmp {
            return s;
        }
        let s = stack_slot(&mut self.b, 32);
        self.tmp = Some(s);
        s
    }

    pub(super) fn round(&mut self, id: u32, x: Value) -> Value {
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

    pub(super) fn unary(&mut self, oi: u32, o: &Op) -> Result<(), Fail> {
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
        let via_runtime = un::value_via_runtime(sub);
        let code = sub as i64 | ((o.aux as i64 & 0xFFFF) << 16);
        // Stan Math's log1p (aux kLog1pChecked) throws for x < -1: that case
        // calls the runtime for its message, and every other x (NaN
        // included) is std::log1p.
        let checked_log1p = sub == un::LOG1P && o.aux == LOG1P_CHECKED;
        // Stan Math's log1m(x) is log1p(-x), which returns a NaN -x as it
        // is; it throws for x > 1, a case that calls the runtime for its
        // message.
        let (xm, ym) = (self.vm(x), self.vm(y));
        // Vectorized block callout for non-throwing runtime/special unary ops
        // (`n >= 4`). Each `vec_callout` entry in `block_callout` runs the exact
        // same scalar function per element as the interpreter, so this is
        // bit-exact while eliminating `n` indirect cross-language calls.
        let block_fid = block_callout::vec_unary_fn_id(sub);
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
            let r = if sub == un::LOG1M {
                let one = l.fconst(1.0);
                let above = l.b.ins().fcmp(FloatCC::GreaterThan, v, one);
                l.cold_if(above, false, |l| {
                    l.call_value(fns::UNARY_VALUE, code, &[v]);
                    Ok(())
                })?;
                let neg = l.b.ins().fneg(v);
                let r = l.call_un(fns::LOG1P, neg);
                let nan = l.b.ins().fcmp(FloatCC::Unordered, v, v);
                l.b.ins().select(nan, neg, r)
            } else if via_runtime {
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

    pub(super) fn binary(&mut self, oi: u32, o: &Op) -> Result<(), Fail> {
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
        let via_runtime = bin::value_via_runtime(sub);
        if n == 1
            && (bin::IADD..=bin::TRIP_COUNT).contains(&sub)
            && sub != bin::AND
            && sub != bin::OR
        {
            return self.int_binary(sub, a, b, y);
        }
        let (la, lb) = (self.len(a), self.len(b));
        let (am, bm, ym) = (self.vm(a), self.vm(b), self.vm(y));
        let reads = Self::bcast_reads(&[(am, la), (bm, lb)], (ym, n));
        self.each_held(n, &[], &reads, &mut |l, i| {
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
                bin::MULTIPLY_LOG => l.emit_multiply_log(x, z),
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

    /// Exact inline `stan::math::multiply_log(a, b)`:
    /// `if b == 0.0 && a == 0.0 { 0.0 } else { a * std::log(b) }`,
    /// skipping the `libm::log` call when `a == 0.0` and `b` is zero or
    /// positive finite (preserving the signed zero of `a * log(b)`).
    pub(super) fn emit_multiply_log(&mut self, a: Value, b: Value) -> Value {
        let zero = self.fconst(0.0);
        let a_zero = self.b.ins().fcmp(FloatCC::Equal, a, zero);
        let zero_blk = self.b.create_block();
        let call_blk = self.b.create_block();
        let done_blk = self.b.create_block();
        self.b.append_block_param(done_blk, F64);
        self.b.ins().brif(a_zero, zero_blk, &[], call_blk, &[]);

        self.b.switch_to_block(zero_blk);
        let b_zero = self.b.ins().fcmp(FloatCC::Equal, b, zero);
        let b_pos = self.b.ins().fcmp(FloatCC::GreaterThan, b, zero);
        let inf = self.fconst(f64::INFINITY);
        let b_lt_inf = self.b.ins().fcmp(FloatCC::LessThan, b, inf);
        let b_pos_fin = self.b.ins().band(b_pos, b_lt_inf);
        let fast_ok = self.b.ins().bor(b_zero, b_pos_fin);
        let fast_blk = self.b.create_block();
        self.b.ins().brif(fast_ok, fast_blk, &[], call_blk, &[]);

        self.b.switch_to_block(fast_blk);
        let one = self.fconst(1.0);
        let neg_one = self.fconst(-1.0);
        let b_lt_one = self.b.ins().fcmp(FloatCC::LessThan, b, one);
        let sign = self.b.ins().select(b_lt_one, neg_one, one);
        let signed_z = self.b.ins().fmul(a, sign);
        let res_z = self.b.ins().select(b_zero, zero, signed_z);
        self.b.ins().jump(done_blk, &[res_z.into()]);

        self.b.switch_to_block(call_blk);
        let lb = self.call_un(fns::LOG, b);
        let prod = self.b.ins().fmul(a, lb);
        self.b.ins().jump(done_blk, &[prod.into()]);

        self.b.switch_to_block(done_blk);
        self.b.block_params(done_blk)[0]
    }

    /// A scalar integer op (IAdd to TripCount) on native integers: the
    /// operands' shadows where they are exact, and a shadow for the result.
    pub(super) fn int_binary(&mut self, sub: u16, a: u32, b: u32, y: u32) -> Result<(), Fail> {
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
    pub(super) fn int_div(&mut self, modulo: bool, p: Value, q: Value) -> Value {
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

    pub(super) fn insert(&mut self, oi: u32, o: &Op) -> Result<(), Fail> {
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

    // ---- control flow ----

    /// Drops the shadow facts of the slots that `regions` write: a loop
    /// body starts each iteration with whatever the last one left.
    pub(super) fn kill_written(&mut self, regions: &[u32]) {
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

    /// `trip` iterations of `body` (given the iteration number `0..trip`) with
    /// a single loop body. Promoted slots written by the body stay in SSA
    /// variables across all iterations and are flushed to memory once on the
    /// `trip > 0` exit block (`after_loop`).
    pub(super) fn counted_loop(
        &mut self,
        trip: Value,
        body_region: u32,
        body: &mut dyn FnMut(&mut Self, Value) -> Result<(), Fail>,
    ) -> Result<(), Fail> {
        let var: Variable = self.b.declare_var(I64);
        let zero = self.iconst(0);
        self.b.def_var(var, zero);
        let bodyb = self.b.create_block();
        let after_loop = self.b.create_block();
        let exit = self.b.create_block();
        let any = self.b.ins().icmp(IntCC::SignedLessThan, zero, trip);
        self.b.ins().brif(any, bodyb, &[], exit, &[]);
        self.b.switch_to_block(bodyb);
        self.push_scope(true);
        self.scopes.last_mut().unwrap().body = body_region;
        // Pre-seed actively promoted `Adj` keys that the body's adjoint ops
        // touch, so a cold failure edge positioned before an adjoint write in
        // program order still flushes updates carried around the backedge
        // from prior trips. Gated on active promotion (`promo_depth > 0` or
        // `held`) so a later loop outside every scope never flushes a stale
        // SSA variable left over in `self.vars` from an earlier loop scope.
        //
        // The keys come from `scope_loads`, the walk by which `enter_scope`
        // places its loads, so each one was loaded ahead of the op that
        // holds this loop and has a value on every path into it. A key that
        // only adjoint-free ops touch may have a variable that only a
        // sibling arm defined (an `ADJ_ZERO_PREFIX` there defines every
        // promoted cell below its count); spilling it here would store 0.0.
        if (self.promo_depth > 0 || !self.held.is_empty())
            && body_region != NONE
            && (body_region as usize) < self.m.regions.len()
        {
            let mut keys = Vec::new();
            let (mut seen, mut first) = (HashSet::default(), HashSet::default());
            let mut on_stack = vec![false; self.m.regions.len()];
            on_stack[body_region as usize] = true;
            let ops = &self.m.regions[body_region as usize].ops;
            self.scope_loads(ops, &mut keys, &mut seen, &mut first, &mut on_stack, 2);
            let fail_adj: Vec<(Sp, i64)> = keys
                .into_iter()
                .filter(|k| {
                    k.0 == Sp::Adj
                        && self.vars.contains_key(k)
                        && ((self.promo_depth > 0 && self.promo.slots.contains(k))
                            || self.held.contains(k))
                })
                .collect();
            self.scopes.last_mut().unwrap().fail_adj_keys = fail_adj;
        }
        let i = self.b.use_var(var);
        body(self, i)?;
        let next = self.b.ins().iadd_imm_s(i, 1);
        self.b.def_var(var, next);
        let more = self.b.ins().icmp(IntCC::SignedLessThan, next, trip);
        self.b.ins().brif(more, bodyb, &[], after_loop, &[]);
        self.b.switch_to_block(after_loop);
        self.flush_loop();
        self.pop_scope();
        self.b.ins().jump(exit, &[]);
        self.b.switch_to_block(exit);
        Ok(())
    }

    /// Enters the promotion scope of a whole body or a chunk that calls no
    /// chunk (see `Promo`), and lowers it inside the scope. Each promoted
    /// slot that it reads before it writes is loaded just before the first
    /// op of its own region that touches it (`load_pending`): that op runs
    /// before every later one, so the load defines the variable ahead of
    /// every use, and the variable lives no longer than it must. A slot
    /// that a single op without regions touches alone stays in memory
    /// (`memory_slots`): a variable would save it nothing, and a wide op
    /// (a tape push of hundreds of scalars) would hold them all at once.
    pub(super) fn enter_scope(&mut self, fn_body: FnBody) {
        let m = self.m;
        let (r, start, end) = match fn_body {
            FnBody::Whole => (self.f.body, 0, usize::MAX),
            FnBody::Range(r, start, end) => (r, start, end),
        };
        let body = r as usize;
        let n = m.regions[body].ops.len();
        let start = start.min(n);
        let ops = &m.regions[body].ops[start..end.min(n).max(start)];
        let mut seen = HashSet::default();
        let mut on_stack = vec![false; m.regions.len()];
        on_stack[body] = true;
        let mut args = Vec::new();
        if matches!(fn_body, FnBody::Whole) {
            for &a in &m.regions[body].args {
                self.touched_value(a, &mut args, &mut seen);
            }
        }
        // Per slot: the ops that touch it, and whether one of them has
        // regions (the arguments count as two, so they stay promoted).
        let mut users: HashMap<(Sp, i64), (u32, bool)> =
            args.iter().map(|&k| (k, (2, false))).collect();
        let mut per_op = Vec::with_capacity(ops.len());
        for &qi in ops {
            let (mut keys, mut own, mut first) =
                (Vec::new(), HashSet::default(), HashSet::default());
            self.scope_loads(&[qi], &mut keys, &mut own, &mut first, &mut on_stack, 1);
            let nested = m.ops[qi as usize].n_regions > 0;
            let mut load = Vec::new();
            for key in keys {
                let u = users.entry(key).or_default();
                u.0 += 1;
                u.1 |= nested;
                if seen.insert(key) && !first.contains(&key) {
                    load.push(key);
                }
            }
            per_op.push(load);
        }
        let memory: HashSet<(Sp, i64)> = users
            .into_iter()
            .filter(|&(k, (n, nested))| n == 1 && !nested && !self.body_local.contains(&k))
            .map(|(k, _)| k)
            .collect();
        for load in &mut per_op {
            load.retain(|k| !memory.contains(k));
        }
        self.memory_slots = memory;
        self.load_promoted(args);
        self.pending = Some(Pending {
            region: r,
            start,
            loads: per_op,
        });
        self.promo_depth += 1;
        self.promo_base = self.scopes.len();
    }

    /// Defines the variables of promoted slots `keys` from memory (or 0.0
    /// for body-local slots that never cross the function boundary).
    pub(super) fn load_promoted(&mut self, keys: Vec<(Sp, i64)>) {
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

    /// A For or While. Outside every promotion scope, a loop that calls no
    /// chunk starts one: it loads the variables of the promoted slots that
    /// it touches (see `Promo`).
    pub(super) fn lower_loop(&mut self, oi: u32, o: &Op) -> Result<(), Fail> {
        let enter = self.promo_depth == 0
            && !self.promo.slots.is_empty()
            && !self.chunks.called_by(self.m, o);
        if enter {
            let mut keys = Vec::new();
            let mut seen = HashSet::default();
            let mut on_stack = vec![false; self.m.regions.len()];
            self.touched(o, &mut keys, &mut seen, &mut on_stack, 0);
            self.load_promoted(keys);
            self.promo_depth += 1;
        }
        let outer_base = self.promo_base;
        if enter {
            self.promo_base = self.scopes.len();
        }
        let r = if o.kind == op::FOR {
            self.lower_for(oi, o)
        } else {
            self.lower_while(oi, o)
        };
        if enter {
            self.promo_depth -= 1;
            self.promo_base = outer_base;
        }
        r
    }

    /// The promoted slots that op `o` and its regions touch, in first-touch
    /// order.
    pub(super) fn touched(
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

    /// The promoted slots that ops `ops` touch, as `touched` finds them, with
    /// three exceptions that spare a scope dead loads. A value read from its
    /// source (`SlotFacts::sources`) never touches its value slot (its
    /// adjoint cell counts as for any other value). An adjoint cell
    /// counts only for ops that touch adjoints (AdjZero, AdjRead, AdjAccum,
    /// backward kernel calls, or ops whose regions hold one); other ops
    /// neither read nor write one. And at `depth` 1 (the ops of the
    /// scope's own region, which store each write at once), the slot of a
    /// scalar that an op without regions writes before anything touches it
    /// goes to `first` as well: that write defines its variable ahead of
    /// every later use. Returns whether `ops` touch adjoints.
    pub(super) fn scope_loads(
        &self,
        ops: &[u32],
        keys: &mut Vec<(Sp, i64)>,
        seen: &mut HashSet<(Sp, i64)>,
        first: &mut HashSet<(Sp, i64)>,
        on_stack: &mut Vec<bool>,
        depth: u32,
    ) -> bool {
        let m = self.m;
        let mut any_adj = false;
        for &qi in ops {
            let q = m.ops[qi as usize];
            // Nested regions first, to learn whether the op touches adjoints.
            let mut inner = Vec::new();
            let mut adj = match q.kind {
                op::ADJ_ZERO | op::ADJ_READ | op::ADJ_ACCUM => true,
                op::CALL_KERNEL => q.sub != CALL_FORWARD && q.sub != CALL_FORWARD_SAVE_SCRATCH,
                _ => false,
            };
            let mut args = Vec::new();
            for k in 0..q.n_regions as usize {
                let ri = m.region_of(&q, k) as usize;
                if ri >= m.regions.len() || on_stack[ri] || depth >= MAX_DEPTH {
                    adj = true;
                    continue;
                }
                args.extend(m.regions[ri].args.iter().copied());
                on_stack[ri] = true;
                let ops = &m.regions[ri].ops;
                adj |= self.scope_loads(ops, &mut inner, seen, first, on_stack, depth + 1);
                on_stack[ri] = false;
            }
            any_adj |= adj;
            let touch = |v: u32, keys: &mut Vec<(Sp, i64)>, seen: &mut HashSet<_>| {
                if m.ty(v).len != 1 {
                    return;
                }
                // A value read from its source leaves its slot untouched, but
                // its adjoint cell still lives in `IrFrame::adj`.
                let val = (!self.facts.sources.contains_key(&v)).then(|| (Sp::Vals, m.ty(v).off));
                let cell = cell_at(self.f, v).filter(|_| adj).map(|at| (Sp::Adj, at));
                for key in val.into_iter().chain(cell) {
                    if self.promo.slots.contains(&key) && seen.insert(key) {
                        keys.push(key);
                    }
                }
            };
            for k in 0..q.n_in as usize {
                touch(m.input(&q, k), keys, seen);
            }
            let folds = fold_targets(m, self.f, &q);
            for k in 0..q.n_out as usize {
                let y = m.output(&q, k);
                let key = (Sp::Vals, m.ty(y).off);
                if depth == 1 && q.n_regions == 0 && folds.is_empty() && !seen.contains(&key) {
                    first.insert(key);
                }
                touch(y, keys, seen);
            }
            for a in args {
                touch(a, keys, seen);
            }
            for (_, len, comp) in folds {
                let key = (Sp::Adj, comp);
                if len == 1 && self.promo.slots.contains(&key) && seen.insert(key) {
                    keys.push(key);
                }
            }
            keys.append(&mut inner);
        }
        any_adj
    }

    /// Adds the promoted slots of scalar `v` (its value and adjoint cell)
    /// to `keys`, in first-touch order.
    pub(super) fn touched_value(
        &self,
        v: u32,
        keys: &mut Vec<(Sp, i64)>,
        seen: &mut HashSet<(Sp, i64)>,
    ) {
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

    /// A For loop.
    pub(super) fn lower_for(&mut self, oi: u32, o: &Op) -> Result<(), Fail> {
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
                && n.saturating_mul(self.facts.ops(body) as i128) < UNROLL_OPS as i128)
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
            && (self.opt || (o.law & FOR_CHUNK_REDUCE) != 0)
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

    pub(super) fn lower_while(&mut self, oi: u32, o: &Op) -> Result<(), Fail> {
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
        self.push_scope(true);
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

    pub(super) fn lower_if(&mut self, oi: u32, o: &Op) -> Result<(), Fail> {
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
            self.push_scope(false);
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
}
