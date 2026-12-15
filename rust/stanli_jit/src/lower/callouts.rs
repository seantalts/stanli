use super::*;

impl<'a, 'b> Lower<'a, 'b> {
    // ---- callouts ----

    pub(super) fn fn_ptr(&mut self, id: u32) -> Value {
        let table = self.field(self.o.fns);
        self.b.ins().load(PTR, fixed(), table, (id * 8) as i32)
    }
    pub(super) fn call_un(&mut self, id: u32, x: Value) -> Value {
        let p = self.fn_ptr(id);
        let c = self.b.ins().call_indirect(self.sigs.un, p, &[x]);
        self.b.inst_results(c)[0]
    }
    pub(super) fn call_bin(&mut self, id: u32, x: Value, y: Value) -> Value {
        let p = self.fn_ptr(id);
        let c = self.b.ins().call_indirect(self.sigs.bin, p, &[x, y]);
        self.b.inst_results(c)[0]
    }
    /// Returns 1 from the entry when the i32 status is nonzero.
    pub(super) fn check(&mut self, status: Value) {
        let has_dirty = self
            .scopes
            .iter()
            .any(|s| !s.fail_adj_keys.is_empty() || s.dirty.iter().any(|key| key.0 != Sp::Vals));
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
    pub(super) fn message(&mut self, text: &[u8]) -> Result<(Value, Value), Fail> {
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
                let s = stack_slot(&mut self.b, size);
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
    pub(super) fn raise(&mut self, text: &[u8]) -> Result<(), Fail> {
        self.flush_dirty_for_fail();
        let (p, n) = self.message(text)?;
        let f = self.fn_ptr(fns::REJECT);
        let frame = self.frame;
        self.b.ins().call_indirect(self.sigs.msg, f, &[frame, p, n]);
        self.b.ins().jump(self.fail, &[]);
        Ok(())
    }
    pub(super) fn raise_if(&mut self, cond: Value, text: &'static [u8]) -> Result<(), Fail> {
        self.cold_if(cond, true, |l| l.raise(text))
    }
    pub(super) fn check_frame(&mut self, need: i64, field: u32, text: &'static [u8]) {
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
    pub(super) fn checked_index(&mut self, raw: Value, size: i64) -> Result<Value, Fail> {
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
    pub(super) fn run_start_of(
        &mut self,
        idx: u32,
        im: Mem,
        n: i64,
        size: i64,
    ) -> Result<Value, Fail> {
        match self.const_indices(idx, size).as_deref() {
            Some(&[k]) if k + n <= size => Ok(self.iconst(k)),
            _ => self.run_start(im, n, size),
        }
    }

    /// The start of a run of `n` elements of a value of `size` (kGatherRun),
    /// checked as the interpreter checks it: the start, then the end.
    pub(super) fn run_start(&mut self, im: Mem, n: i64, size: i64) -> Result<Value, Fail> {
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
    pub(super) fn run_ptr(&mut self, v: u32, start: Value) -> Value {
        let p = self.vptr(v);
        let sh = self.b.ins().ishl_imm_s(start, 3);
        self.b.ins().iadd(p, sh)
    }

    /// `start + i`, element `i` of a run.
    pub(super) fn run_index(&mut self, start: Value, i: Ix) -> Value {
        match i {
            Ix::C(c) => self.b.ins().iadd_imm_s(start, c),
            Ix::D(v) => self.b.ins().iadd(start, v),
        }
    }

    /// The interpreter's checks of an index, in its order and with its
    /// errors; `i` is `raw` truncated.
    pub(super) fn checked_index_slow(
        &mut self,
        raw: Value,
        i: Value,
        size: i64,
    ) -> Result<(), Fail> {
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
    pub(super) fn flat_index(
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

    // ---- kernels ----

    pub(super) fn desc(&mut self, ctx: Value, at: u32, data: Value, len: i64) {
        self.b.ins().store(mem(), data, ctx, at as i32);
        let n = self.iconst(len);
        self.b.ins().store(mem(), n, ctx, at as i32 + 8);
    }

    /// A CallKernel. The reserved builtin sites compute their result
    /// inline when its checks pass, and call the kernel otherwise, which
    /// fails as the interpreter does.
    pub(super) fn kernel(&mut self, oi: u32, o: &Op) -> Result<(), Fail> {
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
    pub(super) fn table_read(&mut self, oi: u32, o: &Op) -> Result<(), Fail> {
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
    pub(super) fn loop_bounds(&mut self, oi: u32, o: &Op) -> Result<(), Fail> {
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
    pub(super) fn scratch_back(&mut self, read: bool, len: i64) -> Result<Value, Fail> {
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
    pub(super) fn density_backward(&mut self, oi: u32, o: &Op) -> Result<(), Fail> {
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
            self.push_scope(false);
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
        self.push_scope(false);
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
    pub(super) fn op_ctx(&mut self, oi: u32) -> Value {
        let k = self.m.sites.len() as i64 + self.facts.op_ctx[oi as usize] as i64;
        let ctxs = self.field(self.o.ctxs);
        self.b.ins().iadd_imm_s(ctxs, k * self.o.ctx_size as i64)
    }

    /// Stores the fields of `ctx` that kernel call `o` sets and that stay
    /// the same from call to call: the variant, the state, and the
    /// descriptors of the operands and their adjoints, which address
    /// `vals`, `adj`, the data or the pool at fixed offsets. The other
    /// fields keep the zeros of a fresh KernelCtx.
    pub(super) fn ctx_fill(&mut self, oi: u32, o: &Op, ctx: Value) -> Result<CtxShape, Fail> {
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
    pub(super) fn filled_ops(&self) -> Vec<u32> {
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
    pub(super) fn calls_kernel(&self, o: &Op) -> bool {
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
    pub(super) fn fill_ctxs(&mut self, fi: u32) -> Result<(), Fail> {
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

    /// (begin, n) of the range lo..hi of 1-based f64 bounds, as
    /// apply_dynamic_range finds it: (lo - 1, hi - lo + 1), or (0, 0) when
    /// hi < lo.
    fn range_window(&mut self, lo: Value, hi: Value) -> (Value, Value) {
        let lo = self.b.ins().fcvt_to_sint_sat(I64, lo);
        let hi = self.b.ins().fcvt_to_sint_sat(I64, hi);
        let some = self.b.ins().icmp(IntCC::SignedGreaterThanOrEqual, hi, lo);
        let zero = self.iconst(0);
        let lo1 = self.b.ins().iadd_imm_s(lo, -1);
        let begin = self.b.ins().select(some, lo1, zero);
        let span = self.b.ins().isub(hi, lo);
        let span1 = self.b.ins().iadd_imm_s(span, 1);
        let n = self.b.ins().select(some, span1, zero);
        (begin, n)
    }

    /// A dot of two runtime ranges (SITE_RANGED_DOT, stanli_jit.h), with
    /// the kernel's arithmetic and no context. The forward is dot_fwd's
    /// dot_value over the two windows. The backward adds t * b[k] into a's
    /// adjoint, and then t * a[k] into b's, as dot_bwd does. In a
    /// kCompensated call each term folds into its cell (`st`): the
    /// interpreter adds it to a buffer of -0.0, which gives the term itself,
    /// and folds that. Returns false, so that the kernel is called, when both
    /// sides add into one folded cell, which the interpreter sums in its
    /// buffer before the fold.
    fn ranged_dot(&mut self, oi: u32, o: &Op) -> Result<bool, Fail> {
        let site = &self.m.sites[o.aux as usize];
        let (variant, adjoint_mask) = (site.variant, site.adjoint_mask);
        let backward = o.sub == CALL_BACKWARD_POP || o.sub == CALL_BACKWARD_READ;
        // The forward's operands, or the backward's primal copies of them.
        let (n, vals) = if backward {
            let n = kernel_arity(oi, o)?.0;
            (n, n)
        } else {
            (o.n_in as usize, 0)
        };
        if n != 6 || (!backward && o.n_out != 1) {
            return bad(oi, o, "a ranged dot takes two vectors and four bounds");
        }
        let live = |l: &Self, k: usize| l.has_cell(l.m.input(o, k)) && (adjoint_mask >> k) & 1 != 0;
        if backward && live(self, 0) && live(self, 1) {
            let (c0, c1) = (
                self.cell(oi, o, self.m.input(o, 0))?,
                self.cell(oi, o, self.m.input(o, 1))?,
            );
            if c0.off == c1.off && self.fold_comp(c0).is_some() {
                return Ok(false);
            }
        }
        // (begin, n) of each side, as apply_dynamic_range finds them.
        let mut windows = Vec::with_capacity(2);
        for j in 0..2 {
            let lo_m = self.vm(self.m.input(o, vals + 2 + 2 * j));
            let hi_m = self.vm(self.m.input(o, vals + 3 + 2 * j));
            let lo = self.ld(lo_m, Ix::C(0));
            let hi = self.ld(hi_m, Ix::C(0));
            windows.push(self.range_window(lo, hi));
        }
        if !backward {
            let ap = self.run_ptr(self.m.input(o, 0), windows[0].0);
            let bp = self.run_ptr(self.m.input(o, 1), windows[1].0);
            let f = self.fn_ptr(fns::DOT_VALUE);
            let var = self.b.ins().iconst(I32, variant as i64);
            let c =
                self.b
                    .ins()
                    .call_indirect(self.sigs.dot_value, f, &[ap, bp, windows[0].1, var]);
            let r = self.b.inst_results(c)[0];
            let ym = self.vm(self.m.output(o, 0));
            self.st(ym, Ix::C(0), r);
            return Ok(true);
        }
        // The interpreter passes 0 for an output without an adjoint.
        let y = self.m.input(o, 2 * n);
        let t = if self.has_cell(y) && self.len(y) > 0 {
            let c = self.cell(oi, o, y)?;
            self.ld(c, Ix::C(0))
        } else {
            self.fconst(0.0)
        };
        for k in 0..2 {
            if !live(self, k) {
                continue;
            }
            let orig = self.m.input(o, k);
            let c = self.cell(oi, o, orig)?;
            let folded = self.fold_comp(c).is_some();
            let src = Mem::raw(
                self.run_ptr(self.m.input(o, n + 1 - k), windows[1 - k].0),
                0,
            );
            let (begin, len) = windows[k];
            if !folded && self.len(orig) >= 2 {
                // A cell of two or more elements is never promoted: lanes of
                // two, then the last element of an odd window, each lane
                // dot_bwd's c + t * x.
                let cp = self.cell_ptr(oi, o, orig)?;
                let sh = self.b.ins().ishl_imm_s(begin, 3);
                let dst = Mem::raw(self.b.ins().iadd(cp, sh), 0);
                let tv = self.b.ins().splat(F64X2, t);
                let pairs = self.b.ins().ushr_imm_s(len, 1);
                self.count_loop(pairs, &mut |l, i| {
                    let Ix::D(p) = i else {
                        unreachable!("count_loop indexes by value")
                    };
                    let at = Ix::D(l.b.ins().ishl_imm_s(p, 1));
                    let x = l.ld2(src, at);
                    let old = l.ld2(dst, at);
                    let term = l.b.ins().fmul(tv, x);
                    let sum = l.b.ins().fadd(old, term);
                    l.st2(dst, at, sum);
                    Ok(())
                })?;
                let odd = self.b.ins().band_imm_s(len, 1);
                let tail = self.b.create_block();
                let done = self.b.create_block();
                self.b.ins().brif(odd, tail, &[], done, &[]);
                self.b.switch_to_block(tail);
                let last = Ix::D(self.b.ins().iadd_imm_s(len, -1));
                let x = self.ld(src, last);
                let old = self.ld(dst, last);
                let term = self.b.ins().fmul(t, x);
                let sum = self.b.ins().fadd(old, term);
                self.st(dst, last, sum);
                self.b.ins().jump(done, &[]);
                self.b.switch_to_block(done);
                continue;
            }
            self.count_loop(len, &mut |l, i| {
                let Ix::D(iv) = i else {
                    unreachable!("count_loop indexes by value")
                };
                let x = l.ld(src, i);
                let term = l.b.ins().fmul(t, x);
                let at = Ix::D(l.b.ins().iadd(begin, iv));
                if folded {
                    l.st(c, at, term);
                } else {
                    let old = l.ld(c, at);
                    let sum = l.b.ins().fadd(old, term);
                    l.st(c, at, sum);
                }
                Ok(())
            })?;
        }
        Ok(true)
    }

    pub(super) fn kernel_call(&mut self, oi: u32, o: &Op) -> Result<(), Fail> {
        let site_ix = o.aux as usize;
        let Some(site) = self.m.sites.get(site_ix) else {
            return bad(oi, o, format!("kernel site {site_ix} does not exist"));
        };
        if site.opcode == SITE_RANGED_DOT && self.ranged_dot(oi, o)? {
            return Ok(());
        }
        let site = &self.m.sites[site_ix];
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
        // Runtime ranges (KernelSite kDynamicRange): the j-th ranged input
        // and its adjoint become elements lo..hi, none when hi < lo, with lo
        // and hi at inputs e + 2j and e + 2j + 1, and the kernel is called
        // directly. The lowering (Lowerer::runtime_range) checks a
        // non-empty range against its vector before the call.
        let ranged = dyn_lengths & DYN_RANGE != 0;
        if ranged {
            let e = dyn_extent_in as usize;
            let flagged: Vec<usize> = (0..e).filter(|k| (dyn_lengths >> k) & 1 != 0).collect();
            if e + 2 * flagged.len() > ins.len() {
                return bad(oi, o, "a range needs its bounds");
            }
            for (j, &k) in flagged.iter().enumerate() {
                let lo = self.b.ins().load(F64, mem(), ins[e + 2 * j].0, 0);
                let hi = self.b.ins().load(F64, mem(), ins[e + 2 * j + 1].0, 0);
                let (begin, n) = self.range_window(lo, hi);
                let shift = self.b.ins().ishl_imm_s(begin, 3);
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
}
