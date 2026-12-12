use super::*;

impl<'a, 'b> Lower<'a, 'b> {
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
    pub(super) fn try_lower_for_block(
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
