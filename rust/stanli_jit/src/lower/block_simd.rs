use super::*;
use crate::slr1::BlockSimdPlan;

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

    /// Returns `I8` 1 iff either lane of `I64X2` mask `m` is non-zero.
    fn any_mask_nonzero(&mut self, m: Value) -> Value {
        let lo_m = self.b.ins().extractlane(m, 0);
        let hi_m = self.b.ins().extractlane(m, 1);
        let any = self.b.ins().bor(lo_m, hi_m);
        self.b.ins().icmp_imm_s(IntCC::NotEqual, any, 0)
    }

    /// Gate matching `exec_block_for`'s `i32` IV range check so wrapped `i32`
    /// affine index arithmetic cannot saturate on out-of-`i32` bounds.
    fn emit_i32_iv_range_gate(&mut self, lo: Value, count: Value, ok_blk: Block, fail_blk: Block) {
        let i32_min = self.iconst(i32::MIN as i64);
        let i32_max = self.iconst(i32::MAX as i64);
        let lo_ge = self
            .b
            .ins()
            .icmp(IntCC::SignedGreaterThanOrEqual, lo, i32_min);
        let lo_le = self.b.ins().icmp(IntCC::SignedLessThanOrEqual, lo, i32_max);
        let lo_ok = self.b.ins().band(lo_ge, lo_le);
        let range_chk = self.b.create_block();
        self.b.ins().brif(lo_ok, range_chk, &[], fail_blk, &[]);
        self.b.switch_to_block(range_chk);
        let max_trip = self.b.ins().isub(i32_max, lo);
        let max_trip = self.b.ins().iadd_imm_s(max_trip, 1);
        let hi_ok = self
            .b
            .ins()
            .icmp(IntCC::SignedLessThanOrEqual, count, max_trip);
        self.b.ins().brif(hi_ok, ok_blk, &[], fail_blk, &[]);
    }

    /// Hoists contiguous affine bounds checks for `cur_bn` lanes starting at `base_iv`.
    fn emit_contig_block_checks(
        &mut self,
        plan: &BlockSimdPlan,
        base_iv: Value,
        cur_bn: Value,
        static_bn: Option<i64>,
        cold_replay: Block,
    ) {
        for &(base_v, off, wrapped) in &plan.contig_checks {
            let blen = self.len(base_v);
            if let Some(bn) = static_bn {
                if blen < bn {
                    self.b.ins().jump(cold_replay, &[]);
                    let dead = self.b.create_block();
                    self.b.switch_to_block(dead);
                } else {
                    let first = self.affine_first(base_iv, off, wrapped);
                    let max_first = self.iconst(blen - bn);
                    let bad = self
                        .b
                        .ins()
                        .icmp(IntCC::UnsignedGreaterThan, first, max_first);
                    let ok = self.b.create_block();
                    self.b.ins().brif(bad, cold_replay, &[], ok, &[]);
                    self.b.switch_to_block(ok);
                }
            } else if blen < 4 {
                self.b.ins().jump(cold_replay, &[]);
                let dead = self.b.create_block();
                self.b.switch_to_block(dead);
            } else {
                let first = self.affine_first(base_iv, off, wrapped);
                let blen_v = self.iconst(blen);
                let max_first = self.b.ins().isub(blen_v, cur_bn);
                let bad_off = self
                    .b
                    .ins()
                    .icmp(IntCC::UnsignedGreaterThan, first, max_first);
                let bad = if blen < 64 {
                    let bad_len = self.b.ins().icmp(IntCC::SignedLessThan, blen_v, cur_bn);
                    self.b.ins().bor(bad_len, bad_off)
                } else {
                    bad_off
                };
                let ok = self.b.create_block();
                self.b.ins().brif(bad, cold_replay, &[], ok, &[]);
                self.b.switch_to_block(ok);
            }
        }
    }

    /// Executes `count` scalar iterations of `body` starting at `start_iv`.
    fn emit_scalar_for_range(
        &mut self,
        start_iv: Value,
        count: Value,
        body: u32,
        iv_val: u32,
        iv_range: (i64, i64),
    ) -> Result<(), Fail> {
        self.counted_loop(count, body, &mut |l, t| {
            let i = l.b.ins().iadd(start_iv, t);
            let fi = l.i_to_f(i);
            l.st_int(iv_val, i, fi, iv_range);
            let _ = l.region(body)?;
            Ok(())
        })
    }

    /// Updates `iv_val` to the final executed iteration `lo + done - 1`.
    fn sync_final_iv(&mut self, lo: Value, done: Value, iv_val: u32, iv_range: (i64, i64)) {
        let last_i = self.b.ins().iadd(lo, done);
        let last_i = self.b.ins().iadd_imm_s(last_i, -1);
        let last_fi = self.i_to_f(last_i);
        self.st_int(iv_val, last_i, last_fi, iv_range);
    }

    /// Resolves unique outer shadow destination cells keyed by canonical adjoint offset.
    fn collect_shadow_dsts(&mut self, plan: &BlockSimdPlan) -> Result<ShadowDsts, Fail> {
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
        Ok((off_to_idx, dst_cells))
    }

    /// Loads register-held `lp`/`lp_comp` and unique outer shadow accumulators
    /// for the register-fused loops. Their variables carry the sums across
    /// the whole chunk loop, including an AVX kernel call when there is one,
    /// so copying the cells (`Lower::split_live_range`) would not keep any
    /// value out of a live range across a call.
    fn load_outer_accum_vars(&mut self, plan: &BlockSimdPlan) -> Result<OuterAccumVars, Fail> {
        let lp = (!plan.target_adds.is_empty()).then(|| {
            let at = self.o.lp as i32;
            let v = self.b.declare_var(F64);
            let s0 = self.b.ins().load(F64, mem(), self.frame, at);
            self.b.def_var(v, s0);
            (at, v)
        });
        let lp_comp = plan.target_adds.iter().any(|&(_, c)| c).then(|| {
            let at = self.o.lp_comp as i32;
            let v = self.b.declare_var(F64);
            let c0 = self.b.ins().load(F64, mem(), self.frame, at);
            self.b.def_var(v, c0);
            (at, v)
        });
        let (sh_off_idx, dst_cells) = self.collect_shadow_dsts(plan)?;
        let shadows = dst_cells
            .into_iter()
            .map(|(c, ec)| {
                let sv = self.b.declare_var(F64);
                let s0 = self.ld(c, Ix::C(0));
                self.b.def_var(sv, s0);
                let ev = ec.map(|ecm| {
                    let v = self.b.declare_var(F64);
                    let e0 = self.ld(ecm, Ix::C(0));
                    self.b.def_var(v, e0);
                    v
                });
                (c, ec, sv, ev)
            })
            .collect();
        Ok(OuterAccumVars {
            lp,
            lp_comp,
            sh_off_idx,
            shadows,
        })
    }

    /// Pre-computes base pointers at `base_iv` for contiguous affine `EXTRACT`
    /// and `ADJ_ACCUM::INDEX` ops in `ops`.
    fn precompute_affine_bases(
        &mut self,
        ops: &[u32],
        plan: &BlockSimdPlan,
        base_iv: Value,
    ) -> Result<AffineBases, Fail> {
        let mut extract_bases: HashMap<u32, Value> = HashMap::default();
        let mut index_bases: HashMap<u32, Value> = HashMap::default();
        for &oi in ops {
            let o = self.m.ops[oi as usize];
            if o.kind == op::EXTRACT {
                let base = self.m.input(&o, 0);
                let idx = self.m.input(&o, 1);
                let Some((off, wrapped)) = plan.affine_iv.get(&idx).copied() else {
                    return bad(
                        oi,
                        &o,
                        format!("block plan missing affine_iv for value {idx}"),
                    );
                };
                let first = self.affine_first(base_iv, off, wrapped);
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
                let Some((off, wrapped)) = plan.affine_iv.get(&idx).copied() else {
                    return bad(
                        oi,
                        &o,
                        format!("block plan missing affine_iv for value {idx}"),
                    );
                };
                let first = self.affine_first(base_iv, off, wrapped);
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
        Ok((extract_bases, index_bases))
    }

    /// Creates hoisted `F64X2` lane constants shared by SIMD lane emitters.
    fn make_simd_consts(&mut self, load_lp_seed: bool) -> SimdConsts {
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
        let lp_seed_x2 = load_lp_seed.then(|| {
            let s = self
                .b
                .ins()
                .load(F64, mem(), self.frame, self.o.lp_adj as i32);
            self.b.ins().splat(F64X2, s)
        });
        SimdConsts {
            zero_x2,
            nz_x2,
            one_v,
            one_x2,
            two_x2,
            inf_x2,
            lp_seed_x2,
        }
    }

    /// Tentatively folds 64-lane `target_sums` and `shadow_sums` into outer
    /// accumulators, returning `(all_fin, lp_tent, lp_comp_tent, sh_tent)`.
    #[allow(clippy::too_many_arguments)]
    fn fold_chunk_reductions(
        &mut self,
        plan: &BlockSimdPlan,
        mut lp_tent: Option<Value>,
        mut lp_comp_tent: Option<Value>,
        target_sums: &[Value],
        sh_off_idx: &HashMap<i64, usize>,
        mut sh_tent: Vec<(Value, Option<Value>)>,
        shadow_sums: &[Value],
        shadow_any: &[Option<Variable>],
    ) -> ChunkFoldResult {
        let one_i8 = self.b.ins().iconst(types::I8, 1);
        let mut all_fin = one_i8;
        for (idx, &(_tv, comp)) in plan.target_adds.iter().enumerate() {
            let cs = target_sums[idx];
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
        for (k, sw) in plan.shadow_writes.iter().enumerate() {
            let cs = shadow_sums[k];
            let di = sh_off_idx[&sw.adj_off];
            let (s, e_opt) = sh_tent[di];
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
            if let Some(any_v) = shadow_any[k] {
                let av = self.b.use_var(any_v);
                let taken = self.any_mask_nonzero(av);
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
        ChunkFoldResult {
            all_fin,
            lp_tent,
            lp_comp_tent,
            sh_tent,
        }
    }

    /// Lowers a `FOR_BLOCK` loop as 64-lane SoA `F64X2` blocks plus a scalar
    /// epilogue for the trailing `trip % 64` lanes, returning `Ok(true)` if
    /// lowered or `Ok(false)` to fall back to the scalar loop path.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_lower_for_block(
        &mut self,
        oi: u32,
        o: &Op,
        body: u32,
        iv_val: u32,
        lo: Value,
        trip: Value,
        lr: (i64, i64),
        hr: (i64, i64),
        iv_range: (i64, i64),
    ) -> Result<bool, Fail> {
        let Some(plan) = self.m.block_plans.get(&(self.fn_idx, oi)) else {
            return Ok(false);
        };
        if plan.has_cast_to_i32 && !self.native_round {
            return Ok(false);
        }
        // An explicit fma() rounds once; without the instruction the block
        // path has no exact lowering (the scalar path refuses it too).
        if !self.native_fma
            && self.m.regions[body as usize].ops.iter().any(|&boi| {
                let bo = &self.m.ops[boi as usize];
                bo.kind == op::TERNARY && bo.sub == TERNARY_FMA && bo.aux & FMA_CONTRACTED == 0
            })
        {
            return Ok(false);
        }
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
                        .lower_for_block_reg_fused_small(body, iv_val, lo, trip, iv_range, plan);
                }
            }
            if !chunk_reduce {
                return self
                    .lower_for_block_reg_fused_small(body, iv_val, lo, trip, iv_range, plan);
            }
            return self.lower_for_block_reg_fused(body, iv_val, lo, trip, iv_range, plan);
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
        let mut shadow_idx: HashMap<(u32, u8), usize> = HashMap::default();
        for (idx, sw) in plan.shadow_writes.iter().enumerate() {
            shadow_idx.insert((sw.op_idx, sw.occ), idx);
        }
        let (stages, live_tiles, active_guards) =
            self.plan_block_simd_stages(&ops, iv_val, plan, &shadow_idx);

        // Allocate 64-lane aligned stack slots (512 bytes, 16-byte aligned)
        // ONLY for SSA values live across a stage boundary / TargetAdd / barrier.
        let mut val_slots: HashMap<u32, cranelift_codegen::ir::StackSlot> = HashMap::default();
        let alloc_tile = |b: &mut FunctionBuilder<'_>| stack_slot(b, 512);
        for &v in &plan.val_tiles {
            if live_tiles.contains(&v) {
                val_slots.insert(v, alloc_tile(&mut self.b));
            }
        }
        let unchecked_gathers = self.unchecked_table_gathers(body, &stages, &val_slots);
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

        // Precompute arm-guard finite checks and loop-invariant conditions once
        // before the block loop (matching stanlir_interp.cpp:3213-3220).
        let arm_ctx = (active_guards != 0).then(|| self.init_arm_guard_ctx(plan, active_guards));

        let allow_sub64 = block_n == 64;
        let cur_bn_var = allow_sub64.then(|| self.b.declare_var(I64));

        // Match the interpreter's exec_block_for i32 IV range gate so wrapped
        // i32 affine index arithmetic cannot saturate on out-of-i32 bounds.
        self.emit_i32_iv_range_gate(lo, trip, head, tail_check);

        // Loop header: run full block_n-lane blocks while rem >= block_n, plus
        // one sub-64 partial block of (rem & !3) lanes when block_n == 64,
        // done > 0, and rem >= 4 (matching stanlir_interp.cpp bit-for-bit).
        self.b.switch_to_block(head);
        let cur_rem = self.b.use_var(rem_var);
        let c_bn = self.iconst(block_n);
        let have_block = self
            .b
            .ins()
            .icmp(IntCC::SignedGreaterThanOrEqual, cur_rem, c_bn);
        if let Some(bn_var) = cur_bn_var {
            let set_full = self.b.create_block();
            let check_sub = self.b.create_block();
            let set_sub = self.b.create_block();
            self.b.ins().brif(have_block, set_full, &[], check_sub, &[]);

            self.b.switch_to_block(set_full);
            self.b.def_var(bn_var, c_bn);
            self.b.ins().jump(blk_body, &[]);

            self.b.switch_to_block(check_sub);
            let cur_done_h = self.b.use_var(done_var);
            let z_h = self.iconst(0);
            let did_full = self.b.ins().icmp(IntCC::SignedGreaterThan, cur_done_h, z_h);
            let c_4 = self.iconst(4);
            let ge_4 = self
                .b
                .ins()
                .icmp(IntCC::SignedGreaterThanOrEqual, cur_rem, c_4);
            let have_sub = self.b.ins().band(did_full, ge_4);
            self.b.ins().brif(have_sub, set_sub, &[], tail_check, &[]);

            self.b.switch_to_block(set_sub);
            let sub_n = self.b.ins().band_imm_s(cur_rem, !3i64);
            self.b.def_var(bn_var, sub_n);
            self.b.ins().jump(blk_body, &[]);
        } else {
            self.b
                .ins()
                .brif(have_block, blk_body, &[], tail_check, &[]);
        }

        // cur_bn-lane block body.
        self.b.switch_to_block(blk_body);
        let cur_bn = if let Some(bn_var) = cur_bn_var {
            self.b.use_var(bn_var)
        } else {
            self.iconst(block_n)
        };
        let cur_bytes = if allow_sub64 {
            self.b.ins().ishl_imm_s(cur_bn, 3)
        } else {
            self.iconst(block_bytes)
        };
        let cur_done = self.b.use_var(done_var);
        let base_iv = self.b.ins().iadd(lo, cur_done);

        // Hoist bounds checks for all contiguous affine Extract and outer
        // AdjAccum::Index ops at block start before any writes.
        self.emit_contig_block_checks(
            plan,
            base_iv,
            cur_bn,
            (!allow_sub64).then_some(block_n),
            cold_replay,
        );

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
            self.step_loop(cur_bytes, 16, &mut |l, boff| {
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
            for &ss in &shadow_slots {
                let sp = self.b.ins().stack_addr(PTR, ss, 0);
                self.step_loop(cur_bytes, 32, &mut |l, boff| {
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
            if active_guards != 0 {
                // Skipped SelectRoute ops do not write their mask tiles, so
                // zero them before the block (matches stanlir_interp.cpp:3229).
                for &opt_ms in &shadow_mask_slots {
                    if let Some(ms) = opt_ms {
                        let mp = self.b.ins().stack_addr(PTR, ms, 0);
                        self.step_loop(cur_bytes, 32, &mut |l, boff| {
                            let Ix::D(boff) = boff else { unreachable!() };
                            let p0 = l.b.ins().iadd(mp, boff);
                            l.b.ins().store(mem().with_aligned(true), viz, p0, 0);
                            l.b.ins().store(mem().with_aligned(true), viz, p0, 16);
                            Ok(())
                        })?;
                    }
                }
            }
        }

        // Lower each stage (fused register sub-loops and callout/guard barriers) over cur_bn lanes.
        let outer_unchecked = std::mem::replace(&mut self.unchecked_gathers, unchecked_gathers);
        let stages_start = self.b.func.dfg.num_insts();
        let emitted = self.emit_block_simd_stages(
            &stages,
            plan,
            arm_ctx.as_ref(),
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
            cur_bn,
            cur_bytes,
        );
        self.unchecked_gathers = outer_unchecked;
        emitted?;
        // The stages run again for every block, so a promoted accumulator
        // cell's variable is live across each call that they make: block
        // math, an AVX kernel, a pullback.
        let split = self.calls_since(stages_start);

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
            let (off_to_idx, dst_cells) = self.collect_shadow_dsts(plan)?;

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
                        .map(|&(tv, comp)| (l.block_simd_vec_src(tv, plan, &val_slots), comp))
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
                    let l_ok = l.b.ins().icmp(IntCC::SignedLessThan, l_cur, cur_bn);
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
                    // A promoted cell's variable lives across the calls of
                    // stages that make them: the lane loop then works on
                    // copies.
                    for &(c, ec) in &dst_cells {
                        let sv = l.b.declare_var(F64);
                        let s0 = l.ld_split(c, split);
                        l.b.def_var(sv, s0);
                        let ev = ec.map(|ecm| {
                            let v = l.b.declare_var(F64);
                            let e0 = l.ld_split(ecm, split);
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
                    let l_ok = l.b.ins().icmp(IntCC::SignedLessThan, l_cur, cur_bn);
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
                        l.st_split(c, sf, split);
                        if let (Some(ecm), Some(ev)) = (ec, ev) {
                            let ef = l.b.use_var(ev);
                            l.st_split(ecm, ef, split);
                        }
                    }
                }
            };

            if chunk_reduce {
                let do_chunk = self.b.create_block();
                let chunk_ok = self.b.create_block();
                let cold_scalar_flush = self.b.create_block();
                if allow_sub64 {
                    let c64 = self.iconst(64);
                    let is_full = self.b.ins().icmp(IntCC::Equal, cur_bn, c64);
                    self.b
                        .ins()
                        .brif(is_full, do_chunk, &[], cold_scalar_flush, &[]);
                } else {
                    self.b.set_cold_block(cold_scalar_flush);
                    self.b.ins().jump(do_chunk, &[]);
                }
                self.b.switch_to_block(do_chunk);
                let lp_init = has_targets.then(|| self.b.ins().load(F64, mem(), self.frame, lp_at));
                let lp_comp_init =
                    any_lp_comp.then(|| self.b.ins().load(F64, mem(), self.frame, comp_at));
                let target_sums: Vec<Value> = plan
                    .target_adds
                    .iter()
                    .map(|&(tv, _)| {
                        let src = self.block_simd_vec_src(tv, plan, &val_slots);
                        self.chunk_reduce_64_plain_src(src)
                    })
                    .collect();
                let sh_init: Vec<(Value, Option<Value>)> = dst_cells
                    .iter()
                    .map(|&(c, ec)| {
                        let s0 = self.ld(c, Ix::C(0));
                        let e0 = ec.map(|ecm| self.ld(ecm, Ix::C(0)));
                        (s0, e0)
                    })
                    .collect();
                let shadow_sums: Vec<Value> = (0..plan.shadow_writes.len())
                    .map(|k| {
                        let sp = self.b.ins().stack_addr(PTR, shadow_slots[k], 0);
                        self.chunk_reduce_64_plain_src(BlockVecSrc::Ptr(sp))
                    })
                    .collect();
                let folded = self.fold_chunk_reductions(
                    plan,
                    lp_init,
                    lp_comp_init,
                    &target_sums,
                    &off_to_idx,
                    sh_init,
                    &shadow_sums,
                    &shadow_any_taken,
                );
                self.b
                    .ins()
                    .brif(folded.all_fin, chunk_ok, &[], cold_scalar_flush, &[]);
                self.b.switch_to_block(chunk_ok);
                if let Some(lp_fin) = folded.lp_tent {
                    self.b.ins().store(mem(), lp_fin, self.frame, lp_at);
                }
                if let Some(c_fin) = folded.lp_comp_tent {
                    self.b.ins().store(mem(), c_fin, self.frame, comp_at);
                }
                for (di, &(c, ec)) in dst_cells.iter().enumerate() {
                    let (sf, ef_opt) = folded.sh_tent[di];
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

        // Cold scalar replay block: re-runs lanes [base_iv, base_iv + cur_bn) in
        // exact scalar trip order so the first failing lane throws its exact
        // error and leaves exact frame.lp.
        self.b.switch_to_block(cold_replay);
        let replay_base = self.b.use_var(done_var);
        let replay_lo = self.b.ins().iadd(lo, replay_base);
        let replay_n = if let Some(bn_var) = cur_bn_var {
            self.b.use_var(bn_var)
        } else {
            self.iconst(block_n)
        };
        self.emit_scalar_for_range(replay_lo, replay_n, body, iv_val, iv_range)?;
        self.b.ins().jump(blk_next, &[]);

        // Advance block counter.
        self.b.switch_to_block(blk_next);
        let d_now = self.b.use_var(done_var);
        let r_now = self.b.use_var(rem_var);
        let step_n = if let Some(bn_var) = cur_bn_var {
            self.b.use_var(bn_var)
        } else {
            self.iconst(block_n)
        };
        let d_next = self.b.ins().iadd(d_now, step_n);
        let r_next = self.b.ins().isub(r_now, step_n);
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
        self.sync_final_iv(lo, done_s, iv_val, iv_range);
        self.b.ins().jump(after, &[]);

        // Scalar epilogue for final trip % 64 lanes.
        self.b.switch_to_block(tail_blk);
        let done_t = self.b.use_var(done_var);
        let tail_lo = self.b.ins().iadd(lo, done_t);
        self.emit_scalar_for_range(tail_lo, rem_fin, body, iv_val, iv_range)?;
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
        self.emit_i32_iv_range_gate(lo, trip, size_chk, scalar_full);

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
        self.emit_scalar_for_range(lo, trip, body, iv_val, iv_range)?;
        self.b.ins().jump(after, &[]);

        // Prepare outer register-held accumulators and hoisted splats.
        self.b.switch_to_block(vec_prep);
        let accum = self.load_outer_accum_vars(plan)?;
        let zero_i = self.iconst(0);
        let viz = self.b.ins().splat(types::I64X2, zero_i);
        let consts = self.make_simd_consts(plan.uses_adj);
        let step01 = self.b.ins().insertlane(consts.zero_x2, consts.one_v, 1);

        // Map (op_idx, occ) -> (shadow_writes index k, compensated) so each op
        // gets its own 4xF64X2 chunk accumulator matching stanlir_interp.cpp.
        let mut op_to_sh: HashMap<(u32, u8), (usize, bool)> = HashMap::default();
        for (k, sw) in plan.shadow_writes.iter().enumerate() {
            op_to_sh.insert((sw.op_idx, sw.occ), (k, sw.compensated));
        }

        // Pre-compute base pointers at `lo` for contiguous Extract / AdjAccum::Index.
        let ops = self.m.regions[body as usize].ops.clone();
        let (extract_bases, index_bases) = self.precompute_affine_bases(&ops, plan, lo)?;

        // Chunk-local 4xF64X2 plain fadd rotating accumulators for ALL
        // target/shadow reductions, matching chunk_reduce_64_plain in
        // stanlir_interp.cpp bit-for-bit.
        let t_accs: Vec<[Variable; 4]> = (0..plan.target_adds.len())
            .map(|_| std::array::from_fn(|_| self.b.declare_var(F64X2)))
            .collect();
        let sh_accs: Vec<[Variable; 4]> = (0..plan.shadow_writes.len())
            .map(|_| std::array::from_fn(|_| self.b.declare_var(F64X2)))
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
        let c64_chk = self.iconst(64);
        self.emit_contig_block_checks(plan, base_iv, c64_chk, Some(64), cold_replay);

        let batch_reject = !plan.reject_ifs.is_empty()
            && !plan.has_adj_index
            && plan.target_adds.is_empty()
            && plan.shadow_writes.is_empty();
        let rej_accs: Option<[Variable; 4]> =
            batch_reject.then(|| std::array::from_fn(|_| self.b.declare_var(types::I64X2)));

        // Reset chunk accumulators to -0.0 (exact IEEE-754 additive identity).
        for acc in &t_accs {
            for &v in acc {
                self.b.def_var(v, consts.nz_x2);
            }
        }
        for acc in &sh_accs {
            for &v in acc {
                self.b.def_var(v, consts.nz_x2);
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

        // On AVX2 + FMA CPUs one kernel call runs the 64 lanes
        // (`avx_block.rs`); otherwise the F64X2 loop below does.
        let avx = self.avx_kernel(
            &hot_ops,
            plan,
            avx_block::Mode::Reg {
                iv_val,
                op_to_sh: &op_to_sh,
            },
        );
        let avx_used = avx.is_some();
        if let Some(kp) = avx {
            self.b.switch_to_block(inner_head);
            let ptrs: Vec<Value> = kp
                .ptrs
                .iter()
                .map(|p| match *p {
                    avx_block::PtrArg::Extract(oi) => {
                        self.b.ins().iadd(extract_bases[&oi], start_bo)
                    }
                    avx_block::PtrArg::Index(oi) => self.b.ins().iadd(index_bases[&oi], start_bo),
                    _ => unreachable!("register blocks use no tiles"),
                })
                .collect();
            let nb = self.iconst(512);
            let (slot, l) = self.avx_call(&kp, plan, &ptrs, nb, Some(base_f))?;
            let load_acc = |s: &mut Self, vars: &[Variable; 4], acc: u16| {
                for (q, &v) in vars.iter().enumerate() {
                    let x =
                        s.b.ins()
                            .stack_load(PTR, F64X2, slot, l.add_out(acc) + 16 * q as i32);
                    s.b.def_var(v, x);
                }
            };
            for (idx, &acc) in kp.targets.iter().enumerate() {
                load_acc(self, &t_accs[idx], acc);
            }
            for &(k, acc) in &kp.shadows {
                load_acc(self, &sh_accs[k], acc);
            }
            for &(k, o) in &kp.shadow_any {
                let m = self
                    .b
                    .ins()
                    .stack_load(PTR, types::I64X2, slot, l.or_out(o));
                self.b.def_var(sh_any[k].expect("a SELECT_ROUTE shadow"), m);
            }
            if let Some(o) = kp.fail {
                let m = self
                    .b
                    .ins()
                    .stack_load(PTR, types::I64X2, slot, l.or_out(o));
                let failed = self.any_mask_nonzero(m);
                let ok = self.b.create_block();
                self.b.ins().brif(failed, cold_replay, &[], ok, &[]);
                self.b.switch_to_block(ok);
            }
            self.b.ins().jump(chunk_commit, &[]);
        } else {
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
                    let mut storage = RegFusedStorage::new(
                        plan,
                        bo_lp,
                        iv_val,
                        iv_lane,
                        &extract_bases,
                        &index_bases,
                        &op_to_sh,
                        &mut outer_splats,
                        cold_replay,
                        rej_accs.map(|a| a[lp]),
                    );
                    let mut rmasks = HashMap::default();
                    self.emit_simd_lane_ops(&hot_ops, plan, &consts, &mut storage, &mut rmasks)?;
                    for (idx, &(v, _comp)) in storage.iter_targets.iter().enumerate() {
                        let a = self.b.use_var(t_accs[idx][lp]);
                        let ns = self.b.ins().fadd(a, v);
                        self.b.def_var(t_accs[idx][lp], ns);
                    }
                    for &(k, _comp, v, opt_mask) in &storage.iter_shadows {
                        let a = self.b.use_var(sh_accs[k][lp]);
                        let ns = self.b.ins().fadd(a, v);
                        self.b.def_var(sh_accs[k][lp], ns);
                        if let (Some(mask_v), Some(any_v)) = (opt_mask, sh_any[k]) {
                            let ca = self.b.use_var(any_v);
                            let na = self.b.ins().bor(ca, mask_v);
                            self.b.def_var(any_v, na);
                        }
                    }
                    iv_lane = self.b.ins().fadd(iv_lane, consts.two_x2);
                }
                let next_bo = self.b.ins().iadd_imm_s(cur_bo, 64);
                self.b.def_var(inner_bo_var, next_bo);
                self.b.def_var(iv_x2_var, iv_lane);
                self.b.ins().jump(inner_head, &[]);
            } else {
                let mut storage = RegFusedStorage::new(
                    plan,
                    cur_bo,
                    iv_val,
                    cur_iv_x2,
                    &extract_bases,
                    &index_bases,
                    &op_to_sh,
                    &mut outer_splats,
                    cold_replay,
                    rej_accs.map(|a| a[0]),
                );
                let mut rmasks = HashMap::default();
                self.emit_simd_lane_ops(&hot_ops, plan, &consts, &mut storage, &mut rmasks)?;

                // Rotate 4xF64X2 plain fadd chunk accumulators for TargetAdds and ShadowWrites.
                for (idx, &(v, _comp)) in storage.iter_targets.iter().enumerate() {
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
                for &(k, _comp, v, opt_mask) in &storage.iter_shadows {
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
                let next_iv = self.b.ins().fadd(cur_iv_x2, consts.two_x2);
                self.b.def_var(inner_bo_var, next_bo);
                self.b.def_var(iv_x2_var, next_iv);
                self.b.ins().jump(inner_head, &[]);
            }
        }
        let rej_accs = if avx_used { None } else { rej_accs };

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
            let failed = self.any_mask_nonzero(r_all);
            let ok = self.b.create_block();
            self.b.ins().brif(failed, cold_replay, &[], ok, &[]);
            self.b.switch_to_block(ok);
        }
        let target_sums: Vec<Value> = t_accs
            .iter()
            .map(|&acc| {
                let s0 = self.b.use_var(acc[0]);
                let s1 = self.b.use_var(acc[1]);
                let s2 = self.b.use_var(acc[2]);
                let s3 = self.b.use_var(acc[3]);
                self.combine_plain_4x2(s0, s1, s2, s3)
            })
            .collect();
        let shadow_sums: Vec<Value> = sh_accs
            .iter()
            .map(|&acc| {
                let s0 = self.b.use_var(acc[0]);
                let s1 = self.b.use_var(acc[1]);
                let s2 = self.b.use_var(acc[2]);
                let s3 = self.b.use_var(acc[3]);
                self.combine_plain_4x2(s0, s1, s2, s3)
            })
            .collect();
        let lp_init = accum.lp.map(|(_, v)| self.b.use_var(v));
        let lp_comp_init = accum.lp_comp.map(|(_, v)| self.b.use_var(v));
        let sh_init: Vec<(Value, Option<Value>)> = accum
            .shadows
            .iter()
            .map(|&(_, _, sv, ev)| (self.b.use_var(sv), ev.map(|v| self.b.use_var(v))))
            .collect();
        let folded = self.fold_chunk_reductions(
            plan,
            lp_init,
            lp_comp_init,
            &target_sums,
            &accum.sh_off_idx,
            sh_init,
            &shadow_sums,
            &sh_any,
        );
        let commit_ok = self.b.create_block();
        let cold_overflow_replay = plan.has_adj_index.then(|| {
            let b = self.b.create_block();
            self.b.set_cold_block(b);
            b
        });
        let overflow_target = cold_overflow_replay.unwrap_or(cold_replay);
        self.b
            .ins()
            .brif(folded.all_fin, commit_ok, &[], overflow_target, &[]);
        self.b.switch_to_block(commit_ok);
        if let (Some((_, lp_var)), Some(lp_n)) = (accum.lp, folded.lp_tent) {
            self.b.def_var(lp_var, lp_n);
        }
        if let (Some((_, lp_comp_var)), Some(c_n)) = (accum.lp_comp, folded.lp_comp_tent) {
            self.b.def_var(lp_comp_var, c_n);
        }
        for (di, &(_, _, sv, ev)) in accum.shadows.iter().enumerate() {
            let (sf, ef_opt) = folded.sh_tent[di];
            self.b.def_var(sv, sf);
            if let (Some(ev), Some(ef)) = (ev, ef_opt) {
                self.b.def_var(ev, ef);
            }
        }
        self.b.ins().jump(chunk_next, &[]);

        // Cold replay blocks: flush pre-chunk outer accumulators, replay 64
        // trips in exact scalar order (skipping AdjAccum::Index on overflow
        // replay when inner_body already ran it), and reload outer accumulators.
        let mut emit_chunk_replay = |blk: Block, skip_adj_index: bool| -> Result<(), Fail> {
            self.b.switch_to_block(blk);
            accum.flush(self);
            let replay_done = self.b.use_var(done_var);
            let replay_lo = self.b.ins().iadd(lo, replay_done);
            let c64_r = self.iconst(64);
            let prev_skip = self.skip_adj_index;
            if skip_adj_index {
                self.skip_adj_index = true;
            }
            let res = self.emit_scalar_for_range(replay_lo, c64_r, body, iv_val, iv_range);
            self.skip_adj_index = prev_skip;
            res?;
            accum.reload(self);
            self.b.ins().jump(chunk_next, &[]);
            Ok(())
        };
        if let Some(ov_blk) = cold_overflow_replay {
            emit_chunk_replay(ov_blk, true)?;
        }
        emit_chunk_replay(cold_replay, false)?;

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
        accum.flush(self);
        let rem_fin = self.b.use_var(rem_var);
        let has_tail = self.b.ins().icmp(IntCC::SignedGreaterThan, rem_fin, zero_i);
        self.b.ins().brif(has_tail, tail_blk, &[], sync_iv, &[]);

        // Scalar epilogue for trailing trip % 64 lanes (matches interpreter).
        self.b.switch_to_block(tail_blk);
        let done_t = self.b.use_var(done_var);
        let tail_lo = self.b.ins().iadd(lo, done_t);
        self.emit_scalar_for_range(tail_lo, rem_fin, body, iv_val, iv_range)?;
        self.b.ins().jump(after, &[]);

        // Update iv_val to lo + done - 1 when trip is a non-zero multiple of 64.
        self.b.switch_to_block(sync_iv);
        let done_s = self.b.use_var(done_var);
        self.sync_final_iv(lo, done_s, iv_val, iv_range);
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
            let ok = self.b.create_block();
            self.emit_i32_iv_range_gate(lo, pairs, ok, scalar_full);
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
        self.emit_scalar_for_range(lo, trip, body, iv_val, iv_range)?;
        self.b.ins().jump(after, &[]);

        // Prepare register-held accumulators and hoisted splats.
        self.b.switch_to_block(vec_prep);
        let accum = self.load_outer_accum_vars(plan)?;
        let mut op_to_sh: HashMap<(u32, u8), (usize, bool)> = HashMap::default();
        for sw in &plan.shadow_writes {
            op_to_sh.insert(
                (sw.op_idx, sw.occ),
                (accum.sh_off_idx[&sw.adj_off], sw.compensated),
            );
        }

        // Pre-compute base pointers for contiguous Extract / AdjAccum::Index.
        let ops = self.m.regions[body as usize].ops.clone();
        let (extract_bases, index_bases) = self.precompute_affine_bases(&ops, plan, lo)?;

        let consts = self.make_simd_consts(plan.uses_adj);
        let k_var = self.b.declare_var(I64);
        let iv_x2_var = self.b.declare_var(F64X2);
        let lo_f = self.i_to_f(lo);
        let pairs_bytes = self.b.ins().ishl_imm_s(pairs, 3);
        // A body with no reductions and no checks runs its whole groups of
        // 4 lanes in one AVX kernel call (`avx_block.rs`); the pair loop
        // below runs the rest. Lanes are independent here, so the split
        // changes no bits.
        let avx = if plan.target_adds.is_empty() && plan.shadow_writes.is_empty() {
            self.avx_kernel(
                &ops,
                plan,
                avx_block::Mode::Reg {
                    iv_val,
                    op_to_sh: &op_to_sh,
                },
            )
            .filter(|kp| kp.fail.is_none() && kp.k.n_add == 0 && kp.k.n_or == 0)
        } else {
            None
        };
        let start_bo = if let Some(kp) = avx {
            let ptrs: Vec<Value> = kp
                .ptrs
                .iter()
                .map(|p| match *p {
                    avx_block::PtrArg::Extract(oi) => extract_bases[&oi],
                    avx_block::PtrArg::Index(oi) => index_bases[&oi],
                    _ => unreachable!("register blocks use no tiles"),
                })
                .collect();
            let quad_bytes = self.b.ins().band_imm_s(pairs_bytes, !31);
            self.avx_call(&kp, plan, &ptrs, quad_bytes, Some(lo_f))?;
            quad_bytes
        } else {
            zero_i
        };
        self.b.def_var(k_var, start_bo);
        let first_f = if start_bo == zero_i {
            lo_f
        } else {
            let start_lanes = self.b.ins().ushr_imm_s(start_bo, 3);
            let start_f = self.i_to_f(start_lanes);
            self.b.ins().fadd(lo_f, start_f)
        };
        let vlo = self.b.ins().splat(F64X2, first_f);
        let step01 = self.b.ins().insertlane(consts.zero_x2, consts.one_v, 1);
        let iv0 = self.b.ins().fadd(vlo, step01);
        self.b.def_var(iv_x2_var, iv0);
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
        let mut outer_splats: HashMap<u32, Value> = HashMap::default();
        let mut storage = RegFusedStorage::new(
            plan,
            cur_bo,
            iv_val,
            cur_iv_x2,
            &extract_bases,
            &index_bases,
            &op_to_sh,
            &mut outer_splats,
            cold_replay,
            None,
        );
        let mut rmasks = HashMap::default();
        self.emit_simd_lane_ops(&ops, plan, &consts, &mut storage, &mut rmasks)?;

        // Commit this iteration's TargetAdds in exact trip order.
        if !storage.iter_targets.is_empty() {
            let lp_var = accum.lp.unwrap().1;
            for lane in 0..2u8 {
                for &(v, comp) in &storage.iter_targets {
                    let x = self.b.ins().extractlane(v, lane);
                    let s = self.b.use_var(lp_var);
                    if comp {
                        let lp_comp_var = accum.lp_comp.unwrap().1;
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
            for &(si, comp, v, opt_mask) in &storage.iter_shadows {
                let (_, _, sv, ev) = accum.shadows[si];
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
        let next_iv = self.b.ins().fadd(cur_iv_x2, consts.two_x2);
        self.b.def_var(k_var, next_bo);
        self.b.def_var(iv_x2_var, next_iv);
        self.b.ins().jump(vec_head, &[]);

        // Cold replay block: flush prior iterations' register accumulators, then
        // replay the failing 2 lanes [lo + k, lo + k + 2) in exact scalar order.
        self.b.switch_to_block(cold_replay);
        accum.flush(self);
        let fail_bo = self.b.use_var(k_var);
        let fail_k = self.b.ins().ushr_imm_s(fail_bo, 3);
        let fail_lo = self.b.ins().iadd(lo, fail_k);
        let c2 = self.iconst(2);
        self.emit_scalar_for_range(fail_lo, c2, body, iv_val, iv_range)?;
        self.b.ins().jump(after, &[]);

        // Loop exit: store register accumulators ONCE to frame memory.
        self.b.switch_to_block(vec_done);
        accum.flush(self);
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
        self.sync_final_iv(lo, pairs, iv_val, iv_range);
        self.b.ins().jump(after, &[]);

        self.b.switch_to_block(after);
        Ok(true)
    }

    /// Unified `F64X2` lane op emitter shared by register-fused (`RegFusedStorage`)
    /// and tile-stage (`TileStageStorage`) lowering paths.
    fn emit_simd_lane_ops<S: SimdLaneStorage>(
        &mut self,
        ops: &[u32],
        plan: &BlockSimdPlan,
        c: &SimdConsts,
        st: &mut S,
        rmasks: &mut HashMap<u32, Value>,
    ) -> Result<(), Fail> {
        macro_rules! get_mask {
            ($v:expr) => {{
                let vv = $v;
                if let Some(&m) = rmasks.get(&vv) {
                    m
                } else {
                    let fv = st.get_val(self, vv);
                    self.b.ins().fcmp(FloatCC::NotEqual, fv, c.zero_x2)
                }
            }};
        }
        for &oi in ops {
            let o = self.m.ops[oi as usize];
            match o.kind {
                op::CONST | op::YIELD => {}
                op::TARGET_ADD => {
                    if st.tracks_target_add() {
                        let v = st.get_val(self, self.m.input(&o, 0));
                        st.on_target_add(v, o.flags & K_COMPENSATED != 0);
                    }
                }
                op::EXTRACT => {
                    let v = st.load_extract(self, oi);
                    st.put_val(self, self.m.output(&o, 0), v);
                }
                op::UNARY => {
                    let x = self.m.input(&o, 0);
                    let y = self.m.output(&o, 0);
                    if o.sub == un::NOT {
                        let m = get_mask!(x);
                        let nm = self.b.ins().bnot(m);
                        rmasks.insert(y, nm);
                        let yv = self.simd_bitselect(nm, c.one_x2, c.zero_x2);
                        st.put_val(self, y, yv);
                    } else {
                        let xv = st.get_val(self, x);
                        let yv = match o.sub {
                            un::NEG => self.b.ins().fneg(xv),
                            un::INEG => self.simd_i32_neg(xv),
                            un::FABS => self.b.ins().fabs(xv),
                            un::SQRT => self.b.ins().sqrt(xv),
                            un::SQUARE => self.b.ins().fmul(xv, xv),
                            un::INV => self.b.ins().fdiv(c.one_x2, xv),
                            _ => unreachable!(),
                        };
                        st.put_val(self, y, yv);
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
                        let yv = self.simd_bitselect(m, c.one_x2, c.zero_x2);
                        st.put_val(self, y, yv);
                    } else {
                        let av = st.get_val(self, a);
                        let bv = st.get_val(self, b);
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
                        st.put_val(self, y, yv);
                    }
                }
                op::TERNARY => {
                    let mut av = st.get_val(self, self.m.input(&o, 0));
                    let bv = st.get_val(self, self.m.input(&o, 1));
                    let mut cv = st.get_val(self, self.m.input(&o, 2));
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
                    st.put_val(self, self.m.output(&o, 0), yv);
                }
                op::CMP => {
                    let av = st.get_val(self, self.m.input(&o, 0));
                    let bv = st.get_val(self, self.m.input(&o, 1));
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
                    let yv = self.simd_bitselect(m, c.one_x2, c.zero_x2);
                    st.put_val(self, y, yv);
                }
                op::SELECT => {
                    let m = get_mask!(self.m.input(&o, 0));
                    let tv = st.get_val(self, self.m.input(&o, 1));
                    let fv = st.get_val(self, self.m.input(&o, 2));
                    let yv = self.simd_bitselect(m, tv, fv);
                    st.put_val(self, self.m.output(&o, 0), yv);
                }
                op::CAST => {
                    let xv = st.get_val(self, self.m.input(&o, 0));
                    let y = self.m.output(&o, 0);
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
                            st.on_cast_to_i32_check(self, bad);
                            self.b.ins().trunc(xv)
                        }
                        CAST_TO_I1 => {
                            let m = self.b.ins().fcmp(FloatCC::NotEqual, xv, c.zero_x2);
                            rmasks.insert(y, m);
                            self.simd_bitselect(m, c.one_x2, c.zero_x2)
                        }
                        _ => unreachable!(),
                    };
                    st.put_val(self, y, yv);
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
                        st.on_reject_if(self, m);
                    } else {
                        let rt = self.m.region_of(&o, 0);
                        let re = self.m.region_of(&o, 1);
                        let tops = self.m.regions[rt as usize].ops.clone();
                        let eops = self.m.regions[re as usize].ops.clone();
                        self.emit_simd_lane_ops(&tops, plan, c, st, rmasks)?;
                        self.emit_simd_lane_ops(&eops, plan, c, st, rmasks)?;
                        let Some(&yt_oi) = tops.last() else {
                            return bad(oi, &o, "block plan pure If then-arm is empty");
                        };
                        let Some(&ye_oi) = eops.last() else {
                            return bad(oi, &o, "block plan pure If else-arm is empty");
                        };
                        let yt = self.m.ops[yt_oi as usize];
                        let ye = self.m.ops[ye_oi as usize];
                        let m = get_mask!(cond_v);
                        for k in 0..o.n_out as usize {
                            let tv = st.get_val(self, self.m.input(&yt, k));
                            let ev = st.get_val(self, self.m.input(&ye, k));
                            let yv = self.simd_bitselect(m, tv, ev);
                            st.put_val(self, self.m.output(&o, k), yv);
                        }
                    }
                }
                op::ADJ_ZERO => {
                    let off = self.adj_offset(self.m.input(&o, 0)).unwrap();
                    st.zero_cell(self, off, c.zero_x2);
                }
                op::ADJ_READ => {
                    let off = self.adj_offset(self.m.input(&o, 0)).unwrap();
                    let cv = st.load_cell(self, off, c.zero_x2);
                    st.put_val(self, self.m.output(&o, 0), cv);
                }
                op::ADJ_ACCUM => {
                    let dst = |l: &Self, occ: u8, v: u32| AdjDst {
                        oi,
                        occ,
                        off: l.adj_offset(v).unwrap(),
                    };
                    match o.sub {
                        adj::WHOLE => {
                            let d = dst(self, 0, self.m.input(&o, 0));
                            let vv = st.get_val(self, self.m.input(&o, 1));
                            st.accum_cell(self, d, vv, false, c.zero_x2);
                        }
                        adj::ASSIGN => {
                            let d = dst(self, 0, self.m.input(&o, 0));
                            let vv = st.get_val(self, self.m.input(&o, 1));
                            st.write_cell(self, d, vv);
                        }
                        adj::LP => {
                            let d = dst(self, 0, self.m.input(&o, 0));
                            st.accum_lp(self, d, c.lp_seed_x2.unwrap(), c.zero_x2);
                        }
                        adj::SELECT_ROUTE => {
                            let d = dst(self, 0, self.m.input(&o, 0));
                            let cv = st.get_val(self, self.m.input(&o, 1));
                            let sv = st.get_val(self, self.m.input(&o, 2));
                            let cc = if o.aux != 0 {
                                FloatCC::NotEqual
                            } else {
                                FloatCC::Equal
                            };
                            let m = self.b.ins().fcmp(cc, cv, c.zero_x2);
                            // Untaken lanes add -0.0, preserving every cell bit
                            // (scalar code does not write it at all).
                            let delta = self.simd_bitselect(m, sv, c.nz_x2);
                            st.accum_select_route(self, d, delta, m, c.zero_x2);
                        }
                        adj::INDEX => {
                            let vv = st.get_val(self, self.m.input(&o, 1));
                            st.accum_index(self, oi, vv);
                        }
                        adj::UNARY_RULE => {
                            let (dst_v, x, y, seed) = (
                                self.m.input(&o, 0),
                                self.m.input(&o, 1),
                                self.m.input(&o, 2),
                                self.m.input(&o, 3),
                            );
                            let d_dst = dst(self, 0, dst_v);
                            let uop = (o.aux & 0xFFFF) as u16;
                            if !un::has_pullback(uop) {
                                continue;
                            }
                            let t = st.get_val(self, seed);
                            match uop {
                                un::NEG => st.accum_cell(self, d_dst, t, true, c.zero_x2),
                                un::EXP => {
                                    let yv = st.get_val(self, y);
                                    let d = self.b.ins().fmul(t, yv);
                                    st.accum_cell(self, d_dst, d, false, c.zero_x2);
                                }
                                un::LOG => {
                                    let xv = st.get_val(self, x);
                                    let d = self.b.ins().fdiv(t, xv);
                                    st.accum_cell(self, d_dst, d, false, c.zero_x2);
                                }
                                un::LOG1P => {
                                    let xv = st.get_val(self, x);
                                    let den = self.b.ins().fadd(c.one_x2, xv);
                                    let d = self.b.ins().fdiv(t, den);
                                    st.accum_cell(self, d_dst, d, false, c.zero_x2);
                                }
                                un::LOG1M => {
                                    let xv = st.get_val(self, x);
                                    let den = self.b.ins().fsub(xv, c.one_x2);
                                    let d = self.b.ins().fdiv(t, den);
                                    st.accum_cell(self, d_dst, d, false, c.zero_x2);
                                }
                                un::SQRT => {
                                    let yv = st.get_val(self, y);
                                    let nz = self.b.ins().fcmp(FloatCC::NotEqual, yv, c.zero_x2);
                                    let den = self.b.ins().fmul(c.two_x2, yv);
                                    let q = self.b.ins().fdiv(t, den);
                                    let d = self.simd_bitselect(nz, q, c.zero_x2);
                                    st.accum_cell(self, d_dst, d, false, c.zero_x2);
                                }
                                un::SQUARE => {
                                    let xv = st.get_val(self, x);
                                    let t2 = self.b.ins().fmul(t, c.two_x2);
                                    let d = self.b.ins().fmul(t2, xv);
                                    st.accum_cell(self, d_dst, d, false, c.zero_x2);
                                }
                                un::INV => {
                                    let xv = st.get_val(self, x);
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
                                    st.accum_cell(self, d_dst, d, false, c.zero_x2);
                                }
                                un::FABS => {
                                    let xv = st.get_val(self, x);
                                    let nan = self.b.ins().fcmp(FloatCC::Unordered, xv, xv);
                                    let pos =
                                        self.b.ins().fcmp(FloatCC::GreaterThan, xv, c.zero_x2);
                                    let neg = self.b.ins().fcmp(FloatCC::LessThan, xv, c.zero_x2);
                                    let nt = self.b.ins().fneg(t);
                                    let d = self.simd_bitselect(neg, nt, c.zero_x2);
                                    let d = self.simd_bitselect(pos, t, d);
                                    st.accum_fabs(self, d_dst, d, nan, xv, c.zero_x2);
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
                            let bop = (o.aux & 0xFFFF) as u16;
                            if !matches!(
                                bop,
                                bin::ADD | bin::SUB | bin::MUL | bin::DIV | bin::MULTIPLY_LOG
                            ) {
                                continue;
                            }
                            let da_dst = ((o.aux >> 16) & 1 != 0).then(|| dst(self, 0, da));
                            let db_dst = ((o.aux >> 17) & 1 != 0).then(|| dst(self, 1, db));
                            if bop == bin::MULTIPLY_LOG && da_dst.is_some() {
                                continue;
                            }
                            let t = st.get_val(self, seed);
                            match bop {
                                bin::MULTIPLY_LOG => {
                                    if let Some(d_dst) = db_dst {
                                        let av = st.get_val(self, a);
                                        let bv = st.get_val(self, b);
                                        let ta = self.b.ins().fmul(t, av);
                                        let d = self.b.ins().fdiv(ta, bv);
                                        st.accum_cell(self, d_dst, d, false, c.zero_x2);
                                    }
                                }
                                bin::ADD => {
                                    if let Some(d) = da_dst {
                                        st.accum_cell(self, d, t, false, c.zero_x2);
                                    }
                                    if let Some(d) = db_dst {
                                        st.accum_cell(self, d, t, false, c.zero_x2);
                                    }
                                }
                                bin::SUB => {
                                    if let Some(d) = da_dst {
                                        st.accum_cell(self, d, t, false, c.zero_x2);
                                    }
                                    if let Some(d) = db_dst {
                                        st.accum_cell(self, d, t, true, c.zero_x2);
                                    }
                                }
                                bin::MUL => {
                                    if let Some(d_dst) = da_dst {
                                        let bv = st.get_val(self, b);
                                        let d = self.b.ins().fmul(t, bv);
                                        st.accum_cell(self, d_dst, d, false, c.zero_x2);
                                    }
                                    if let Some(d_dst) = db_dst {
                                        let av = st.get_val(self, a);
                                        let d = self.b.ins().fmul(t, av);
                                        st.accum_cell(self, d_dst, d, false, c.zero_x2);
                                    }
                                }
                                bin::DIV => {
                                    let bv = st.get_val(self, b);
                                    let da_ = self.b.ins().fdiv(t, bv);
                                    if let Some(d_dst) = da_dst {
                                        st.accum_cell(self, d_dst, da_, false, c.zero_x2);
                                    }
                                    if let Some(d_dst) = db_dst {
                                        let db_ = if o.law == DIV_SAFE_GROUPING {
                                            let yv = st.get_val(self, y);
                                            let ny = self.b.ins().fneg(yv);
                                            self.b.ins().fmul(ny, da_)
                                        } else {
                                            let av = st.get_val(self, a);
                                            let b2 = self.b.ins().fmul(bv, bv);
                                            let ab2 = self.b.ins().fabs(b2);
                                            let fin =
                                                self.b.ins().fcmp(FloatCC::LessThan, ab2, c.inf_x2);
                                            let nz =
                                                self.b.ins().fcmp(FloatCC::NotEqual, b2, c.zero_x2);
                                            let ok = self.b.ins().band(fin, nz);
                                            let ua = self.b.ins().fmul(t, av);
                                            let nua = self.b.ins().fneg(ua);
                                            let p1 = self.b.ins().fdiv(nua, b2);
                                            let nda = self.b.ins().fneg(da_);
                                            let ab = self.b.ins().fdiv(av, bv);
                                            let p2 = self.b.ins().fmul(nda, ab);
                                            self.simd_bitselect(ok, p1, p2)
                                        };
                                        st.accum_cell(self, d_dst, db_, false, c.zero_x2);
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
                            let neg_p = o.aux & RULE_NEG_PRODUCT != 0;
                            let neg_c = o.aux & RULE_NEG_ADDEND != 0;
                            let t = st.get_val(self, seed);
                            let tp = if neg_p { self.b.ins().fneg(t) } else { t };
                            if (o.aux >> 16) & 1 != 0 {
                                let d_dst = dst(self, 0, da);
                                let bv = st.get_val(self, b);
                                let d = self.b.ins().fmul(tp, bv);
                                st.accum_cell(self, d_dst, d, false, c.zero_x2);
                            }
                            if (o.aux >> 17) & 1 != 0 {
                                let d_dst = dst(self, 1, db);
                                let av = st.get_val(self, a);
                                let d = self.b.ins().fmul(tp, av);
                                st.accum_cell(self, d_dst, d, false, c.zero_x2);
                            }
                            if (o.aux >> 18) & 1 != 0 {
                                let d_dst = dst(self, 2, dc);
                                st.accum_cell(self, d_dst, t, neg_c, c.zero_x2);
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

    pub(super) fn adj_offset(&self, v: u32) -> Option<i64> {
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
        nbytes: Value,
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
            op::UNARY => matches!(
                o.sub,
                un::NEG | un::INEG | un::FABS | un::SQRT | un::SQUARE | un::INV | un::NOT
            ),
            op::BINARY => {
                block_callout::binary_fn_id(o.sub).is_none() && !Self::binary_lane_call(o.sub)
            }
            op::TERNARY | op::CMP | op::SELECT | op::ADJ_ZERO | op::ADJ_READ => true,
            op::CAST => o.sub != CAST_TO_I32,
            op::EXTRACT => plan.affine_iv.contains_key(&self.m.input(o, 1)),
            op::IF => o.n_out > 0,
            op::ADJ_ACCUM => match o.sub {
                adj::WHOLE | adj::ASSIGN | adj::LP | adj::SELECT_ROUTE | adj::TERNARY_RULE => true,
                adj::BINARY_RULE => {
                    let bop = (o.aux & 0xFFFF) as u16;
                    let act_a = (o.aux >> 16) & 1 != 0;
                    !Self::binary_lane_call(bop) || (bop == bin::MULTIPLY_LOG && !act_a)
                }
                adj::INDEX => plan.affine_iv.contains_key(&self.m.input(o, 2)),
                adj::UNARY_RULE => matches!(
                    (o.aux & 0xFFFF) as u16,
                    un::NEG
                        | un::EXP
                        | un::LOG
                        | un::LOG1P
                        | un::LOG1M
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
                ),
                _ => false,
            },
            _ => false,
        }
    }

    /// Binary ops that a block runs as one scalar call per lane, value and
    /// pullback (`binary_lane_call_ok` in stanlir_block_plan.hpp).
    fn binary_lane_call(sub: u16) -> bool {
        matches!(
            sub,
            bin::POW
                | bin::FMAX
                | bin::FMIN
                | bin::LOG_SUM_EXP
                | bin::LOG_DIFF_EXP
                | bin::MULTIPLY_LOG
        )
    }

    /// One lane of a unary op that has no BLOCK_* callout: the call that the
    /// scalar path (`ops.rs`) makes, so the block gives the scalar bits.
    fn lane_unary_call(&mut self, sub: u16, aux: u32, xs: Value) -> Value {
        let fid = match sub {
            un::SIN => Some(fns::SIN),
            un::COS => Some(fns::COS),
            un::TAN => Some(fns::TAN),
            un::TANH => Some(fns::TANH),
            un::ATAN => Some(fns::ATAN),
            un::ERF => Some(fns::ERF),
            un::ERFC => Some(fns::ERFC),
            un::EXPM1 => Some(fns::EXPM1),
            _ => None,
        };
        match fid {
            Some(f) => self.call_un(f, xs),
            None => {
                let code = sub as i64 | ((aux as i64 & 0xFFFF) << 16);
                self.call_value(fns::UNARY_VALUE, code, &[xs])
            }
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

    /// The indirect Extract barriers of a SIMD block over `body` whose index
    /// needs no range or integrality check, given that the index range from
    /// `SlotFacts::table_reads` fits the gathered base. The index must be a
    /// tile of this block (in `val_slots`) that an Extract from a Const table
    /// of integers wrote in an earlier stage that no arm guard skips, and no
    /// other op or region argument in `body` may write it. Then every lane of
    /// the tile holds an element of the table for the current trip: the
    /// stages run over the same lanes, every lane is a real trip (the scalar
    /// epilogue runs the rest), and a failed read of the table branches to
    /// cold_replay before the gather runs. An index read from its frame slot
    /// does not qualify: SLR1 lets the slots of different values overlap, so
    /// a write through another value can change that slot.
    fn unchecked_table_gathers(
        &self,
        body: u32,
        stages: &[GuardedStage],
        val_slots: &HashMap<u32, cranelift_codegen::ir::StackSlot>,
    ) -> HashSet<u32> {
        /// Counts the writers in region `r` of each value; false if it could
        /// not see every region (too deep or out of range), so the counts
        /// may miss a writer.
        fn count_writers(m: &Module, r: u32, n: &mut HashMap<u32, u32>, depth: u32) -> bool {
            if r as usize >= m.regions.len() || depth >= MAX_DEPTH {
                return false;
            }
            for &a in &m.regions[r as usize].args {
                *n.entry(a).or_insert(0) += 2;
            }
            for &oi in &m.regions[r as usize].ops {
                let Some(o) = m.ops.get(oi as usize) else {
                    return false;
                };
                for k in 0..o.n_out as usize {
                    *n.entry(m.output(o, k)).or_insert(0) += 1;
                }
                for k in 0..o.n_regions as usize {
                    if !count_writers(m, m.region_of(o, k), n, depth + 1) {
                        return false;
                    }
                }
            }
            true
        }
        let mut writers: HashMap<u32, u32> = HashMap::default();
        if !count_writers(self.m, body, &mut writers, 0) {
            // Every gather keeps its checks.
            return HashSet::default();
        }
        let mut ready: HashSet<u32> = HashSet::default();
        let mut out: HashSet<u32> = HashSet::default();
        for gs in stages {
            let ops: &[u32] = match &gs.kind {
                SimdStage::Run(run_ops) => run_ops,
                SimdStage::Barrier(oi) => std::slice::from_ref(oi),
            };
            for &oi in ops {
                let o = &self.m.ops[oi as usize];
                if o.kind != op::EXTRACT || o.n_in != 2 || o.n_out != 1 {
                    continue;
                }
                let (base, y) = (self.m.input(o, 0), self.m.output(o, 0));
                if matches!(gs.kind, SimdStage::Barrier(_)) && ready.contains(&self.m.input(o, 1)) {
                    out.insert(oi);
                }
                if gs.guard_mask == 0
                    && self.facts.consts.contains_key(&base)
                    && self.facts.table_reads.contains_key(&y)
                    && writers.get(&y) == Some(&1)
                    && val_slots.contains_key(&y)
                {
                    ready.insert(y);
                }
            }
        }
        out
    }

    /// Partition body ops into fuseable register runs separated by barriers
    /// (`BLOCK_*` callouts, `CAST_TO_I32`, indirect `EXTRACT`, `CHECK_INDEX`,
    /// reject-only `IF`, `LGAMMA`/`LOG1P_EXP` pullbacks) and uniform-arm guard
    /// boundaries, and compute the exact subset of `plan.val_tiles` that must
    /// materialize into 512-byte stack tiles.
    fn plan_block_simd_stages(
        &self,
        ops: &[u32],
        iv_val: u32,
        plan: &BlockSimdPlan,
        shadow_idx: &HashMap<(u32, u8), usize>,
    ) -> (Vec<GuardedStage>, HashSet<u32>, u32) {
        // Activate an arm-guard bit when it skips at least one Barrier (callout
        // op like sin/cos/exp/log/pow/erfc) OR at least 6 ops (e.g. a multi-op
        // arithmetic/SelectRoute arm like skew_normal). Tiny arithmetic-only
        // guards add more loop/tile overhead than they save.
        let mut guard_ops = [0u32; 16];
        let mut active_guards: u32 = 0;
        for sk in &plan.arm_skips {
            if sk.guard >= 16 || (sk.guard as usize) >= plan.arm_guards.len() {
                continue;
            }
            guard_ops[sk.guard as usize] += 1;
            if !self.is_fuseable_simd_op(sk.op_idx, plan) {
                active_guards |= 1u32 << sk.guard;
            }
        }
        for (gi, &cnt) in guard_ops.iter().enumerate() {
            if cnt >= 10 {
                active_guards |= 1u32 << gi;
            }
        }
        let mut op_guards: HashMap<u32, u32> = HashMap::default();
        let mut op_fills: HashMap<u32, Vec<(usize, u32, f64)>> = HashMap::default();
        if active_guards != 0 {
            for sk in &plan.arm_skips {
                if sk.guard >= 16 || ((active_guards >> sk.guard) & 1) == 0 {
                    continue;
                }
                *op_guards.entry(sk.op_idx).or_insert(0) |= 1u32 << sk.guard;
                if sk.fill_mask != 0 {
                    let entry = op_fills.entry(sk.op_idx).or_default();
                    for k in 0..3u8 {
                        if ((sk.fill_mask >> k) & 1) != 0 {
                            if let Some(&sh_k) = shadow_idx.get(&(sk.op_idx, k)) {
                                entry.push((sh_k, sk.guard, sk.fill[k as usize]));
                            }
                        }
                    }
                }
            }
        }

        let mut stages: Vec<GuardedStage> = Vec::new();
        let mut cur_run: Vec<u32> = Vec::new();
        let mut cur_guard: u32 = 0;
        let mut cur_fills: Vec<(usize, u32, f64)> = Vec::new();
        let flush_run = |cur: &mut Vec<u32>,
                         cg: &mut u32,
                         cf: &mut Vec<(usize, u32, f64)>,
                         stages: &mut Vec<GuardedStage>,
                         ops_slice: &[Op]| {
            let has_work = cur.iter().any(|&oi| {
                !matches!(
                    ops_slice[oi as usize].kind,
                    op::CONST | op::YIELD | op::TARGET_ADD
                )
            });
            if has_work {
                stages.push(GuardedStage {
                    guard_mask: *cg,
                    fills: std::mem::take(cf),
                    kind: SimdStage::Run(std::mem::take(cur)),
                });
            } else {
                cur.clear();
                cf.clear();
            }
            *cg = 0;
        };
        for &oi in ops {
            let gm = op_guards.get(&oi).copied().unwrap_or(0);
            let fs = op_fills.get(&oi);
            if self.is_fuseable_simd_op(oi, plan) {
                if !cur_run.is_empty() && cur_guard != gm {
                    flush_run(
                        &mut cur_run,
                        &mut cur_guard,
                        &mut cur_fills,
                        &mut stages,
                        &self.m.ops,
                    );
                }
                if cur_run.is_empty() {
                    cur_guard = gm;
                }
                cur_run.push(oi);
                if let Some(f) = fs {
                    cur_fills.extend_from_slice(f);
                }
            } else {
                flush_run(
                    &mut cur_run,
                    &mut cur_guard,
                    &mut cur_fills,
                    &mut stages,
                    &self.m.ops,
                );
                stages.push(GuardedStage {
                    guard_mask: gm,
                    fills: fs.cloned().unwrap_or_default(),
                    kind: SimdStage::Barrier(oi),
                });
            }
        }
        flush_run(
            &mut cur_run,
            &mut cur_guard,
            &mut cur_fills,
            &mut stages,
            &self.m.ops,
        );

        let mut def_stage: HashMap<u32, usize> = HashMap::default();
        let mut live_tiles: HashSet<u32> = HashSet::default();
        for (s_idx, gs) in stages.iter().enumerate() {
            match &gs.kind {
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
        // Body-defined active arm guard conditions must materialize into stack
        // tiles so guard evaluation can scan all block_n lanes across stage
        // boundaries.
        for (gi, g) in plan.arm_guards.iter().enumerate() {
            if ((active_guards >> gi) & 1) == 0 {
                continue;
            }
            if def_stage.contains_key(&g.cond) || g.cond == iv_val {
                live_tiles.insert(g.cond);
            }
        }
        // Values consumed across stage boundaries (or IV if used non-affinely) need stack tiles.
        let mut inps: Vec<u32> = Vec::new();
        for (s_idx, gs) in stages.iter().enumerate() {
            inps.clear();
            match &gs.kind {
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
        (stages, live_tiles, active_guards)
    }

    /// Precomputes per-loop arm-guard validity (`guards_ok`: invariant finite
    /// checks) and evaluates loop-invariant guard conditions once before the
    /// block loop (matching `stanlir_interp.cpp:3213-3220`).
    fn init_arm_guard_ctx(&mut self, plan: &BlockSimdPlan, active_guards: u32) -> ArmGuardCtx {
        let mut groups: Vec<ArmGuardGroup> = Vec::new();
        for (gi, g) in plan.arm_guards.iter().enumerate() {
            if ((active_guards >> gi) & 1) == 0 {
                continue;
            }
            if let Some(grp) = groups.iter_mut().find(|gr| gr.cond == g.cond) {
                grp.same |= 1u32 << gi;
                if g.when_true {
                    grp.same_true |= 1u32 << gi;
                }
            } else {
                groups.push(ArmGuardGroup {
                    cond: g.cond,
                    same: 1u32 << gi,
                    same_true: if g.when_true { 1u32 << gi } else { 0 },
                    invar: !plan.body_vals.contains(&g.cond),
                });
            }
        }
        let zero32 = self.b.ins().iconst(I32, 0);
        let inf = self.fconst(f64::INFINITY);
        let mut guards_ok = zero32;
        for (gi, g) in plan.arm_guards.iter().enumerate() {
            if ((active_guards >> gi) & 1) == 0 {
                continue;
            }
            let bit = self.b.ins().iconst(I32, 1i64 << gi);
            if g.finite.is_empty() {
                guards_ok = self.b.ins().bor(guards_ok, bit);
            } else {
                let mut all_fin: Option<Value> = None;
                for &fv in &g.finite {
                    let s = if let Some(&c) = plan.const_vals.get(&fv) {
                        self.fconst(c)
                    } else {
                        let vm = self.vm(fv);
                        self.ld(vm, Ix::C(0))
                    };
                    let abs_s = self.b.ins().fabs(s);
                    let fin = self.b.ins().fcmp(FloatCC::LessThan, abs_s, inf);
                    all_fin = Some(match all_fin {
                        Some(prev) => self.b.ins().band(prev, fin),
                        None => fin,
                    });
                }
                let add = self.b.ins().select(all_fin.unwrap(), bit, zero32);
                guards_ok = self.b.ins().bor(guards_ok, add);
            }
        }
        let mut invar_known: u32 = 0;
        let mut invar_holds = zero32;
        let fzero = self.fconst(0.0);
        for grp in &groups {
            if !grp.invar {
                continue;
            }
            let cv = if let Some(&c) = plan.const_vals.get(&grp.cond) {
                self.fconst(c)
            } else {
                let vm = self.vm(grp.cond);
                self.ld(vm, Ix::C(0))
            };
            let is_t = self.b.ins().fcmp(FloatCC::NotEqual, cv, fzero);
            let mt = self.b.ins().iconst(I32, grp.same_true as i64);
            let mf = self.b.ins().iconst(I32, (grp.same & !grp.same_true) as i64);
            let chosen = self.b.ins().select(is_t, mt, mf);
            let ok_chosen = self.b.ins().band(guards_ok, chosen);
            invar_holds = self.b.ins().bor(invar_holds, ok_chosen);
            invar_known |= grp.same;
        }
        ArmGuardCtx {
            groups,
            guards_ok,
            invar_known,
            invar_holds,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_block_simd_stages(
        &mut self,
        stages: &[GuardedStage],
        plan: &BlockSimdPlan,
        arm_ctx: Option<&ArmGuardCtx>,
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
        cur_bn: Value,
        cur_bytes: Value,
    ) -> Result<(), Fail> {
        let guard_vars = arm_ctx.map(|ctx| {
            let kv = self.b.declare_var(I32);
            let hv = self.b.declare_var(I32);
            let ik = self.b.ins().iconst(I32, ctx.invar_known as i64);
            self.b.def_var(kv, ik);
            self.b.def_var(hv, ctx.invar_holds);
            (kv, hv)
        });
        let nbytes_val = arm_ctx.map(|_| cur_bytes);
        let emit_one = |l: &mut Self, kind: &SimdStage| -> Result<(), Fail> {
            match kind {
                SimdStage::Run(run_ops) => l.emit_block_simd_fused_run(
                    run_ops,
                    plan,
                    val_slots,
                    cell_slots,
                    shadow_slots,
                    shadow_any_taken,
                    shadow_mask_slots,
                    shadow_idx,
                    base_iv,
                    cur_bytes,
                ),
                SimdStage::Barrier(oi) => l.emit_block_simd_barrier(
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
                    cur_bn,
                    cur_bytes,
                ),
            }
        };

        for gs in stages {
            let (Some(ctx), Some((known_var, holds_var))) = (arm_ctx, guard_vars) else {
                emit_one(self, &gs.kind)?;
                continue;
            };
            if gs.guard_mask == 0 {
                emit_one(self, &gs.kind)?;
                continue;
            }
            let nbytes = nbytes_val.unwrap();
            // Lazily evaluate any body-defined guard conditions referenced by
            // this stage that are not yet known in this block.
            for grp in &ctx.groups {
                if grp.invar || (grp.same & gs.guard_mask) == 0 {
                    continue;
                }
                let Some(&cond_slot) = val_slots.get(&grp.cond) else {
                    continue;
                };
                let cur_known = self.b.use_var(known_var);
                let not_known = self.b.ins().bnot(cur_known);
                let eligible = self.b.ins().band(not_known, ctx.guards_ok);
                let same_c = self.b.ins().iconst(I32, grp.same as i64);
                let ask = self.b.ins().band(eligible, same_c);
                let need = self.b.ins().icmp_imm_s(IntCC::NotEqual, ask, 0);
                let eval_blk = self.b.create_block();
                let after_eval = self.b.create_block();
                self.b.ins().brif(need, eval_blk, &[], after_eval, &[]);

                self.b.switch_to_block(eval_blk);
                let cptr = self.b.ins().stack_addr(PTR, cond_slot, 0);
                let fz = self.fconst(0.0);
                let vz = self.b.ins().splat(F64X2, fz);
                let i0 = self.iconst(0);
                let im1 = self.iconst(-1);
                let any_v = self.b.declare_var(types::I64X2);
                let all_v = self.b.declare_var(types::I64X2);
                let v0 = self.b.ins().splat(types::I64X2, i0);
                let vm1 = self.b.ins().splat(types::I64X2, im1);
                self.b.def_var(any_v, v0);
                self.b.def_var(all_v, vm1);
                self.step_loop(nbytes, 32, &mut |l, boff| {
                    let Ix::D(boff) = boff else { unreachable!() };
                    let p = l.b.ins().iadd(cptr, boff);
                    let x0 = l.b.ins().load(F64X2, mem().with_aligned(true), p, 0);
                    let x1 = l.b.ins().load(F64X2, mem().with_aligned(true), p, 16);
                    let m0 = l.b.ins().fcmp(FloatCC::NotEqual, x0, vz);
                    let m1 = l.b.ins().fcmp(FloatCC::NotEqual, x1, vz);
                    let any_c = l.b.use_var(any_v);
                    let any_n = l.b.ins().bor(any_c, m0);
                    let any_n = l.b.ins().bor(any_n, m1);
                    l.b.def_var(any_v, any_n);
                    let all_c = l.b.use_var(all_v);
                    let all_n = l.b.ins().band(all_c, m0);
                    let all_n = l.b.ins().band(all_n, m1);
                    l.b.def_var(all_v, all_n);
                    Ok(())
                })?;
                let any_m = self.b.use_var(any_v);
                let any_nz = self.any_mask_nonzero(any_m);
                let all_m = self.b.use_var(all_v);
                let lo_a = self.b.ins().extractlane(all_m, 0);
                let hi_a = self.b.ins().extractlane(all_m, 1);
                let both_a = self.b.ins().band(lo_a, hi_a);
                let all_nz = self.b.ins().icmp_imm_s(IntCC::Equal, both_a, -1);
                let z32 = self.b.ins().iconst(I32, 0);
                let mt = self.b.ins().iconst(I32, grp.same_true as i64);
                let mf = self.b.ins().iconst(I32, (grp.same & !grp.same_true) as i64);
                let ok_t = self.b.ins().band(ctx.guards_ok, mt);
                let ok_f = self.b.ins().band(ctx.guards_ok, mf);
                let add_t = self.b.ins().select(all_nz, ok_t, z32);
                let add_f = self.b.ins().select(any_nz, z32, ok_f);
                let add = self.b.ins().bor(add_t, add_f);
                let h_old = self.b.use_var(holds_var);
                let h_new = self.b.ins().bor(h_old, add);
                self.b.def_var(holds_var, h_new);
                let k_old = self.b.use_var(known_var);
                let k_new = self.b.ins().bor(k_old, same_c);
                self.b.def_var(known_var, k_new);
                self.b.ins().jump(after_eval, &[]);

                self.b.switch_to_block(after_eval);
            }

            let cur_holds = self.b.use_var(holds_var);
            let gm_c = self.b.ins().iconst(I32, gs.guard_mask as i64);
            let hit = self.b.ins().band(cur_holds, gm_c);
            let skip = self.b.ins().icmp_imm_s(IntCC::NotEqual, hit, 0);
            let skip_blk = self.b.create_block();
            let run_blk = self.b.create_block();
            let done_blk = self.b.create_block();
            self.b.ins().brif(skip, skip_blk, &[], run_blk, &[]);

            self.b.switch_to_block(skip_blk);
            if !gs.fills.is_empty() {
                // Group fills by shadow slot index; shadow slots already start
                // at -0.0, so skip writing when every fill for a slot is -0.0.
                let mut by_slot: Vec<(usize, Vec<(u32, f64)>)> = Vec::new();
                for &(sh_k, fg, fv) in &gs.fills {
                    if let Some((_, list)) = by_slot.iter_mut().find(|(k, _)| *k == sh_k) {
                        list.push((fg, fv));
                    } else {
                        by_slot.push((sh_k, vec![(fg, fv)]));
                    }
                }
                let neg_zero_bits = (-0.0f64).to_bits();
                for (sh_k, list) in by_slot {
                    if list.iter().all(|&(_, fv)| fv.to_bits() == neg_zero_bits) {
                        continue;
                    }
                    // Pick the fill value for the first active guard bit
                    // (evaluating in reverse so earlier entries win on tie).
                    let mut val = self.fconst(-0.0);
                    for &(fg, fv) in list.iter().rev() {
                        let bit_c = self.b.ins().iconst(I32, 1i64 << fg);
                        let m = self.b.ins().band(cur_holds, bit_c);
                        let active = self.b.ins().icmp_imm_s(IntCC::NotEqual, m, 0);
                        let fvc = self.fconst(fv);
                        val = self.b.ins().select(active, fvc, val);
                    }
                    let vfill = self.b.ins().splat(F64X2, val);
                    let sp = self.b.ins().stack_addr(PTR, shadow_slots[sh_k], 0);
                    self.step_loop(nbytes, 32, &mut |l, boff| {
                        let Ix::D(boff) = boff else { unreachable!() };
                        let p0 = l.b.ins().iadd(sp, boff);
                        l.b.ins().store(mem().with_aligned(true), vfill, p0, 0);
                        l.b.ins().store(mem().with_aligned(true), vfill, p0, 16);
                        Ok(())
                    })?;
                }
            }
            self.b.ins().jump(done_blk, &[]);

            self.b.switch_to_block(run_blk);
            emit_one(self, &gs.kind)?;
            self.b.ins().jump(done_blk, &[]);

            self.b.switch_to_block(done_blk);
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
        nbytes: Value,
    ) -> Result<(), Fail> {
        // Precompute loop-invariant pointers and splatted constants/outer scalars.
        let (affine_extract_bases, affine_adj_idx_bases) =
            self.precompute_affine_bases(run_ops, plan, base_iv)?;
        let mut outer_splats: HashMap<u32, Value> = HashMap::default();
        let mut val_ptrs: HashMap<u32, Value> = HashMap::default();
        let mut cell_ptrs: HashMap<i64, Value> = HashMap::default();
        let mut adj_dst_ptrs: HashMap<(u32, u8), Value> = HashMap::default();
        let mut mask_ptrs: HashMap<(u32, u8), Value> = HashMap::default();
        let mut needs_lp_seed = false;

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
                        if o.sub == adj::LP {
                            needs_lp_seed = true;
                        }
                        if o.sub == adj::SELECT_ROUTE {
                            if let Some(ms) =
                                shadow_idx.get(&(oi, 0)).and_then(|&k| shadow_mask_slots[k])
                            {
                                mask_ptrs.insert((oi, 0), self.b.ins().stack_addr(PTR, ms, 0));
                            }
                        }
                    }
                    adj::BINARY_RULE => {
                        for k in 0..2u8 {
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

        let tiles = avx_block::Tiles {
            outer: &outer_splats,
            vals: &val_ptrs,
            cells: &cell_ptrs,
            dsts: &adj_dst_ptrs,
            masks: &mask_ptrs,
            shadow_any: shadow_any_taken,
            shadow_idx,
        };
        if let Some(kp) = self.avx_kernel(run_ops, plan, avx_block::Mode::Tile(tiles)) {
            let ptrs: Vec<Value> = kp
                .ptrs
                .iter()
                .map(|p| match *p {
                    avx_block::PtrArg::Extract(oi) => affine_extract_bases[&oi],
                    avx_block::PtrArg::Index(oi) => affine_adj_idx_bases[&oi],
                    avx_block::PtrArg::Val(v) => val_ptrs[&v],
                    avx_block::PtrArg::Cell(off) => cell_ptrs[&off],
                    avx_block::PtrArg::Dst(oi, occ) => adj_dst_ptrs[&(oi, occ)],
                    avx_block::PtrArg::Mask(oi, occ) => mask_ptrs[&(oi, occ)],
                })
                .collect();
            let (slot, l) = self.avx_call(&kp, plan, &ptrs, nbytes, None)?;
            for &(k, o) in &kp.shadow_any {
                let var = shadow_any_taken[k].expect("a SELECT_ROUTE shadow");
                let m = self
                    .b
                    .ins()
                    .stack_load(PTR, types::I64X2, slot, l.or_out(o));
                let cur = self.b.use_var(var);
                let next = self.b.ins().bor(cur, m);
                self.b.def_var(var, next);
            }
            return Ok(());
        }
        let consts = self.make_simd_consts(needs_lp_seed);
        self.step_loop(nbytes, 32, &mut |l, boff| {
            let Ix::D(boff) = boff else { unreachable!() };
            for disp in [0i32, 16i32] {
                let mut storage = TileStageStorage {
                    boff,
                    disp,
                    reg_vals: HashMap::default(),
                    outer_splats: &outer_splats,
                    val_ptrs: &val_ptrs,
                    cell_ptrs: &cell_ptrs,
                    affine_extract_bases: &affine_extract_bases,
                    affine_adj_idx_bases: &affine_adj_idx_bases,
                    adj_dst_ptrs: &adj_dst_ptrs,
                    mask_ptrs: &mask_ptrs,
                    shadow_any_taken,
                    shadow_idx,
                    zero_cells: HashSet::default(),
                };
                let mut rmasks = HashMap::default();
                l.emit_simd_lane_ops(run_ops, plan, &consts, &mut storage, &mut rmasks)?;
            }
            Ok(())
        })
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
        cur_bn: Value,
        n512: Value,
    ) -> Result<(), Fail> {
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
                        self.block_simd_materialize(x, plan, val_slots, scratch_a, n512)?;
                    if let Some(fid) = block_callout::unary_fn_id(o.sub) {
                        let f = self.fn_ptr(fid);
                        let nb = self.b.ins().ireduce(I32, cur_bn);
                        self.b
                            .ins()
                            .call_indirect(self.sigs.block_un, f, &[src_ptr, dst_ptr, nb]);
                    } else {
                        // No vector form: the scalar call, lane by lane.
                        let (sub, aux) = (o.sub, o.aux);
                        self.step_loop(n512, 8, &mut |l, boff| {
                            let Ix::D(boff) = boff else { unreachable!() };
                            let sp = l.b.ins().iadd(src_ptr, boff);
                            let xs = l.b.ins().load(F64, mem().with_aligned(true), sp, 0);
                            let ys = l.lane_unary_call(sub, aux, xs);
                            let dp = l.b.ins().iadd(dst_ptr, boff);
                            l.b.ins().store(mem().with_aligned(true), ys, dp, 0);
                            Ok(())
                        })?;
                    }
                }
            }
            op::BINARY => {
                let a = self.m.input(&o, 0);
                let b = self.m.input(&o, 1);
                let y = self.m.output(&o, 0);
                let dst_ptr = self.b.ins().stack_addr(PTR, val_slots[&y], 0);
                let Some(fid) = block_callout::binary_fn_id(o.sub) else {
                    // No vector form: the scalar path's call, lane by lane.
                    debug_assert!(Self::binary_lane_call(o.sub));
                    let sub = o.sub;
                    self.step_loop(n512, 8, &mut |l, boff| {
                        let Ix::D(boff) = boff else { unreachable!() };
                        let xs = l.block_simd_load_scalar(a, boff, plan, val_slots);
                        let zs = l.block_simd_load_scalar(b, boff, plan, val_slots);
                        let ys = if sub == bin::MULTIPLY_LOG {
                            l.emit_multiply_log(xs, zs)
                        } else {
                            l.call_value(fns::BINARY_VALUE, sub as i64, &[xs, zs])
                        };
                        let dp = l.b.ins().iadd(dst_ptr, boff);
                        l.b.ins().store(mem().with_aligned(true), ys, dp, 0);
                        Ok(())
                    })?;
                    return Ok(());
                };
                let pa = self.block_simd_materialize(a, plan, val_slots, scratch_a, n512)?;
                let pb = self.block_simd_materialize(b, plan, val_slots, scratch_b, n512)?;
                let f = self.fn_ptr(fid);
                let nb = self.b.ins().ireduce(I32, cur_bn);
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
                let failed = self.any_mask_nonzero(a);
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
                // An index that this block read from a table of data indices
                // that all lie in [0, blen) needs no check here
                // (`unchecked_table_gathers`, `SlotFacts::table_reads`).
                let checked = !(self.unchecked_gathers.contains(&oi)
                    && self
                        .facts
                        .table_reads
                        .get(&idx)
                        .is_some_and(|&(lo, hi)| lo >= 0 && hi < blen));
                #[cfg(test)]
                if !checked {
                    UNCHECKED_SIMD_GATHERS.with(|n| n.set(n.get() + 1));
                }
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
                        if !checked {
                            let ii = l.b.ins().fcvt_to_sint_sat(I64, raw);
                            let byte_i = l.b.ins().ishl_imm_s(ii, 3);
                            let ep = l.b.ins().iadd(base_addr, byte_i);
                            vals[k] = l.b.ins().load(F64, mem().with_aligned(false), ep, 0);
                            continue;
                        }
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
                let Some(reject_on_true) = plan.reject_ifs.get(&oi).copied() else {
                    return bad(oi, &o, format!("block plan missing reject_ifs for op {oi}"));
                };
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
                let failed = self.any_mask_nonzero(a);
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
            op::ADJ_ACCUM if o.sub == adj::BINARY_RULE => {
                // A lane-call op's pullback: the scalar path's
                // binary_pullback (ad.rs), lane by lane, on the cells (an
                // inactive side reads and drops zero).
                let bop = (o.aux & 0xFFFF) as u16;
                debug_assert!(Self::binary_lane_call(bop));
                let act_a = (o.aux >> 16) & 1 != 0;
                let act_b = (o.aux >> 17) & 1 != 0;
                let (a, b, y, seed) = (
                    self.m.input(&o, 2),
                    self.m.input(&o, 3),
                    self.m.input(&o, 4),
                    self.m.input(&o, 5),
                );
                let cpa = act_a.then(|| {
                    let d = self.m.input(&o, 0);
                    self.block_simd_cell_ptr(oi, 0, d, cell_slots, shadow_slots, shadow_idx)
                });
                let cpb = act_b.then(|| {
                    let d = self.m.input(&o, 1);
                    self.block_simd_cell_ptr(oi, 1, d, cell_slots, shadow_slots, shadow_idx)
                });
                let law = o.law;
                self.step_loop(n512, 8, &mut |l, boff| {
                    let Ix::D(boff) = boff else { unreachable!() };
                    let av = l.block_simd_load_scalar(a, boff, plan, val_slots);
                    let bv = l.block_simd_load_scalar(b, boff, plan, val_slots);
                    let yv = l.block_simd_load_scalar(y, boff, plan, val_slots);
                    let t = l.block_simd_load_scalar(seed, boff, plan, val_slots);
                    let slot = l.tmp_slot();
                    let zero = l.fconst(0.0);
                    let pa = cpa.map(|c| l.b.ins().iadd(c, boff));
                    let pb = cpb.map(|c| l.b.ins().iadd(c, boff));
                    let ra = match pa {
                        Some(p) => l.b.ins().load(F64, mem().with_aligned(true), p, 0),
                        None => zero,
                    };
                    let rb = match pb {
                        Some(p) => l.b.ins().load(F64, mem().with_aligned(true), p, 0),
                        None => zero,
                    };
                    l.b.ins().stack_store(PTR, ra, slot, 0);
                    l.b.ins().stack_store(PTR, rb, slot, 8);
                    let adjp = l.b.ins().stack_addr(PTR, slot, 0);
                    let f = l.fn_ptr(fns::BINARY_PULLBACK);
                    let k = l.b.ins().iconst(I32, bop as i64);
                    let lw = l.b.ins().iconst(I32, law as i64);
                    l.b.ins()
                        .call_indirect(l.sigs.binary_pb, f, &[k, lw, av, bv, yv, t, adjp]);
                    if let Some(p) = pa {
                        let x = l.b.ins().stack_load(PTR, F64, slot, 0);
                        l.b.ins().store(mem().with_aligned(true), x, p, 0);
                    }
                    if let Some(p) = pb {
                        let x = l.b.ins().stack_load(PTR, F64, slot, 8);
                        l.b.ins().store(mem().with_aligned(true), x, p, 0);
                    }
                    Ok(())
                })?;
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
                let Some(fid) = block_callout::adj_unary_slope_fn_id(uop) else {
                    // No slope callout: the scalar path's pullback (ad.rs),
                    // lane by lane.
                    let code = o.aux;
                    let y = self.m.input(&o, 2);
                    let via_runtime = un::pullback_via_runtime(uop);
                    self.step_loop(n512, 8, &mut |l, boff| {
                        let Ix::D(boff) = boff else { unreachable!() };
                        let xs = l.block_simd_load_scalar(x, boff, plan, val_slots);
                        let ys = if via_runtime || matches!(uop, un::EXP | un::TAN) {
                            l.block_simd_load_scalar(y, boff, plan, val_slots)
                        } else {
                            xs
                        };
                        let ts = l.block_simd_load_scalar(seed, boff, plan, val_slots);
                        let p = l.b.ins().iadd(cp, boff);
                        let cur = l.b.ins().load(F64, mem().with_aligned(true), p, 0);
                        let term = if via_runtime {
                            None
                        } else {
                            l.unary_rule_term(uop, ts, xs, ys)
                        };
                        let next = match term {
                            Some(v) => l.b.ins().fadd(cur, v),
                            None => {
                                let f = l.fn_ptr(fns::UNARY_PULLBACK);
                                let k = l.b.ins().iconst(I32, code as i64);
                                let call = l.b.ins().call_indirect(
                                    l.sigs.unary_pb,
                                    f,
                                    &[k, xs, ys, ts, cur],
                                );
                                l.b.inst_results(call)[0]
                            }
                        };
                        l.b.ins().store(mem().with_aligned(true), next, p, 0);
                        Ok(())
                    })?;
                    return Ok(());
                };
                let src_ptr = self.block_simd_materialize(x, plan, val_slots, scratch_b, n512)?;
                let slope_ptr = self.b.ins().stack_addr(PTR, scratch_a, 0);
                let f = self.fn_ptr(fid);
                let nb = self.b.ins().ireduce(I32, cur_bn);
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

struct GuardedStage {
    guard_mask: u32,
    fills: Vec<(usize, u32, f64)>,
    kind: SimdStage,
}

struct ArmGuardGroup {
    cond: u32,
    same: u32,
    same_true: u32,
    invar: bool,
}

struct ArmGuardCtx {
    groups: Vec<ArmGuardGroup>,
    guards_ok: Value,
    invar_known: u32,
    invar_holds: Value,
}

struct SimdConsts {
    zero_x2: Value,
    nz_x2: Value,
    one_v: Value,
    one_x2: Value,
    two_x2: Value,
    inf_x2: Value,
    lp_seed_x2: Option<Value>,
}

struct OuterAccumVars {
    lp: Option<(i32, Variable)>,
    lp_comp: Option<(i32, Variable)>,
    sh_off_idx: HashMap<i64, usize>,
    shadows: Vec<(Mem, Option<Mem>, Variable, Option<Variable>)>,
}

impl OuterAccumVars {
    fn flush(&self, l: &mut Lower<'_, '_>) {
        if let Some((at, v)) = self.lp {
            let f = l.b.use_var(v);
            l.b.ins().store(mem(), f, l.frame, at);
        }
        if let Some((at, v)) = self.lp_comp {
            let f = l.b.use_var(v);
            l.b.ins().store(mem(), f, l.frame, at);
        }
        for &(c, ec, sv, ev) in &self.shadows {
            let sf = l.b.use_var(sv);
            l.st(c, Ix::C(0), sf);
            if let (Some(ecm), Some(ev)) = (ec, ev) {
                let ef = l.b.use_var(ev);
                l.st(ecm, Ix::C(0), ef);
            }
        }
    }

    fn reload(&self, l: &mut Lower<'_, '_>) {
        if let Some((at, v)) = self.lp {
            let r = l.b.ins().load(F64, mem(), l.frame, at);
            l.b.def_var(v, r);
        }
        if let Some((at, v)) = self.lp_comp {
            let r = l.b.ins().load(F64, mem(), l.frame, at);
            l.b.def_var(v, r);
        }
        for &(c, ec, sv, ev) in &self.shadows {
            let sr = l.ld(c, Ix::C(0));
            l.b.def_var(sv, sr);
            if let (Some(ecm), Some(ev)) = (ec, ev) {
                let er = l.ld(ecm, Ix::C(0));
                l.b.def_var(ev, er);
            }
        }
    }
}

struct ChunkFoldResult {
    all_fin: Value,
    lp_tent: Option<Value>,
    lp_comp_tent: Option<Value>,
    sh_tent: Vec<(Value, Option<Value>)>,
}

type ShadowDsts = (HashMap<i64, usize>, Vec<(Mem, Option<Mem>)>);
type AffineBases = (HashMap<u32, Value>, HashMap<u32, Value>);

#[derive(Clone, Copy)]
struct AdjDst {
    oi: u32,
    occ: u8,
    off: i64,
}

trait SimdLaneStorage {
    fn get_val(&mut self, l: &mut Lower<'_, '_>, v: u32) -> Value;
    fn put_val(&mut self, l: &mut Lower<'_, '_>, y: u32, yv: Value);
    fn load_extract(&mut self, l: &mut Lower<'_, '_>, oi: u32) -> Value;
    fn zero_cell(&mut self, l: &mut Lower<'_, '_>, off: i64, zero_x2: Value);
    fn load_cell(&mut self, l: &mut Lower<'_, '_>, off: i64, zero_x2: Value) -> Value;
    fn write_cell(&mut self, l: &mut Lower<'_, '_>, d: AdjDst, val: Value);
    fn accum_cell(
        &mut self,
        l: &mut Lower<'_, '_>,
        d: AdjDst,
        delta: Value,
        is_sub: bool,
        z: Value,
    );
    fn accum_lp(&mut self, l: &mut Lower<'_, '_>, d: AdjDst, seed: Value, z: Value);
    fn accum_select_route(
        &mut self,
        l: &mut Lower<'_, '_>,
        d: AdjDst,
        delta: Value,
        mask: Value,
        z: Value,
    );
    fn accum_fabs(
        &mut self,
        l: &mut Lower<'_, '_>,
        d: AdjDst,
        delta: Value,
        nan: Value,
        xv: Value,
        z: Value,
    );
    fn accum_index(&mut self, l: &mut Lower<'_, '_>, oi: u32, val: Value);
    fn tracks_target_add(&self) -> bool {
        false
    }
    fn on_target_add(&mut self, _v: Value, _comp: bool) {}
    fn on_cast_to_i32_check(&mut self, _l: &mut Lower<'_, '_>, _bad: Value) {
        unreachable!("CAST_TO_I32 is a barrier in tile-stage mode")
    }
    fn on_reject_if(&mut self, _l: &mut Lower<'_, '_>, _mask: Value) {
        unreachable!("reject-if is a barrier in tile-stage mode")
    }
}

struct RegFusedStorage<'s> {
    plan: &'s BlockSimdPlan,
    cur_bo: Value,
    extract_bases: &'s HashMap<u32, Value>,
    index_bases: &'s HashMap<u32, Value>,
    op_to_sh: &'s HashMap<(u32, u8), (usize, bool)>,
    rvals: HashMap<u32, Value>,
    rcells: HashMap<i64, Value>,
    outer_splats: &'s mut HashMap<u32, Value>,
    iter_targets: Vec<(Value, bool)>,
    iter_shadows: Vec<(usize, bool, Value, Option<Value>)>,
    cold_replay: Block,
    opt_reject_acc: Option<Variable>,
    zero_cells: HashSet<i64>,
}

impl<'s> RegFusedStorage<'s> {
    #[allow(clippy::too_many_arguments)]
    fn new(
        plan: &'s BlockSimdPlan,
        cur_bo: Value,
        iv_val: u32,
        iv_x2: Value,
        extract_bases: &'s HashMap<u32, Value>,
        index_bases: &'s HashMap<u32, Value>,
        op_to_sh: &'s HashMap<(u32, u8), (usize, bool)>,
        outer_splats: &'s mut HashMap<u32, Value>,
        cold_replay: Block,
        opt_reject_acc: Option<Variable>,
    ) -> Self {
        let mut rvals = HashMap::default();
        rvals.insert(iv_val, iv_x2);
        Self {
            plan,
            cur_bo,
            extract_bases,
            index_bases,
            op_to_sh,
            rvals,
            rcells: HashMap::default(),
            outer_splats,
            iter_targets: Vec::new(),
            iter_shadows: Vec::new(),
            cold_replay,
            opt_reject_acc,
            zero_cells: HashSet::default(),
        }
    }
}

impl SimdLaneStorage for RegFusedStorage<'_> {
    fn get_val(&mut self, l: &mut Lower<'_, '_>, v: u32) -> Value {
        if let Some(&rv) = self.rvals.get(&v) {
            return rv;
        }
        if let Some(&sv) = self.outer_splats.get(&v) {
            return sv;
        }
        let s = if let Some(&c) = self.plan.const_vals.get(&v) {
            l.fconst(c)
        } else {
            let vm = l.vm(v);
            l.ld(vm, Ix::C(0))
        };
        let sv = l.b.ins().splat(F64X2, s);
        self.outer_splats.insert(v, sv);
        sv
    }

    fn put_val(&mut self, _l: &mut Lower<'_, '_>, y: u32, yv: Value) {
        self.rvals.insert(y, yv);
    }

    fn load_extract(&mut self, l: &mut Lower<'_, '_>, oi: u32) -> Value {
        let p = l.b.ins().iadd(self.extract_bases[&oi], self.cur_bo);
        l.b.ins().load(F64X2, mem().with_aligned(false), p, 0)
    }

    fn zero_cell(&mut self, _l: &mut Lower<'_, '_>, off: i64, zero_x2: Value) {
        self.rcells.insert(off, zero_x2);
        self.zero_cells.insert(off);
    }

    fn load_cell(&mut self, _l: &mut Lower<'_, '_>, off: i64, zero_x2: Value) -> Value {
        *self.rcells.get(&off).unwrap_or(&zero_x2)
    }

    fn write_cell(&mut self, _l: &mut Lower<'_, '_>, d: AdjDst, val: Value) {
        self.zero_cells.remove(&d.off);
        self.rcells.insert(d.off, val);
    }

    fn accum_cell(
        &mut self,
        l: &mut Lower<'_, '_>,
        d: AdjDst,
        delta: Value,
        is_sub: bool,
        z: Value,
    ) {
        if let Some(&(si, comp)) = self.op_to_sh.get(&(d.oi, d.occ)) {
            let v = if is_sub { l.b.ins().fneg(delta) } else { delta };
            self.iter_shadows.push((si, comp, v, None));
        } else {
            self.zero_cells.remove(&d.off);
            let cur = *self.rcells.get(&d.off).unwrap_or(&z);
            let next = if is_sub {
                l.b.ins().fsub(cur, delta)
            } else {
                l.b.ins().fadd(cur, delta)
            };
            self.rcells.insert(d.off, next);
        }
    }

    fn accum_lp(&mut self, l: &mut Lower<'_, '_>, d: AdjDst, seed: Value, z: Value) {
        if !self.op_to_sh.contains_key(&(d.oi, d.occ)) && self.zero_cells.remove(&d.off) {
            self.rcells.insert(d.off, seed);
        } else {
            self.accum_cell(l, d, seed, false, z);
        }
    }

    fn accum_select_route(
        &mut self,
        l: &mut Lower<'_, '_>,
        d: AdjDst,
        delta: Value,
        mask: Value,
        z: Value,
    ) {
        if let Some(&(si, comp)) = self.op_to_sh.get(&(d.oi, d.occ)) {
            self.iter_shadows.push((si, comp, delta, Some(mask)));
        } else {
            self.zero_cells.remove(&d.off);
            let cur = *self.rcells.get(&d.off).unwrap_or(&z);
            let next = l.b.ins().fadd(cur, delta);
            self.rcells.insert(d.off, next);
        }
    }

    fn accum_fabs(
        &mut self,
        l: &mut Lower<'_, '_>,
        d: AdjDst,
        delta: Value,
        nan: Value,
        xv: Value,
        z: Value,
    ) {
        if let Some(&(si, comp)) = self.op_to_sh.get(&(d.oi, d.occ)) {
            let v = l.simd_bitselect(nan, xv, delta);
            self.iter_shadows.push((si, comp, v, None));
        } else {
            self.zero_cells.remove(&d.off);
            let cur = *self.rcells.get(&d.off).unwrap_or(&z);
            let sum = l.b.ins().fadd(cur, delta);
            let next = l.simd_bitselect(nan, xv, sum);
            self.rcells.insert(d.off, next);
        }
    }

    fn accum_index(&mut self, l: &mut Lower<'_, '_>, oi: u32, val: Value) {
        let p = l.b.ins().iadd(self.index_bases[&oi], self.cur_bo);
        let cur = l.b.ins().load(F64X2, mem().with_aligned(false), p, 0);
        let out = l.b.ins().fadd(cur, val);
        l.b.ins().store(mem().with_aligned(false), out, p, 0);
    }

    fn tracks_target_add(&self) -> bool {
        true
    }

    fn on_target_add(&mut self, v: Value, comp: bool) {
        self.iter_targets.push((v, comp));
    }

    fn on_cast_to_i32_check(&mut self, l: &mut Lower<'_, '_>, bad: Value) {
        let failed = l.any_mask_nonzero(bad);
        let ok_blk = l.b.create_block();
        l.b.ins().brif(failed, self.cold_replay, &[], ok_blk, &[]);
        l.b.switch_to_block(ok_blk);
    }

    fn on_reject_if(&mut self, l: &mut Lower<'_, '_>, mask: Value) {
        if let Some(rej_var) = self.opt_reject_acc {
            let cur = l.b.use_var(rej_var);
            let nxt = l.b.ins().bor(cur, mask);
            l.b.def_var(rej_var, nxt);
        } else {
            let failed = l.any_mask_nonzero(mask);
            let ok = l.b.create_block();
            l.b.ins().brif(failed, self.cold_replay, &[], ok, &[]);
            l.b.switch_to_block(ok);
        }
    }
}

struct TileStageStorage<'s> {
    boff: Value,
    disp: i32,
    reg_vals: HashMap<u32, Value>,
    outer_splats: &'s HashMap<u32, Value>,
    val_ptrs: &'s HashMap<u32, Value>,
    cell_ptrs: &'s HashMap<i64, Value>,
    affine_extract_bases: &'s HashMap<u32, Value>,
    affine_adj_idx_bases: &'s HashMap<u32, Value>,
    adj_dst_ptrs: &'s HashMap<(u32, u8), Value>,
    mask_ptrs: &'s HashMap<(u32, u8), Value>,
    shadow_any_taken: &'s [Option<Variable>],
    shadow_idx: &'s HashMap<(u32, u8), usize>,
    zero_cells: HashSet<i64>,
}

impl SimdLaneStorage for TileStageStorage<'_> {
    fn get_val(&mut self, l: &mut Lower<'_, '_>, v: u32) -> Value {
        if let Some(&rv) = self.reg_vals.get(&v) {
            rv
        } else if let Some(&sv) = self.outer_splats.get(&v) {
            sv
        } else {
            let sp = l.b.ins().iadd(self.val_ptrs[&v], self.boff);
            l.b.ins()
                .load(F64X2, mem().with_aligned(true), sp, self.disp)
        }
    }

    fn put_val(&mut self, l: &mut Lower<'_, '_>, y: u32, yv: Value) {
        self.reg_vals.insert(y, yv);
        if let Some(&dp_base) = self.val_ptrs.get(&y) {
            let dp = l.b.ins().iadd(dp_base, self.boff);
            l.b.ins().store(mem().with_aligned(true), yv, dp, self.disp);
        }
    }

    fn load_extract(&mut self, l: &mut Lower<'_, '_>, oi: u32) -> Value {
        let sp = l.b.ins().iadd(self.affine_extract_bases[&oi], self.boff);
        l.b.ins()
            .load(F64X2, mem().with_aligned(false), sp, self.disp)
    }

    fn zero_cell(&mut self, l: &mut Lower<'_, '_>, off: i64, zero_x2: Value) {
        let p = l.b.ins().iadd(self.cell_ptrs[&off], self.boff);
        l.b.ins()
            .store(mem().with_aligned(true), zero_x2, p, self.disp);
        self.zero_cells.insert(off);
    }

    fn load_cell(&mut self, l: &mut Lower<'_, '_>, off: i64, _zero_x2: Value) -> Value {
        let sp = l.b.ins().iadd(self.cell_ptrs[&off], self.boff);
        l.b.ins()
            .load(F64X2, mem().with_aligned(true), sp, self.disp)
    }

    fn write_cell(&mut self, l: &mut Lower<'_, '_>, d: AdjDst, val: Value) {
        self.zero_cells.remove(&d.off);
        let p = l.b.ins().iadd(self.adj_dst_ptrs[&(d.oi, d.occ)], self.boff);
        l.b.ins().store(mem().with_aligned(true), val, p, self.disp);
    }

    fn accum_cell(
        &mut self,
        l: &mut Lower<'_, '_>,
        d: AdjDst,
        delta: Value,
        is_sub: bool,
        _z: Value,
    ) {
        if !self.shadow_idx.contains_key(&(d.oi, d.occ)) {
            self.zero_cells.remove(&d.off);
        }
        let p = l.b.ins().iadd(self.adj_dst_ptrs[&(d.oi, d.occ)], self.boff);
        let cur =
            l.b.ins()
                .load(F64X2, mem().with_aligned(true), p, self.disp);
        let out = if is_sub {
            l.b.ins().fsub(cur, delta)
        } else {
            l.b.ins().fadd(cur, delta)
        };
        l.b.ins().store(mem().with_aligned(true), out, p, self.disp);
    }

    fn accum_lp(&mut self, l: &mut Lower<'_, '_>, d: AdjDst, seed: Value, z: Value) {
        if !self.shadow_idx.contains_key(&(d.oi, d.occ)) && self.zero_cells.remove(&d.off) {
            let p = l.b.ins().iadd(self.adj_dst_ptrs[&(d.oi, d.occ)], self.boff);
            l.b.ins()
                .store(mem().with_aligned(true), seed, p, self.disp);
        } else {
            self.accum_cell(l, d, seed, false, z);
        }
    }

    fn accum_select_route(
        &mut self,
        l: &mut Lower<'_, '_>,
        d: AdjDst,
        delta: Value,
        mask: Value,
        z: Value,
    ) {
        self.accum_cell(l, d, delta, false, z);
        if let Some(av) = self
            .shadow_idx
            .get(&(d.oi, d.occ))
            .and_then(|&k| self.shadow_any_taken[k])
        {
            let cur_a = l.b.use_var(av);
            let next_a = l.b.ins().bor(cur_a, mask);
            l.b.def_var(av, next_a);
        }
        if let Some(&mp) = self.mask_ptrs.get(&(d.oi, d.occ)) {
            let ma = l.b.ins().iadd(mp, self.boff);
            l.b.ins()
                .store(mem().with_aligned(true), mask, ma, self.disp);
        }
    }

    fn accum_fabs(
        &mut self,
        l: &mut Lower<'_, '_>,
        d: AdjDst,
        delta: Value,
        nan: Value,
        xv: Value,
        _z: Value,
    ) {
        if !self.shadow_idx.contains_key(&(d.oi, d.occ)) {
            self.zero_cells.remove(&d.off);
        }
        let p = l.b.ins().iadd(self.adj_dst_ptrs[&(d.oi, d.occ)], self.boff);
        let cur =
            l.b.ins()
                .load(F64X2, mem().with_aligned(true), p, self.disp);
        let sum = l.b.ins().fadd(cur, delta);
        let next = l.simd_bitselect(nan, xv, sum);
        l.b.ins()
            .store(mem().with_aligned(true), next, p, self.disp);
    }

    fn accum_index(&mut self, l: &mut Lower<'_, '_>, oi: u32, val: Value) {
        let dp = l.b.ins().iadd(self.affine_adj_idx_bases[&oi], self.boff);
        let cur =
            l.b.ins()
                .load(F64X2, mem().with_aligned(false), dp, self.disp);
        let out = l.b.ins().fadd(cur, val);
        l.b.ins()
            .store(mem().with_aligned(false), out, dp, self.disp);
    }
}
