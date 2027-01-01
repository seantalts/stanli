// Recursive UDF activation pool and iterative CallUdf trampoline.
// Included directly inside stanlir_interp.cpp (zero standalone TU change).
static void init_activation_sites(const Module& m, UdfActivation& act);

namespace {

inline HomeId udf_primal_home(const Module& m, ValueId v) noexcept {
  uint32_t r = v.v;
  while (r < m.storage_of.size() && m.storage_of[r] != r) r = m.storage_of[r];
  return HomeId{r + 1};
}

inline HomeId udf_adj_home(const Module& m, uint32_t cell) noexcept {
  return HomeId{static_cast<uint32_t>(m.types.size()) + 1 + cell};
}

inline uint32_t udf_adj_cell_of(const Function& fn, ValueId v) noexcept {
  return v.v < fn.val_to_adj_cell.size() ? fn.val_to_adj_cell[v.v] : kNone;
}

inline void udf_copy_val(const Module& m, const IrFrame& src_f, ValueId src_v,
                         IrFrame& dst_f, ValueId dst_v) {
  const Type& st = m.type(src_v);
  const Type& dt = m.type(dst_v);
  if (dt.is_dyn() || st.is_dyn()) {
    if (!dt.is_dyn() || !st.is_dyn())
      throw std::logic_error("StanLIR: CallUdf dyn/static value mismatch");
    const DynBuf sb = load_dyn_buf(src_f.vals + m.val_offset[src_v.v]);
    double* dst_slot = dst_f.vals + m.val_offset[dst_v.v];
    if (sb.is_empty() && !sb.home().valid()) {
      if (sb.rank() >= 1 && sb.rank() <= kMaxDynRank) {
        const auto sd = sb.dims_array();
        store_dyn_buf(dst_slot, DynBuf::empty(sb.rank(), sd.data()));
      } else {
        store_dyn_buf(dst_slot, DynBuf::empty(dt.rank));
      }
      return;
    }
    if (!dst_f.dyn_pool) throw std::logic_error("StanLIR: missing dyn_pool");
    const int64_t len = sb.len();
    const HomeId h = udf_primal_home(m, dst_v);
    double* p = dst_f.dyn_pool->resize(h.id, len);
    if (len > 0)
      std::memcpy(p, sb.cdata(), static_cast<size_t>(len) * sizeof(double));
    const auto sd = sb.dims_array();
    store_dyn_buf(dst_slot, DynBuf::owned(p, h, sb.rank(), sd.data()));
    return;
  }
  const int64_t len = dt.storage_doubles();
  if (len == 1)
    dst_f.vals[m.val_offset[dst_v.v]] = src_f.vals[m.val_offset[src_v.v]];
  else if (len > 1)
    std::memcpy(dst_f.vals + m.val_offset[dst_v.v],
                src_f.vals + m.val_offset[src_v.v],
                static_cast<size_t>(len) * sizeof(double));
}

inline void udf_accum_adj(const Module& m, uint32_t src_fn_idx,
                          const IrFrame& src_f, ValueId src_v,
                          uint32_t dst_fn_idx, IrFrame& dst_f, ValueId dst_v) {
  const Function& sfn = m.functions[src_fn_idx];
  const Function& dfn = m.functions[dst_fn_idx];
  const uint32_t sc = udf_adj_cell_of(sfn, src_v);
  const uint32_t dc = udf_adj_cell_of(dfn, dst_v);
  if (sc == kNone || dc == kNone || !src_f.adj || !dst_f.adj) return;
  double* sslot = src_f.adj + sfn.adj_cell_offset[sc];
  double* dslot = dst_f.adj + dfn.adj_cell_offset[dc];
  const Type& dt = m.type(dst_v);
  if (dt.is_dyn()) {
    const DynBuf sb = load_dyn_buf(sslot);
    if (sb.is_empty()) return;
    if (!dst_f.dyn_pool) throw std::logic_error("StanLIR: missing dyn_pool");
    const auto sd = sb.dims_array();
    const int64_t need = checked_dyn_product(sb.rank(), sd.data());
    if (need == 0) return;
    DynBuf db = load_dyn_buf(dslot);
    double* dp = nullptr;
    if (db.is_empty() && !db.home().valid()) {
      const HomeId h = udf_adj_home(m, dc);
      dp = dst_f.dyn_pool->resize_zero(h.id, need);
      db = DynBuf::owned(dp, h, sb.rank(), sd.data());
      store_dyn_buf(dslot, db);
    } else {
      if (db.len() != need)
        throw std::invalid_argument(
            "StanLIR: CallUdf dynamic adjoint shape mismatch");
      dp = db.data();
    }
    const double* sp = sb.cdata();
    for (int64_t k = 0; k < need; ++k) dp[k] += sp[k];
    return;
  }
  const int64_t len = dt.storage_doubles();
  for (int64_t k = 0; k < len; ++k) dslot[k] += sslot[k];
}

inline void udf_charge(UdfActivationPool& pool, UdfActivation& act) {
  const size_t now = act.approx_bytes();
  if (now >= act.charged_bytes) {
    pool.live_bytes += (now - act.charged_bytes);
  } else {
    const size_t dec = act.charged_bytes - now;
    pool.live_bytes = pool.live_bytes > dec ? (pool.live_bytes - dec) : 0;
  }
  act.charged_bytes = now;
  if (pool.live_bytes > pool.byte_limit)
    throw std::runtime_error(
        "StanLIR: recursive UDF activation memory budget exceeded");
}

inline void udf_drop(UdfActivationPool& pool,
                     std::unique_ptr<UdfActivation> act) noexcept {
  if (!act) return;
  if (pool.live_bytes >= act->charged_bytes)
    pool.live_bytes -= act->charged_bytes;
  else
    pool.live_bytes = 0;
  act->charged_bytes = 0;
  act.reset();
}

inline void udf_recycle(UdfActivationPool& pool,
                        std::unique_ptr<UdfActivation> act) noexcept {
  if (!act) return;
  // Refresh charge without throwing so live_bytes reflects retained cache.
  const size_t now = act->approx_bytes();
  if (now >= act->charged_bytes) {
    pool.live_bytes += (now - act->charged_bytes);
  } else {
    const size_t dec = act->charged_bytes - now;
    pool.live_bytes = pool.live_bytes > dec ? (pool.live_bytes - dec) : 0;
  }
  act->charged_bytes = now;
  act->reset_for_reuse();
  if (pool.live_bytes > pool.byte_limit) {
    udf_drop(pool, std::move(act));
    return;
  }
  try {
    pool.free_list.push_back(std::move(act));
  } catch (...) {
    udf_drop(pool, std::move(act));
  }
}

inline std::unique_ptr<UdfActivation> udf_acquire(const Module& m,
                                                  UdfActivationPool& pool) {
  std::unique_ptr<UdfActivation> act;
  if (!pool.free_list.empty()) {
    act = std::move(pool.free_list.back());
    pool.free_list.pop_back();
    act->reset_for_reuse();
  } else {
    act = std::make_unique<UdfActivation>();
  }
  try {
    if (!act->sites_ready) {
      init_activation_sites(m, *act);
      act->sites_ready = true;
    }
    if (!act->op_cache) act->op_cache = std::make_unique<FrameOpCache>();
    if (act->vals.size() < static_cast<size_t>(m.n_vals))
      act->vals.resize(static_cast<size_t>(m.n_vals), 0.0);
    udf_charge(pool, *act);
  } catch (...) {
    udf_drop(pool, std::move(act));
    throw;
  }
  return act;
}

inline void udf_check_overhead_budget(const UdfActivationPool& pool,
                                      size_t extra_bytes) {
  const size_t extra =
      pool.retained.capacity() * sizeof(std::unique_ptr<UdfActivation>) +
      pool.free_list.capacity() * sizeof(std::unique_ptr<UdfActivation>) +
      pool.active_stack.capacity() * sizeof(UdfActivation*) + extra_bytes;
  if (pool.live_bytes + extra > pool.byte_limit)
    throw std::runtime_error(
        "StanLIR: recursive UDF activation memory budget exceeded");
}

inline void udf_check_budget(const UdfActivationPool& pool,
                             size_t next_total_depth, size_t extra_bytes) {
  if (pool.interrupt_check && pool.interrupt_check())
    throw std::runtime_error("StanLIR: recursive UDF execution interrupted");
  if (next_total_depth > pool.depth_limit)
    throw std::runtime_error("StanLIR: recursive UDF depth limit exceeded");
  udf_check_overhead_budget(pool, extra_bytes);
}

inline UdfActivation* udf_setup_forward(
    const Module& m, UdfActivationPool& pool, IrFrame& parent_f, OpId oi,
    size_t next_total_depth, size_t extra_bytes,
    std::unique_ptr<UdfActivation>& owned_out) {
  const Op op = m.op(oi);
  if (op.aux >= m.functions.size())
    throw std::logic_error("StanLIR: CallUdf callee out of range");
  const Function& callee = m.functions[op.aux];
  if (!callee.callable_udf)
    throw std::logic_error("StanLIR: CallUdf callee not callable_udf");
  if (static_cast<size_t>(op.n_in) != callee.params.size() ||
      static_cast<size_t>(op.n_out) != callee.results.size())
    throw std::logic_error("StanLIR: CallUdf forward arity mismatch");
  udf_check_budget(pool, next_total_depth, extra_bytes);
  std::unique_ptr<UdfActivation> owned = udf_acquire(m, pool);
  UdfActivation* act = owned.get();
  try {
    act->fn_idx = op.aux;
    act->bwd_fn = callee.udf_bwd_fn;
    act->is_lp = (op.law & kCallUdfLp) != 0;
    act->compensated = (op.law & kCallUdfCompensated) != 0;
    act->bind_frame(m, parent_f);
    act->frame.lp_prefix = parent_f.effective_lp();
    act->frame.lp = 0.0;
    act->frame.lp_comp = 0.0;
    act->frame.skip_adj_zero_prefix = 0;
    for (int k = 0; k < op.n_in; ++k)
      udf_copy_val(m, parent_f, m.in(op, k), act->frame,
                   callee.params[static_cast<size_t>(k)]);
    udf_charge(pool, *act);
  } catch (...) {
    udf_drop(pool, std::move(owned));
    throw;
  }
  owned_out = std::move(owned);
  return act;
}

inline void udf_finish_forward(const Module& m, UdfActivationPool& pool,
                               const Op& done_op, UdfActivation& act,
                               std::unique_ptr<UdfActivation>& owned,
                               IrFrame& parent_f, size_t extra_bytes) {
  const Function& callee = m.functions[done_op.aux];
  if (act.is_lp) {
    const double delta = act.frame.lp + act.frame.lp_comp;
    if (act.compensated)
      fold_add(parent_f.lp, delta, parent_f.lp_comp);
    else
      parent_f.lp += delta;
  }
  for (int k = 0; k < done_op.n_out; ++k)
    udf_copy_val(m, act.frame, callee.results[static_cast<size_t>(k)], parent_f,
                 m.out(done_op, k));
  udf_charge(pool, act);
  pool.retained.push_back(std::move(owned));
  pool.act_cursor = pool.retained.size();
  udf_check_overhead_budget(pool, extra_bytes);
}

inline UdfActivation* udf_setup_backward(
    const Module& m, UdfActivationPool& pool, uint32_t parent_fn,
    IrFrame& parent_f, OpId oi, size_t next_total_depth, size_t extra_bytes,
    double& entry_lp_adj_out, std::unique_ptr<UdfActivation>& owned_out) {
  const Op op = m.op(oi);
  if (op.aux >= m.functions.size())
    throw std::logic_error("StanLIR: CallUdf callee out of range");
  const Function& callee = m.functions[op.aux];
  if (!callee.callable_udf)
    throw std::logic_error("StanLIR: CallUdf callee not callable_udf");
  if (callee.udf_bwd_fn == kNone || callee.udf_bwd_fn >= m.functions.size())
    throw std::logic_error("StanLIR: CallUdf missing udf_bwd_fn");
  udf_check_budget(pool, next_total_depth, extra_bytes);
  std::unique_ptr<UdfActivation> owned;
  UdfActivation* act = nullptr;
  if (parent_f.multi_sweep) {
    if (pool.act_cursor == 0)
      throw std::logic_error("StanLIR: CallUdf activation cursor underflow");
    act = pool.retained[--pool.act_cursor].get();
    if (act->fn_idx != op.aux)
      throw std::logic_error(
          "StanLIR: CallUdf activation callee mismatch (multi_sweep)");
    act->rewind_for_sweep();
  } else {
    if (pool.retained.empty())
      throw std::logic_error("StanLIR: CallUdf retained activation underflow");
    owned = std::move(pool.retained.back());
    pool.retained.pop_back();
    act = owned.get();
    if (act->fn_idx != op.aux) {
      udf_recycle(pool, std::move(owned));
      throw std::logic_error("StanLIR: CallUdf activation callee mismatch");
    }
    act->frame.tape.rewind_cursors();
    for (KernelStateStack& s : act->state_stacks) s.rewind_cursor();
  }
  const uint32_t bwd_fn = callee.udf_bwd_fn;
  const Function& bfn = m.functions[bwd_fn];
  try {
    entry_lp_adj_out = (op.law & kCallUdfLp) ? parent_f.lp_adj : 0.0;
    if (act->adj.size() < static_cast<size_t>(bfn.n_adj))
      act->adj.resize(static_cast<size_t>(bfn.n_adj), 0.0);
    if (!act->adj.empty())
      std::memset(act->adj.data(), 0,
                  static_cast<size_t>(bfn.n_adj) * sizeof(double));
    act->bind_frame(m, parent_f);
    act->frame.lp_adj = entry_lp_adj_out;
    act->frame.skip_adj_zero_prefix = 1;
    const size_t n_res = callee.results.size();
    for (size_t k = 0; k < n_res; ++k)
      udf_accum_adj(m, parent_fn, parent_f, m.in(op, static_cast<int>(k)),
                    bwd_fn, act->frame, callee.results[k]);
    udf_charge(pool, *act);
  } catch (...) {
    if (owned) udf_drop(pool, std::move(owned));
    throw;
  }
  owned_out = std::move(owned);
  return act;
}

inline void udf_finish_backward(const Module& m, UdfActivationPool& pool,
                                const Op& done_op, uint32_t done_exec_fn,
                                UdfActivation& act,
                                std::unique_ptr<UdfActivation>& owned,
                                double entry_lp_adj, uint32_t parent_fn,
                                IrFrame& parent_f) {
  const Function& callee = m.functions[done_op.aux];
  const size_t n_res = callee.results.size();
  for (size_t k = 0; k < callee.params.size(); ++k)
    udf_accum_adj(m, done_exec_fn, act.frame, callee.params[k], parent_fn,
                  parent_f, m.in(done_op, static_cast<int>(n_res + k)));
  if (done_op.law & kCallUdfLp)
    parent_f.lp_adj += (act.frame.lp_adj - entry_lp_adj);
  udf_charge(pool, act);
  if (owned) udf_recycle(pool, std::move(owned));
}

}  // namespace

int32_t exec_call_udf_trampoline(const Module& m, uint32_t caller_fn,
                                 IrFrame& caller_frame, OpId call_op) {
  UdfActivationPool local_pool;
  UdfActivationPool& pool =
      caller_frame.udf_ctx
          ? *static_cast<UdfActivationPool*>(caller_frame.udf_ctx)
          : local_pool;
  const Op root_op = m.op(call_op);
  if (root_op.sub == static_cast<uint16_t>(CallUdfMode::ReadTarget)) {
    const ValueId out_v = m.out(root_op, 0);
    caller_frame.vals[m.val_offset[out_v.v]] = caller_frame.effective_lp();
    return 0;
  }
  if (root_op.sub == static_cast<uint16_t>(CallUdfMode::AccumLpAdj)) {
    const Function& cfn = m.functions[caller_fn];
    const uint32_t c = udf_adj_cell_of(cfn, m.in(root_op, 0));
    if (c != kNone && caller_frame.adj)
      caller_frame.lp_adj += caller_frame.adj[cfn.adj_cell_offset[c]];
    return 0;
  }
  const bool is_bwd =
      root_op.sub == static_cast<uint16_t>(CallUdfMode::Backward);

  struct RegFrame {
    enum Kind : uint8_t {
      Body = 0,
      IfBranch = 1,
      ForFwd = 2,
      ForRev = 3,
      WhileBefore = 4,
      WhileAfter = 5,
    };
    uint32_t region_id = 0;
    size_t pc = 0;
    Kind kind = Body;
    OpId parent_op{};
    int64_t loop_i = 0;
    int64_t loop_end = 0;
    int64_t loop_trip = 0;
    size_t n_carried = 0;
    bool cond = false;
    bool push_trip = false;
  };

  struct StackEntry {
    std::unique_ptr<UdfActivation> owned;
    UdfActivation* act = nullptr;
    uint32_t exec_fn = kNone;
    OpId call_oi{};
    double entry_lp_adj = 0.0;
    std::vector<RegFrame> regs;
  };

  std::vector<StackEntry> act_stack;
  struct UnwindGuard {
    UdfActivationPool& pool;
    std::vector<StackEntry>& stack;
    bool committed = false;
    ~UnwindGuard() {
      if (committed) return;
      while (!stack.empty()) {
        if (stack.back().owned)
          udf_recycle(pool, std::move(stack.back().owned));
        stack.pop_back();
      }
      // Never reset retained activations while native ancestors are alive
      // (multi_sweep borrows parent frames from pool.retained).
      if (pool.active_depth == 0) pool.reset_all();
    }
  } guard{pool, act_stack};

  size_t cont_bytes = 0;
  auto check_overhead_budget = [&]() {
    udf_check_overhead_budget(
        pool, act_stack.capacity() * sizeof(StackEntry) + cont_bytes);
  };
  auto check_budget = [&](size_t next_depth) {
    udf_check_budget(pool, pool.active_depth + next_depth,
                     act_stack.capacity() * sizeof(StackEntry) + cont_bytes);
  };

  auto push_forward = [&](uint32_t parent_fn, IrFrame& parent_f, OpId oi) {
    (void)parent_fn;
    const Op op = m.op(oi);
    std::unique_ptr<UdfActivation> owned;
    UdfActivation* act = udf_setup_forward(
        m, pool, parent_f, oi, pool.active_depth + act_stack.size() + 1,
        act_stack.capacity() * sizeof(StackEntry) + cont_bytes, owned);
    StackEntry e;
    e.owned = std::move(owned);
    e.act = act;
    e.exec_fn = op.aux;
    e.call_oi = oi;
    RegFrame rf;
    rf.region_id = m.functions[op.aux].body.v;
    rf.kind = RegFrame::Body;
    try {
      e.regs.push_back(rf);
      act_stack.push_back(std::move(e));
    } catch (...) {
      udf_drop(pool, std::move(e.owned));
      throw;
    }
  };

  auto push_backward = [&](uint32_t parent_fn, IrFrame& parent_f, OpId oi) {
    const Op op = m.op(oi);
    std::unique_ptr<UdfActivation> owned;
    double entry_lp_adj = 0.0;
    UdfActivation* act = udf_setup_backward(
        m, pool, parent_fn, parent_f, oi,
        pool.active_depth + act_stack.size() + 1,
        act_stack.capacity() * sizeof(StackEntry) + cont_bytes, entry_lp_adj,
        owned);
    const uint32_t bwd_fn = m.functions[op.aux].udf_bwd_fn;
    StackEntry e;
    e.owned = std::move(owned);
    e.act = act;
    e.exec_fn = bwd_fn;
    e.call_oi = oi;
    e.entry_lp_adj = entry_lp_adj;
    RegFrame rf;
    rf.region_id = m.functions[bwd_fn].body.v;
    rf.kind = RegFrame::Body;
    try {
      e.regs.push_back(rf);
      act_stack.push_back(std::move(e));
    } catch (...) {
      udf_drop(pool, std::move(e.owned));
      throw;
    }
  };

  try {
    VmScratch sc;
    if (is_bwd)
      push_backward(caller_fn, caller_frame, call_op);
    else
      push_forward(caller_fn, caller_frame, call_op);

    size_t dispatch_tick = 0;
    while (!act_stack.empty()) {
      if (pool.interrupt_check && pool.interrupt_check())
        throw std::runtime_error(
            "StanLIR: recursive UDF execution interrupted");
      if ((++dispatch_tick & 63u) == 0) {
        cont_bytes = 0;
        for (const StackEntry& se : act_stack)
          cont_bytes += se.regs.capacity() * sizeof(RegFrame);
        udf_charge(pool, *act_stack.back().act);
        check_overhead_budget();
      }
      const size_t top_idx = act_stack.size() - 1;
      UdfActivation* cur_act = act_stack[top_idx].act;
      const uint32_t cur_fn = act_stack[top_idx].exec_fn;
      if (act_stack[top_idx].regs.empty()) {
        // Complete activation and return to parent.
        StackEntry done = std::move(act_stack.back());
        act_stack.pop_back();
        struct DoneDropGuard {
          UdfActivationPool& pool;
          std::unique_ptr<UdfActivation>& owned;
          ~DoneDropGuard() {
            if (owned) udf_drop(pool, std::move(owned));
          }
        } done_guard{pool, done.owned};
        const Op done_op = m.op(done.call_oi);
        uint32_t parent_fn =
            act_stack.empty() ? caller_fn : act_stack.back().exec_fn;
        IrFrame& parent_f =
            act_stack.empty() ? caller_frame : act_stack.back().act->frame;
        if (!is_bwd) {
          udf_finish_forward(
              m, pool, done_op, *done.act, done.owned, parent_f,
              act_stack.capacity() * sizeof(StackEntry) + cont_bytes);
        } else {
          udf_finish_backward(m, pool, done_op, done.exec_fn, *done.act,
                              done.owned, done.entry_lp_adj, parent_fn,
                              parent_f);
        }
        continue;
      }

      RegFrame& rf = act_stack[top_idx].regs.back();
      const Region& reg = m.regions[rf.region_id];
      DirectEval eval(m, cur_fn, cur_act->frame, Skips{}, &sc);

      auto finish_reg = [&](OpId yield_oi) {
        const RegFrame finished = act_stack[top_idx].regs.back();
        if (finished.kind == RegFrame::Body) {
          act_stack[top_idx].regs.pop_back();
          return;
        }
        const Op pop = m.op(finished.parent_op);
        if (finished.kind == RegFrame::IfBranch) {
          eval.finish_if_branch(pop, yield_oi, finished.cond);
          act_stack[top_idx].regs.pop_back();
          return;
        }
        if (finished.kind == RegFrame::ForRev) {
          int64_t next_t = finished.loop_i + 1;
          if (next_t < finished.loop_end) {
            act_stack[top_idx].regs.back().loop_i = next_t;
            act_stack[top_idx].regs.back().pc = 0;
          } else {
            act_stack[top_idx].regs.pop_back();
          }
          return;
        }
        if (finished.kind == RegFrame::ForFwd) {
          const Region& body = m.region(pop, 0);
          const ValueId* carried =
              finished.n_carried ? body.args.data() + 1 : nullptr;
          if (finished.n_carried > 0)
            eval.exec_yield(yield_oi, 0, carried, finished.n_carried, true);
          const int64_t next_i = finished.loop_i + 1;
          if (next_i < finished.loop_end) {
            cur_act->frame.vals[m.val_offset[body.args[0].v]] =
                static_cast<double>(next_i);
            act_stack[top_idx].regs.back().loop_i = next_i;
            act_stack[top_idx].regs.back().pc = 0;
          } else {
            eval.finish_for_fwd(pop, carried, finished.n_carried,
                                finished.push_trip, finished.loop_trip);
            act_stack[top_idx].regs.pop_back();
          }
          return;
        }
        if (finished.kind == RegFrame::WhileBefore) {
          const Region& after = m.region(pop, 1);
          if (!eval.decode_while_cond(yield_oi)) {
            eval.finish_while_exit(pop, yield_oi, finished.push_trip,
                                   finished.loop_i);
            act_stack[top_idx].regs.pop_back();
          } else {
            if (!after.args.empty())
              eval.exec_yield(yield_oi, 1, after.args.data(), after.args.size(),
                              false);
            RegFrame& mut = act_stack[top_idx].regs.back();
            mut.kind = RegFrame::WhileAfter;
            mut.region_id = pop.first_region + 1;
            mut.pc = 0;
          }
          return;
        }
        if (finished.kind == RegFrame::WhileAfter) {
          const Region& before = m.region(pop, 0);
          if (!before.args.empty())
            eval.exec_yield(yield_oi, 0, before.args.data(), before.args.size(),
                            true);
          RegFrame& mut = act_stack[top_idx].regs.back();
          mut.loop_i += 1;
          mut.kind = RegFrame::WhileBefore;
          mut.region_id = pop.first_region;
          mut.pc = 0;
          return;
        }
      };

      if (rf.pc >= reg.ops.size()) {
        finish_reg(OpId{});
        continue;
      }

      const OpId oi = reg.ops[rf.pc++];
      const Op op = m.op(oi);
      if (op.kind == OpKind::Yield) {
        finish_reg(oi);
        continue;
      }
      if (op.kind == OpKind::If) {
        const bool cond =
            cur_act->frame.vals[m.val_offset[m.in(op, 0).v]] != 0.0;
        RegFrame nr;
        nr.region_id = op.first_region + (cond ? 0u : 1u);
        nr.kind = RegFrame::IfBranch;
        nr.parent_op = oi;
        nr.cond = cond;
        act_stack[top_idx].regs.push_back(nr);
        continue;
      }
      if (op.kind == OpKind::For) {
        const Region& body = m.region(op, 0);
        if (op.law & kForReverse) {
          const int64_t trip = static_cast<int64_t>(
              cur_act->frame.vals[m.val_offset[m.in(op, 0).v]]);
          if (trip > 0) {
            RegFrame nr;
            nr.region_id = op.first_region;
            nr.kind = RegFrame::ForRev;
            nr.parent_op = oi;
            nr.loop_i = 0;
            nr.loop_end = trip;
            act_stack[top_idx].regs.push_back(nr);
          }
        } else {
          const DirectEval::ForFwdPlan plan = eval.decode_for_fwd(op, body);
          eval.enter_for_carried(op, plan);
          if (plan.trip > 0) {
            cur_act->frame.vals[m.val_offset[body.args[0].v]] =
                static_cast<double>(plan.lo);
            RegFrame nr;
            nr.region_id = op.first_region;
            nr.kind = RegFrame::ForFwd;
            nr.parent_op = oi;
            nr.loop_i = plan.lo;
            nr.loop_end = plan.lo + plan.trip;
            nr.loop_trip = plan.trip;
            nr.n_carried = plan.n_carried;
            nr.push_trip = plan.push_trip;
            act_stack[top_idx].regs.push_back(nr);
          } else {
            eval.finish_for_fwd(op, plan.carried, plan.n_carried,
                                plan.push_trip, 0);
          }
        }
        continue;
      }
      if (op.kind == OpKind::While) {
        const Region& before = m.region(op, 0);
        eval.enter_while_before(op, before);
        RegFrame nr;
        nr.region_id = op.first_region;
        nr.kind = RegFrame::WhileBefore;
        nr.parent_op = oi;
        nr.loop_i = 0;
        nr.push_trip = (op.law & kLoopPushTrip) != 0;
        act_stack[top_idx].regs.push_back(nr);
        continue;
      }
      if (op.kind == OpKind::CallUdf) {
        if (op.sub == static_cast<uint16_t>(CallUdfMode::ReadTarget)) {
          const ValueId out_v = m.out(op, 0);
          cur_act->frame.vals[m.val_offset[out_v.v]] =
              cur_act->frame.effective_lp();
          continue;
        }
        if (op.sub == static_cast<uint16_t>(CallUdfMode::AccumLpAdj)) {
          const Function& cfn = m.functions[cur_fn];
          const uint32_t c = udf_adj_cell_of(cfn, m.in(op, 0));
          if (c != kNone && cur_act->frame.adj)
            cur_act->frame.lp_adj += cur_act->frame.adj[cfn.adj_cell_offset[c]];
          continue;
        }
        const bool sub_bwd =
            op.sub == static_cast<uint16_t>(CallUdfMode::Backward);
        if (sub_bwd != is_bwd)
          throw std::logic_error(
              "StanLIR: mixed Forward/Backward CallUdf inside trampoline");
        if (sub_bwd)
          push_backward(cur_fn, cur_act->frame, oi);
        else
          push_forward(cur_fn, cur_act->frame, oi);
        continue;
      }
      if (eval.exec_op(oi, op) != 0) [[unlikely]] {
        caller_frame.exception = cur_act->frame.exception;
        return 1;
      }
      if (op.kind == OpKind::TapePushF64 || op.kind == OpKind::TapePushBit ||
          op.kind == OpKind::DynAlloc || op.kind == OpKind::DynStore ||
          op.kind == OpKind::DynMaterialize || op.kind == OpKind::DynView ||
          op.kind == OpKind::DynGather || op.kind == OpKind::DynScatterAdd ||
          op.kind == OpKind::DynScatterAssign ||
          op.kind == OpKind::CallKernel) {
        udf_charge(pool, *cur_act);
        check_overhead_budget();
      }
    }

    check_overhead_budget();
    guard.committed = true;
    return 0;
  } catch (...) {
    caller_frame.exception = std::current_exception();
    return 1;
  }
}

int32_t udf_poll_active(IrFrame& frame) noexcept {
  if (!frame.udf_ctx) return 0;
  auto& pool = *static_cast<UdfActivationPool*>(frame.udf_ctx);
  if (pool.active_depth == 0) return 0;
  try {
    if (pool.interrupt_check && pool.interrupt_check())
      throw std::runtime_error("StanLIR: recursive UDF execution interrupted");
    if (!pool.active_stack.empty() &&
        &pool.active_stack.back()->frame == &frame)
      udf_charge(pool, *pool.active_stack.back());
    udf_check_overhead_budget(pool, 0);
    return 0;
  } catch (...) {
    frame.exception = std::current_exception();
    return 1;
  }
}

int32_t exec_call_udf_native(const Module& m, uint32_t caller_fn,
                             IrFrame& caller_frame, OpId call_op,
                             const void* resolve_ctx, ResolveUdfFn resolve_fn,
                             CallUdfFn call_fn) noexcept {
  const Op op = m.op(call_op);
  if (op.sub == static_cast<uint16_t>(CallUdfMode::ReadTarget)) {
    const ValueId out_v = m.out(op, 0);
    caller_frame.vals[m.val_offset[out_v.v]] = caller_frame.effective_lp();
    return 0;
  }
  if (op.sub == static_cast<uint16_t>(CallUdfMode::AccumLpAdj)) {
    const Function& cfn = m.functions[caller_fn];
    const uint32_t c = udf_adj_cell_of(cfn, m.in(op, 0));
    if (c != kNone && caller_frame.adj)
      caller_frame.lp_adj += caller_frame.adj[cfn.adj_cell_offset[c]];
    return 0;
  }
  const bool is_bwd = op.sub == static_cast<uint16_t>(CallUdfMode::Backward);

  // Bind a single pool across all descendants when the caller has none.
  UdfActivationPool local_pool;
  struct LocalPoolBindGuard {
    IrFrame& frame;
    void* prev;
    bool bound;
    ~LocalPoolBindGuard() {
      if (bound) frame.udf_ctx = prev;
    }
  } pool_bind{caller_frame, caller_frame.udf_ctx,
              caller_frame.udf_ctx == nullptr};
  if (pool_bind.bound) caller_frame.udf_ctx = &local_pool;
  UdfActivationPool& pool =
      *static_cast<UdfActivationPool*>(caller_frame.udf_ctx);

  // Fall back cleanly to the iterative trampoline on depth cap or missing
  // native entry (and for invalid callee metadata so exact errors are thrown).
  const bool valid_callee =
      op.aux < m.functions.size() && m.functions[op.aux].callable_udf &&
      (!is_bwd || (m.functions[op.aux].udf_bwd_fn != kNone &&
                   m.functions[op.aux].udf_bwd_fn < m.functions.size()));
  const uint32_t target_fn =
      valid_callee ? (is_bwd ? m.functions[op.aux].udf_bwd_fn : op.aux) : kNone;
  const void* fn_ptr = (valid_callee && resolve_fn && call_fn &&
                        pool.active_depth < kMaxNativeUdfDepth)
                           ? resolve_fn(resolve_ctx, target_fn)
                           : nullptr;
  if (!fn_ptr) {
    return exec_call_udf_trampoline(m, caller_fn, caller_frame, call_op);
  }

  std::unique_ptr<UdfActivation> owned;
  struct NativeUnwindGuard {
    UdfActivationPool& pool;
    std::unique_ptr<UdfActivation>& owned;
    bool pushed = false;
    bool committed = false;
    ~NativeUnwindGuard() {
      if (pushed) {
        pool.active_stack.pop_back();
        --pool.active_depth;
      }
      if (owned) udf_recycle(pool, std::move(owned));
      // Only reset retained activations once the outermost native call unwinds
      // so multi_sweep parents borrowed from pool.retained stay valid.
      if (!committed && pool.active_depth == 0) pool.reset_all();
    }
  } guard{pool, owned};

  try {
    double entry_lp_adj = 0.0;
    UdfActivation* act =
        is_bwd
            ? udf_setup_backward(m, pool, caller_fn, caller_frame, call_op,
                                 pool.active_depth + 1, 0, entry_lp_adj, owned)
            : udf_setup_forward(m, pool, caller_frame, call_op,
                                pool.active_depth + 1, 0, owned);
    pool.active_stack.push_back(act);
    guard.pushed = true;
    ++pool.active_depth;
    const int32_t rc = call_fn(fn_ptr, &act->frame);
    if (rc != 0) [[unlikely]] {
      caller_frame.exception = act->frame.exception;
      return 1;
    }
    if (pool.interrupt_check && pool.interrupt_check())
      throw std::runtime_error("StanLIR: recursive UDF execution interrupted");
    if (!is_bwd)
      udf_finish_forward(m, pool, op, *act, owned, caller_frame, 0);
    else
      udf_finish_backward(m, pool, op, target_fn, *act, owned, entry_lp_adj,
                          caller_fn, caller_frame);
    guard.committed = true;
    return 0;
  } catch (...) {
    caller_frame.exception = std::current_exception();
    return 1;
  }
}

int32_t interpret(const Module& m, uint32_t fn_idx, IrFrame& frame) noexcept {
  BlockPlanCache block_plans;
  VmScratch sc;
  return run_direct_function(m, fn_idx, frame, Skips{}, sc, &block_plans);
}

int32_t interpret_op(const Module& m, uint32_t fn_idx, IrFrame& frame,
                     OpId oi) noexcept {
  try {
    DirectEval eval(m, fn_idx, frame, Skips{}, nullptr);
    return eval.exec_op(oi, m.op(oi));
  } catch (...) {
    frame.exception = std::current_exception();
    return 1;
  }
}

int32_t interpret_assign_values(const Module& m, uint32_t fn_idx,
                                IrFrame& frame, const ValueId* src,
                                const ValueId* dst, size_t n,
                                bool parallel) noexcept {
  try {
    DirectEval eval(m, fn_idx, frame, Skips{}, nullptr);
    eval.assign_values(src, dst, n, parallel);
    return 0;
  } catch (...) {
    frame.exception = std::current_exception();
    return 1;
  }
}

static void init_activation_sites(const Module& m, UdfActivation& act) {
  init_kernel_site_storage(m, act.ctxs, act.states, act.state_ptrs,
                           act.state_stacks);
}

bool is_dyn_solver_opcode(uint16_t opcode) noexcept {
  switch (opcode) {
    case OP_ODE:
    case OP_ODE_ADJOINT:
    case OP_DAE:
    case OP_ALGEBRA_SOLVER:
    case OP_QUADRATURE:
    case OP_LAPLACE_MARGINAL:
    case OP_LAPLACE_LATENT_RNG:
    case OP_LAPLACE_LATENT_SOLVE:
      return true;
    default:
      return false;
  }
}
UdfActivation::UdfActivation() noexcept = default;
UdfActivation::~UdfActivation() = default;

size_t UdfActivation::approx_bytes() const noexcept {
  size_t total = sizeof(UdfActivation);
  total += vals.capacity() * sizeof(double);
  total += adj.capacity() * sizeof(double);
  total += static_cast<size_t>(frame.tape.f64_cap) * sizeof(double);
  total += (static_cast<size_t>(frame.tape.bit_cap) + 7u) / 8u;
  total += static_cast<size_t>(frame.tape.trip_cap) * sizeof(int64_t);
  total += dyn_pool.bytes_allocated();
  if (op_cache) {
    total += sizeof(FrameOpCache);
    if (op_cache->block_bank_cap > 0)
      total += static_cast<size_t>(op_cache->block_bank_cap) + 128u;
  }
  total += ctxs.capacity() * sizeof(KernelCtx);
  total += states.capacity() * sizeof(std::unique_ptr<KernelState>);
  total += state_ptrs.capacity() * sizeof(KernelState*);
  total += state_stacks.capacity() * sizeof(KernelStateStack);
  for (const KernelStateStack& s : state_stacks)
    total += s.pool.capacity() * sizeof(std::unique_ptr<KernelState>);
  return total;
}

void UdfActivation::reset_for_reuse() noexcept {
  frame.tape.reset();
  for (KernelStateStack& s : state_stacks) s.reset();
  frame.lp = 0.0;
  frame.lp_comp = 0.0;
  frame.lp_prefix = 0.0;
  frame.lp_adj = 1.0;
  frame.exception = nullptr;
  frame.reverse_ready = false;
  fn_idx = kNone;
  bwd_fn = kNone;
  is_lp = false;
  compensated = false;
}

void UdfActivation::rewind_for_sweep() noexcept {
  frame.tape.rewind_cursors();
  for (KernelStateStack& s : state_stacks) s.rewind_cursor();
  frame.exception = nullptr;
}

void UdfActivationPool::reset_all() noexcept {
  for (auto& a : retained) {
    if (!a) continue;
    const size_t now = a->approx_bytes();
    if (now >= a->charged_bytes) {
      live_bytes += (now - a->charged_bytes);
    } else {
      const size_t dec = a->charged_bytes - now;
      live_bytes = live_bytes > dec ? (live_bytes - dec) : 0;
    }
    a->charged_bytes = now;
    a->reset_for_reuse();
    if (live_bytes > byte_limit) {
      live_bytes -= a->charged_bytes;
      a->charged_bytes = 0;
      a.reset();
      continue;
    }
    try {
      free_list.push_back(std::move(a));
    } catch (...) {
      if (live_bytes >= a->charged_bytes)
        live_bytes -= a->charged_bytes;
      else
        live_bytes = 0;
      a->charged_bytes = 0;
      a.reset();
    }
  }
  retained.clear();
  act_cursor = 0;
}

void UdfActivationPool::release_free_list() noexcept {
  for (auto& a : free_list) {
    if (!a) continue;
    if (live_bytes >= a->charged_bytes)
      live_bytes -= a->charged_bytes;
    else
      live_bytes = 0;
    a->charged_bytes = 0;
  }
  free_list.clear();
}

size_t UdfActivationPool::free_list_bytes() const noexcept {
  size_t total = 0;
  for (const auto& a : free_list)
    if (a) total += a->charged_bytes;
  return total;
}
