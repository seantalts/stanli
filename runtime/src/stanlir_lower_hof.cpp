// Higher-order lowering (reduce_sum, map_rect, laplace options/solve).
// Included inside unity_stanlir_build.cpp after stanlir_lower_dyn.cpp.

namespace stanli {
namespace ir {
namespace {

// Serial reduce_sum: one call of the partial sum over the whole slice, with
// bounds 1 and size(slice), as CmdStan's serial path does.
Val Lowerer::reduce_sum(const Expr& e) {
  if (e.args.size() < 3)
    refuse(
        "reduce_sum: expected a partial-sum function, a sliced argument, "
        "and a grainsize");
  if (e.args[0].kind != Expr::Var)
    refuse("reduce_sum: the partial-sum argument is not a function name");
  if (e.unsized.depth != 0 || e.unsized.leaf != UnsizedLeaf::Real)
    refuse("reduce_sum: result is not a real");
  const mir::FunDef& f = lookup_callback_fn(e, "reduce_sum", "partial-sum");
  if (f.arg_names.size() != e.args.size())
    refuse("reduce_sum: partial-sum arity does not match the call");

  const Val slice = expr(e.args[1]);
  if (slice.kind != ViewKind::Array ||
      (!slice.is_dyn() && slice.static_dims().empty()))
    refuse("reduce_sum: the sliced argument is not an array");
  const Val grainsize = expr(e.args[2]);
  if (!is_int_scalar(grainsize))
    refuse("reduce_sum: grainsize is not an integer scalar");
  // The shared arguments are evaluated before the empty-slice return, as
  // in C++.
  vector<Val> args{slice, Val{}, Val{}};
  vector<bool> vars{autodiff(e.args[1]), false, false};
  for (size_t k = 3; k < e.args.size(); ++k) {
    args.push_back(expr(e.args[k]));
    vars.push_back(!args.back().is_int && autodiff(e.args[k]));
  }
  const string positive = "reduce_sum grainsize must be positive";
  if (grainsize.known) {
    if (grainsize.kv[0] < 1) defer_domain(positive);
  } else {
    runtime_if(
        b_.cmp(CmpOp::Lt, materialize(grainsize), c1()),
        [&] { defer_domain(positive); }, [] {});
  }
  // An _lupdf functor inherits the caller's normalization; an _lpdf one
  // forces the normalized density.
  const bool propto = frame().propto && e.args[0].fn_propto;
  if (propto && opts.refuse_propto)
    refuse_cat(e.name,
               ": the terms propto drops depend on autodiff types that "
               "compile-time evaluation does not know");
  if (slice.is_dyn()) {
    const ValueId n_v = b_.dyn_dim(slice.v, 0);
    const ValueId total = if_one(
        b_, b_.cmp(CmpOp::Eq, n_v, c0()), [&] { return b_.constant(0.0); },
        [&] {
          vector<Val> dargs = args;
          dargs[1] = make_val(c1(), true);
          dargs[2] = make_val(n_v, true);
          check_inline_depth();
          const optional<Val> out = callee_body(f, dargs, vars, propto);
          if (!out || !out->scalar() || out->is_int)
            refuse("reduce_sum: partial sum is not a real");
          return as_real(*out);
        });
    if (opts.reduce_sum.enabled && opts.reduce_sum.thread_safe)
      reduce_sum_note(e, "dynamic slice runs serially in order");
    return make_val(total, false);
  }
  const int64_t n = slice.static_dims().front();
  const ReduceSumPolicy& policy = opts.reduce_sum;
  if (n == 0) {
    if (policy.enabled && policy.thread_safe)
      reduce_sum_fallbacks_.push_back("reduce_sum: empty slice");
    return known_scalar(0.0, false);
  }
  if (n > std::numeric_limits<int32_t>::max())
    refuse("reduce_sum: slice bound exceeds the Stan integer range");
  if (optional<Val> chunked =
          parallel_reduce_sum(e, f, args, vars, n, grainsize, propto))
    return *chunked;
  args[1] = known_scalar(1, true);
  args[2] = known_scalar((double)n, true);
  check_inline_depth();
  const size_t first_op = m_.num_ops();
  const optional<Val> out = callee_body(f, args, vars, propto);
  if (!out || !out->scalar() || out->is_int)
    refuse("reduce_sum: partial sum is not a real");
  // A serial compile of a call that has work enough for two chunks says
  // that threads would split it.
  if (policy.enabled && policy.thread_safe && policy.threads <= 1 &&
      reduce_sum_notice_.empty() && at_top_region() &&
      !observable_effects(f, funs_) &&
      ops_work_ns(m_, first_op, m_.num_ops()) >=
          2.0 * double(policy.min_chunk_ns))
    reduce_sum_notice_ = "reduce_sum over " + to_string(n) +
                         " elements runs on one thread; threads_per_chain "
                         "above 1 may split it across cores";
  return *out;
}

// The note names the partial-sum function, as the graph lowering's did.
void Lowerer::reduce_sum_note(const Expr& e, const string& why) {
  const string note = e.args[0].name + ": " + why;
  if (std::find(reduce_sum_fallbacks_.begin(), reduce_sum_fallbacks_.end(),
                note) == reduce_sum_fallbacks_.end())
    reduce_sum_fallbacks_.push_back(note);
}

Val Lowerer::chunk_view(const Val& v) const {
  if (v.is_dyn() || v.known || v.static_len() == 0 || !v.v.valid()) return v;
  const int64_t at = data_at_of(v.v.v);
  if (at < 0) return v;
  Val known = v;
  known.known = true;
  known.v = ValueId{};
  const int64_t len = v.scalar() ? 1 : v.static_len();
  known.kv.assign(m_.data_pool.begin() + at, m_.data_pool.begin() + at + len);
  return known;
}

// The legacy graph lowering's partition and work rule
// (try_lower_parallel_reduce_sum): reduce_sum_static cuts chunks of exactly
// the grainsize; reduce_sum cuts parfor_partition's chunks, fewer when the
// estimated work of a chunk is below policy.min_chunk_ns. Nothing reads the
// thread count, so every threads_per_chain lowers the same program, and
// one thread runs the same chunks in order (stanlir_parfor.hpp).
optional<Val> Lowerer::parallel_reduce_sum(const Expr& e, const mir::FunDef& f,
                                           const vector<Val>& args,
                                           const vector<bool>& vars, int64_t n,
                                           const Val& grainsize, bool propto) {
  const ReduceSumPolicy& policy = opts.reduce_sum;
  if (!policy.enabled) return nullopt;
  const auto decline = [&](const string& why) -> optional<Val> {
    reduce_sum_note(e, why);
    return nullopt;
  };
  if (!policy.thread_safe) {
    // Such a build only ever runs one thread per chain.
    if (policy.threads <= 1) return nullopt;
    return decline("within-chain workers require a TLS-safe native build");
  }
  if (opts.in_write_array || !passes_ || !at_top_region())
    return decline("retained control-flow or write-array context");
  if (n <= 1) return decline("slice has at most one element");
  if (!grainsize.known || grainsize.kv[0] < 1 ||
      grainsize.kv[0] > std::numeric_limits<int32_t>::max())
    return decline("grainsize is not a known positive integer");
  const int64_t grain = (int64_t)grainsize.kv[0];
  if (observable_effects(f, funs_))
    return decline("callback has observable effects");
  if (std::any_of(args.begin(), args.end(),
                  [](const Val& a) { return a.is_dyn(); }))
    return decline("dynamic argument runs serially in order");

  // The chunk programs' arguments: known values (data included) become
  // constants of each chunk; the others are kernel operands, of which each
  // chunk reads a window.
  vector<Val> view(args.size());
  vector<ValueId> operands;
  vector<Val> inputs;
  vector<int> operand_of(args.size(), -1);
  for (size_t k = 0; k < args.size(); ++k) {
    if (k == 1 || k == 2) continue;
    view[k] = chunk_view(args[k]);
    if (view[k].known || (!view[k].scalar() && view[k].static_len() == 0))
      continue;
    if (view[k].is_int)
      return decline("an integer argument is not known at compile time");
    if (!view[k].v.valid()) return decline("argument has no value");
    const auto same = std::find(operands.begin(), operands.end(), view[k].v);
    operand_of[k] = (int)(same - operands.begin());
    if (same == operands.end()) {
      operands.push_back(view[k].v);
      inputs.push_back(view[k]);
    }
  }
  const Val& slice = view[0];
  const int64_t elem = slice.static_len() / n;

  const bool fixed = e.name == "reduce_sum_static";
  const auto dynamic_chunks = [&](int64_t cap) {
    return std::min<int64_t>(parfor_partition(n, grain, cap).chunks,
                             policy.max_chunks);
  };
  int64_t chunks =
      fixed ? 1 + (n - 1) / grain : dynamic_chunks(kParForMaxChunks);
  if (chunks <= 1) return decline("grainsize selects one chunk");
  if (chunks > policy.max_chunks)
    return decline("partition exceeds reduce_sum_max_chunks");

  // When the slice is a live operand (not compile-time data) and the partial
  // sum body never mentions the `start` or `end` parameter names, every chunk
  // of equal length produces an identical StanLirProgram and can share one
  // lowered + JIT-compiled program instead of lowering once per chunk.
  const bool share_by_len = [&] {
    if (slice.known || f.arg_names.size() < 3) return false;
    const string& start_name = f.arg_names[1];
    const string& end_name = f.arg_names[2];
    auto uses_bound = [&](const mir::Expr& ex) {
      return ex.kind == Expr::Var &&
             (ex.name == start_name || ex.name == end_name);
    };
    std::set<string> seen;
    auto no_stmt_hit = [](const mir::Stmt&) { return false; };
    for (const mir::Stmt& st : f.body)
      if (mir::any_mir_stmt(st, nullptr, &seen, false, no_stmt_hit, uses_bound))
        return false;
    return true;
  }();
  std::map<int64_t, std::shared_ptr<const StanLirProgram>> program_by_len;

  struct Chunk {
    std::shared_ptr<const StanLirProgram> program;
    vector<ReduceSumSpec::Window> windows;
  };
  string why;
  const auto lower_chunk = [&](int64_t c, int64_t total) -> optional<Chunk> {
    const ParForPartition partition{n, total};
    const int64_t first = fixed ? c * grain : partition.begin(c);
    const int64_t last = fixed ? std::min(n, first + grain) : partition.end(c);
    const int64_t chunk_len = last - first;
    vector<Val> chunk_args = view;
    vector<bool> live(args.size(), false);
    Val& part = chunk_args[0];
    part.mut_raw_dims()[0] = chunk_len;
    part.set_raw_len(chunk_len * elem);
    if (slice.known)
      part.kv.assign(slice.kv.begin() + first * elem,
                     slice.kv.begin() + last * elem);
    chunk_args[1] = known_scalar((double)(first + 1), true);
    chunk_args[2] = known_scalar((double)last, true);
    Chunk out;
    int64_t at = 0;
    for (size_t k = 0; k < args.size(); ++k) {
      if (operand_of[k] < 0) continue;
      const Val& a = chunk_args[k];
      const int64_t len = a.scalar() ? 1 : a.static_len();
      if (len == 0) continue;
      live[k] = true;
      out.windows.push_back(
          {operand_of[k], k == 0 ? first * elem : 0, len, at, (bool)vars[k]});
      at += len;
    }
    if (share_by_len) {
      auto it = program_by_len.find(chunk_len);
      if (it != program_by_len.end()) {
        out.program = it->second;
        return out;
      }
    }
    LowerResult lr =
        lower_reduce_chunk(funs_, f, chunk_args, live, vars, propto,
                           pullback_depth_ > 0, *passes_, opts.higher_order);
    if (!lr.ok) {
      why = lr.why;
      return nullopt;
    }
    out.program = std::move(lr.program);
    if (share_by_len) program_by_len[chunk_len] = out.program;
    return out;
  };
  optional<Chunk> first_chunk = lower_chunk(0, chunks);
  if (!first_chunk) return decline("child lowering: " + why);
  if (policy.min_chunk_ns > 0) {
    const double min_ns = double(policy.min_chunk_ns);
    const double chunk_ns = program_work_ns(*first_chunk->program);
    const double total_ns = chunk_ns * double(chunks);
    int64_t affordable = 0;
    if (fixed) {
      affordable =
          (!std::isfinite(chunk_ns) || chunk_ns >= min_ns) ? chunks : 0;
    } else {
      const double raw = total_ns / min_ns;
      if (!std::isfinite(raw) || raw >= double(chunks))
        affordable = chunks;
      else if (raw > 0.0)
        affordable = static_cast<int64_t>(raw);
    }
    if (affordable < 2) {
      const double total_us = total_ns / 1000.0;
      const int64_t us_i =
          (std::isfinite(total_us) && total_us > 0.0 && total_us < 1e15)
              ? static_cast<int64_t>(total_us)
              : 0;
      return decline("estimated work is below the dispatch cost (" +
                     to_string(us_i) + " us for the slice)");
    }
    // Fewer, longer chunks for cheap work, but none longer than
    // kParForMaxChunkLen.
    const int64_t affordable_chunks =
        fixed ? chunks : dynamic_chunks(affordable);
    if (affordable_chunks != chunks) {
      chunks = affordable_chunks;
      first_chunk = lower_chunk(0, chunks);
      if (!first_chunk) return decline("child lowering: " + why);
    }
  }
  auto spec = std::make_shared<ReduceSumSpec>();
  vector<bool> active(operands.size(), false);
  const auto add_child = [&](Chunk& chunk) {
    ReduceSumSpec::Child child;
    child.program = std::move(chunk.program);
    for (const auto& w : chunk.windows) {
      if (w.active) active[(size_t)w.input] = true;
      child.windows.push_back(w);
    }
    spec->children.push_back(std::move(child));
  };
  add_child(*first_chunk);
  for (int64_t c = 1; c < chunks; ++c) {
    optional<Chunk> chunk = lower_chunk(c, chunks);
    if (!chunk) return decline("child lowering: " + why);
    add_child(*chunk);
  }

  // KernelShape allows at most 6 inputs. Pack the smallest operands within each
  // activity class so active/inactive operands are never mixed (avoiding
  // spurious adjoint allocation/merges) and large operands stay zero-copy.
  if (inputs.size() > 6) {
    const auto elem_len = [&](size_t k) -> int64_t {
      return inputs[k].scalar() ? 1 : inputs[k].static_len();
    };
    vector<size_t> act_idx, inact_idx;
    for (size_t k = 0; k < inputs.size(); ++k)
      (active[k] ? act_idx : inact_idx).push_back(k);
    const auto by_len = [&](size_t a, size_t b) {
      const int64_t la = elem_len(a), lb = elem_len(b);
      return la != lb ? la < lb : a < b;
    };
    std::sort(act_idx.begin(), act_idx.end(), by_len);
    std::sort(inact_idx.begin(), inact_idx.end(), by_len);

    const auto pack_cost = [&](const vector<size_t>& grp, size_t slots) {
      if (grp.size() <= slots) return int64_t{0};
      const size_t n_pack = grp.size() - slots + 1;
      int64_t cost = 0;
      for (size_t i = 0; i < n_pack; ++i) cost += elem_len(grp[i]);
      return cost;
    };
    size_t best_a = 0, best_b = 0;
    if (act_idx.empty()) {
      best_b = 6;
    } else if (inact_idx.empty()) {
      best_a = 6;
    } else {
      int64_t best_cost = std::numeric_limits<int64_t>::max();
      for (size_t sa = 1; sa <= 5; ++sa) {
        const size_t sb = 6 - sa;
        if (sa > act_idx.size() && sb > inact_idx.size()) continue;
        const size_t eff_a = std::min(sa, act_idx.size());
        const size_t eff_b = std::min(sb, inact_idx.size());
        const int64_t c =
            pack_cost(act_idx, eff_a) + pack_cost(inact_idx, eff_b);
        if (c < best_cost) {
          best_cost = c;
          best_a = eff_a;
          best_b = eff_b;
        }
      }
    }

    vector<Val> new_inputs;
    vector<bool> new_active;
    vector<int> new_slot(inputs.size(), -1);
    vector<int64_t> extra_off(inputs.size(), 0);
    const auto emit_group = [&](const vector<size_t>& grp, size_t slots,
                                bool is_act) {
      if (grp.empty()) return;
      size_t start_direct = 0;
      if (grp.size() > slots) {
        const size_t n_pack = grp.size() - slots + 1;
        vector<ValueId> parts;
        parts.reserve(n_pack);
        int64_t total = 0;
        const int slot = static_cast<int>(new_inputs.size());
        for (size_t i = 0; i < n_pack; ++i) {
          const size_t k = grp[i];
          new_slot[k] = slot;
          extra_off[k] = total;
          total += elem_len(k);
          parts.push_back(inputs[k].v);
        }
        Val joined = make_vec_val(ViewKind::Vector, total);
        joined.v = b_.concat(parts);
        new_inputs.push_back(joined);
        new_active.push_back(is_act);
        start_direct = n_pack;
      }
      for (size_t i = start_direct; i < grp.size(); ++i) {
        const size_t k = grp[i];
        new_slot[k] = static_cast<int>(new_inputs.size());
        extra_off[k] = 0;
        new_inputs.push_back(inputs[k]);
        new_active.push_back(is_act);
      }
    };
    emit_group(act_idx, best_a, true);
    emit_group(inact_idx, best_b, false);
    for (auto& child : spec->children)
      for (auto& w : child.windows) {
        const size_t old = static_cast<size_t>(w.input);
        w.offset += extra_off[old];
        w.input = new_slot[old];
      }
    inputs = std::move(new_inputs);
    active = std::move(new_active);
  }
  uint8_t mask = ad_mask_of(active);
  reduce_sum_chunks_.push_back(chunks);
  if (policy.threads <= 1 && reduce_sum_notice_.empty())
    reduce_sum_notice_ =
        "reduce_sum over " + to_string(n) + " elements runs its " +
        to_string(chunks) +
        " chunks on one thread; threads_per_chain above 1 may run them "
        "across cores with the same results";
  return kernel(OP_REDUCE_SUM, inputs, known_scalar(0.0, false), 0, mask, {},
                e.name, std::move(spec));
}

Val Lowerer::map_rect(const Expr& e) {
  if (e.args.size() != 5)
    refuse(
        "map_rect: expected function, shared parameters, job parameters, "
        "real data, and integer data");
  if (e.args[0].kind != Expr::Var)
    refuse("map_rect: callback argument is not a function name");
  if (e.unsized.depth != 0 || e.unsized.leaf != UnsizedLeaf::Vector)
    refuse("map_rect: result is not a vector");
  const mir::FunDef& f = lookup_callback_fn(e, "map_rect", "callback");
  if (f.arg_names.size() != 4)
    refuse("map_rect: callback arity does not match the call");

  const Val shared = expr(e.args[1]);
  const Val jobs = expr(e.args[2]);
  const Val real_data = expr(e.args[3]);
  const Val ints = expr(e.args[4]);
  if (shared.kind != ViewKind::Vector)
    refuse("map_rect: shared parameters are not a vector");
  if (jobs.kind != ViewKind::Array || jobs.leaf != ViewKind::Vector)
    refuse("map_rect: job parameters are not an array of vectors");
  if (real_data.kind != ViewKind::Array || real_data.leaf != ViewKind::Flat)
    refuse("map_rect: real data are not a two-dimensional array");
  if (!ints.is_int || ints.kind != ViewKind::Array ||
      e.args[4].unsized.depth != 2)
    refuse("map_rect: integer data are not a two-dimensional array");
  if (jobs.is_dyn() || real_data.is_dyn() || ints.is_dyn()) {
    const Val jd = to_dyn(jobs, 2, Elem::F64);
    const Val rd = to_dyn(real_data, 2, Elem::F64);
    const Val id = to_dyn(ints, 2, Elem::I32);
    const ValueId n = b_.dyn_dim(jd.v, 0);
    reject_if_args(b_, b_.cmp(CmpOp::Ne, n, b_.dyn_dim(rd.v, 0)),
                   MessageError::InvalidArgument,
                   {"map_rect: job parameters and real data sizes mismatch"});
    reject_if_args(b_, b_.cmp(CmpOp::Ne, n, b_.dyn_dim(id.v, 0)),
                   MessageError::InvalidArgument,
                   {"map_rect: job parameters and int data sizes mismatch"});
    const bool shared_var = autodiff(e.args[1]);
    const bool jobs_var = autodiff(e.args[2]);
    const ValueId buf0 =
        b_.dyn_alloc({c0()}, Elem::F64, DynInitKind::Zero, ValueId{}, false);
    const ValueId used0 = c0();
    const auto [final_buf, final_used] = if_two(
        b_, b_.cmp(CmpOp::Gt, n, c0()),
        [&]() -> std::pair<ValueId, ValueId> {
          const vector<ValueId> lo = b_.for_loop(
              c0(), i32_sub1(b_, n), {buf0, used0},
              [&](ValueId j, const vector<ValueId>& accs) {
                const ValueId buf = accs[0];
                const ValueId used = accs[1];
                const ValueId j1 = i32_add(b_, j, c1());
                Expr j_idx;
                j_idx.kind = Expr::IndexSingle;
                j_idx.args.push_back(
                    make_temp_var_expr("__mr_j", true, false, false));
                TempBindingGuard guard(*this);
                guard.bind("__mr_j", Binding{make_val(j1, true), false}, false);
                const optional<Val> j_arg = try_dyn_indexed(jd, {j_idx});
                const optional<Val> r_arg = try_dyn_indexed(rd, {j_idx});
                const optional<Val> i_arg = try_dyn_indexed(id, {j_idx});
                if (!j_arg || !r_arg || !i_arg)
                  refuse("map_rect: failed to slice dynamic shard");
                check_inline_depth();
                const optional<Val> out = callee_body(
                    f, {shared, *j_arg, *r_arg, *i_arg},
                    {shared_var, jobs_var, false, false}, frame().propto);
                if (!out || out->kind != ViewKind::Vector)
                  refuse("map_rect: callback result is not a vector");
                const Val sv = to_dyn(to_real(*out), 1, Elem::F64);
                const ValueId add_n = b_.dyn_dim(sv.v, 0);
                constexpr int64_t kMaxVecElems = std::min<int64_t>(
                    std::numeric_limits<int32_t>::max(), kMaxDynElems);
                const ValueId f_max =
                    b_.constant(static_cast<double>(kMaxVecElems));
                const ValueId f_new =
                    b_.binary(BinaryOp::Add, b_.cast(CastOp::ToF64, used),
                              b_.cast(CastOp::ToF64, add_n));
                reject_if_args(
                    b_, b_.cmp(CmpOp::Gt, f_new, f_max), MessageError::Domain,
                    {"map_rect: output size exceeds dynamic vector limit"});
                const ValueId new_used = i32_add(b_, used, add_n);
                const ValueId cap = b_.dyn_dim(buf, 0);
                const ValueId grown = if_one(
                    b_, b_.cmp(CmpOp::Gt, new_used, cap),
                    [&] {
                      const ValueId f_dbl =
                          b_.binary(BinaryOp::Mul, b_.cast(CastOp::ToF64, cap),
                                    b_.constant(2.0));
                      const ValueId f_min =
                          b_.binary(BinaryOp::Fmax, f_dbl, b_.constant(16.0));
                      const ValueId f_need =
                          b_.binary(BinaryOp::Fmax, f_min, f_new);
                      const ValueId f_clamped =
                          b_.binary(BinaryOp::Fmin, f_need, f_max);
                      const ValueId new_cap = b_.cast(CastOp::ToI32, f_clamped);
                      ValueId next =
                          b_.dyn_alloc({new_cap}, Elem::F64, DynInitKind::Zero,
                                       ValueId{}, false);
                      next = dyn_1d_loop(
                          b_, next, used, [&](ValueId k, ValueId a) {
                            return b_.dyn_store(a, {k}, b_.dyn_load(buf, {k}));
                          });
                      return next;
                    },
                    [&] { return buf; });
                const ValueId written =
                    dyn_1d_loop(b_, grown, add_n, [&](ValueId k, ValueId a) {
                      return b_.dyn_store(a, {i32_add(b_, used, k)},
                                          b_.dyn_load(sv.v, {k}));
                    });
                return vector<ValueId>{written, new_used};
              });
          return {lo[0], lo[1]};
        },
        [&]() -> std::pair<ValueId, ValueId> { return {buf0, used0}; });
    const ValueId res = b_.dyn_view(final_buf, c0(), final_used, Elem::F64);
    return make_dyn_val(res, ViewKind::Vector, ViewKind::Flat, 1, false, 0);
  }
  const vector<int64_t> job_dims = array_dims(jobs);
  const vector<int64_t> real_dims = array_dims(real_data);
  if (job_dims.size() != 2)
    refuse("map_rect: job parameters are not an array of vectors");
  if (real_dims.size() != 2)
    refuse("map_rect: real data are not a two-dimensional array");
  const vector<int64_t> int_dims = array_dims(ints);
  const int64_t n = job_dims[0];
  // A stored integer array may omit a trailing singleton dimension; the
  // value count recovers it.
  const int64_t int_width =
      int_dims.size() == 2
          ? int_dims[1]
          : (ints.known && n != 0 ? (int64_t)ints.kv.size() / n : 0);
  if (n != real_dims[0] || (int_dims.size() == 2 && n != int_dims[0]) ||
      (ints.known && (int64_t)ints.kv.size() != n * int_width))
    refuse("map_rect: job parameters and job data sizes do not match");
  const int64_t job_width = job_dims[1];
  const int64_t real_width = real_dims[1];

  const bool shared_var = autodiff(e.args[1]);
  const bool jobs_var = autodiff(e.args[2]);
  vector<Val> outs;
  outs.reserve((size_t)n);
  bool any_dyn_out = false;
  for (int64_t job = 0; job < n; ++job) {
    Val job_shape;
    job_shape.kind = ViewKind::Vector;
    Val real_shape;
    real_shape.kind = ViewKind::Array;
    real_shape.set_raw_dims({real_width});
    vector<Val> args{
        shared, sub_range(jobs, job * job_width, job_width, job_shape),
        sub_range(real_data, job * real_width, real_width, real_shape)};
    // Arrays are stored outer-major, so one job's integers are contiguous.
    if (ints.known) {
      vector<long> row(ints.kv.begin() + job * int_width,
                       ints.kv.begin() + (job + 1) * int_width);
      args.push_back(known_int_array(row, {int_width}));
    } else {
      Val int_shape;
      int_shape.kind = ViewKind::Array;
      int_shape.set_raw_dims({int_width});
      int_shape.is_int = true;
      args.push_back(sub_range(ints, job * int_width, int_width, int_shape));
    }
    check_inline_depth();
    const optional<Val> out = callee_body(
        f, args, {shared_var, jobs_var, false, false}, frame().propto);
    if (!out || out->kind != ViewKind::Vector)
      refuse("map_rect: callback result is not a vector");
    if (out->is_dyn()) any_dyn_out = true;
    outs.push_back(*out);
  }
  if (any_dyn_out) {
    // Two-pass pre-sized concat: compute prefix offsets and total length once,
    // allocate one DynBuf, and copy each shard directly into its slice (O(S)).
    vector<Val> svs;
    vector<ValueId> lens;
    vector<ValueId> offs;
    svs.reserve(outs.size());
    lens.reserve(outs.size());
    offs.reserve(outs.size());
    ValueId total = c0();
    ValueId f_total = b_.constant(0.0);
    for (const Val& out : outs) {
      if (!out.is_dyn() && out.static_len() == 0) continue;
      const Val sv = to_dyn(to_real(out), 1, Elem::F64);
      const ValueId len_v = b_.dyn_dim(sv.v, 0);
      offs.push_back(total);
      lens.push_back(len_v);
      svs.push_back(sv);
      total = i32_add(b_, total, len_v);
      f_total =
          b_.binary(BinaryOp::Add, f_total, b_.cast(CastOp::ToF64, len_v));
    }
    constexpr int64_t kMaxVecElems =
        std::min<int64_t>(std::numeric_limits<int32_t>::max(), kMaxDynElems);
    reject_if_args(b_,
                   b_.cmp(CmpOp::Gt, f_total,
                          b_.constant(static_cast<double>(kMaxVecElems))),
                   MessageError::Domain,
                   {"map_rect: output size exceeds dynamic vector limit"});
    ValueId acc =
        b_.dyn_alloc({total}, Elem::F64, DynInitKind::Zero, ValueId{}, false);
    for (size_t j = 0; j < svs.size(); ++j) {
      const ValueId sv_v = svs[j].v;
      const ValueId off_v = offs[j];
      acc = dyn_1d_loop(b_, acc, lens[j], [&](ValueId k, ValueId a) {
        return b_.dyn_store(a, {i32_add(b_, off_v, k)}, b_.dyn_load(sv_v, {k}));
      });
    }
    return make_dyn_val(acc, ViewKind::Vector, ViewKind::Flat, 1, false, 0);
  }
  vector<ValueId> parts;
  int64_t total = 0;
  for (const Val& out : outs) {
    if (out.static_len() == 0) continue;
    parts.push_back(as_real(out));
    total += out.static_len();
  }
  Val r = make_vec_val(ViewKind::Vector, total);
  if (total == 0) {
    r.known = true;
    return r;
  }
  r.v = parts.size() == 1 ? parts[0] : b_.concat(parts);
  return r;
}

vector<Val> Lowerer::laplace_solve_multi(const Expr& call) {
  LowererCalls calls(*this);
  RegionValue packed_out;
  if (!opts.higher_order(call, calls, &packed_out))
    refuse_cat("higher-order call ", call.name);
  const Val packed = from_region(packed_out);
  if (packed.raw_len() < 0) refuse(call.name + ": invalid packed output size");
  int64_t n = 0;
  while (n + n * n < packed.raw_len()) ++n;
  if (n + n * n != packed.raw_len())
    refuse(call.name + ": malformed packed solve result");
  Val mean_v;
  mean_v.kind = ViewKind::Vector;
  mean_v.set_raw_len(n);
  if (n > 0) mean_v.v = b_.gather_run(packed.v, b_.constant_i32(0), (int32_t)n);
  Val chol_v = make_matrix_val(n, n);
  if (n > 0)
    chol_v.v = b_.reshape(
        b_.gather_run(packed.v, b_.constant_i32((int32_t)n), (int32_t)(n * n)),
        Type::mat((int32_t)n, (int32_t)n));
  return {std::move(mean_v), std::move(chol_v)};
}

vector<Val> Lowerer::generate_laplace_options_tuple(const Expr& call) {
  const Val a0 = expr(call.args[0]);
  Val theta0;
  if (a0.is_int && a0.scalar()) {
    if (!a0.known) refuse("generate_laplace_options(int): size must be known");
    const int64_t n = static_cast<int64_t>(a0.kv[0]);
    if (n < 0) refuse("generate_laplace_options(int): size must be >= 0");
    theta0.kind = ViewKind::Vector;
    theta0.set_raw_len(n);
    theta0.known = true;
    theta0.kv.assign((size_t)n, 0.0);
    if (n > 0) theta0.v = b_.broadcast(b_.constant(0.0), Type::vec((int32_t)n));
  } else if (!a0.is_int && a0.kind == ViewKind::Vector) {
    theta0 = a0;
  } else {
    refuse("generate_laplace_options: expected int size or vector theta_0");
  }
  return {std::move(theta0),        known_scalar(1.49012e-08, false),
          known_scalar(500, true),  known_scalar(1, true),
          known_scalar(1000, true), known_scalar(1, true)};
}

}  // namespace
}  // namespace ir
}  // namespace stanli
