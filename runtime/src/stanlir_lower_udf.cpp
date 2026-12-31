// Recursive UDF Tarjan SCC discovery and CallUdf/user_call lowering.
// Included inside unity_stanlir_build.cpp after stanlir_lower_hof.cpp.

namespace stanli {
namespace ir {
namespace {

static bool fun_name_is_lp(const std::string& name) {
  auto ends = [&](const char* suf) {
    const size_t n = std::strlen(suf);
    return name.size() >= n && name.compare(name.size() - n, n, suf) == 0;
  };
  return ends("_lp") || ends("_jacobian");
}

static void collect_udf_calls_expr(
    const Expr& e,
    const std::function<void(const std::string&, size_t, const std::string&)>&
        cb,
    bool* has_solver) {
  if (has_solver && mir::higher_order_call(e)) *has_solver = true;
  if (e.kind == Expr::FunApp && e.fn_lib == Expr::Lib::UserDefined)
    cb(e.name, e.args.size(), mir::function_key(e));
  for (const Expr& a : e.args) collect_udf_calls_expr(a, cb, has_solver);
}

static void collect_udf_calls_stmt(
    const Stmt& s,
    const std::function<void(const std::string&, size_t, const std::string&)>&
        cb,
    bool* has_target, bool* has_solver) {
  if (s.kind == Stmt::TargetPE && has_target) *has_target = true;
  if (s.has_init) collect_udf_calls_expr(s.init, cb, has_solver);
  for (const Expr& d : s.read_dims) collect_udf_calls_expr(d, cb, has_solver);
  for (const Expr& i : s.lhs_idx) collect_udf_calls_expr(i, cb, has_solver);
  collect_udf_calls_expr(s.rhs, cb, has_solver);
  collect_udf_calls_expr(s.target, cb, has_solver);
  for (const Expr& a : s.fn_args) collect_udf_calls_expr(a, cb, has_solver);
  collect_udf_calls_expr(s.lower, cb, has_solver);
  collect_udf_calls_expr(s.upper, cb, has_solver);
  collect_udf_calls_expr(s.cond, cb, has_solver);
  if (auto call = mir::user_defined_statement_call(s))
    collect_udf_calls_expr(*call, cb, has_solver);
  for (const Stmt& c : s.body)
    collect_udf_calls_stmt(c, cb, has_target, has_solver);
}

static std::shared_ptr<RecUdfState> compute_recursive_udf_sccs(
    const FunMap* funs) {
  if (!funs || funs->empty()) return nullptr;
  std::vector<const mir::FunDef*> nodes;
  std::map<std::string, size_t> by_key;
  std::map<std::pair<std::string, size_t>, std::vector<size_t>> by_name_arity;
  std::set<const mir::FunDef*> seen_ptrs;
  for (const auto& kv : *funs) {
    const mir::FunDef* fp = kv.second;
    if (!fp || !seen_ptrs.insert(fp).second) continue;
    const size_t idx = nodes.size();
    nodes.push_back(fp);
    by_key[mir::function_key(*fp)] = idx;
    by_name_arity[{fp->name, fp->arg_names.size()}].push_back(idx);
  }
  const size_t N = nodes.size();
  std::vector<std::vector<size_t>> adj(N);
  std::vector<bool> node_lp(N, false), node_solver(N, false);
  for (size_t u = 0; u < N; ++u) {
    const mir::FunDef* fp = nodes[u];
    bool has_target = fun_name_is_lp(fp->name);
    bool has_solver = false;
    auto add_edge = [&](const std::string& name, size_t arity,
                        const std::string& key) {
      auto it = by_key.find(key);
      if (it != by_key.end()) {
        adj[u].push_back(it->second);
        return;
      }
      auto nit = by_name_arity.find({name, arity});
      if (nit != by_name_arity.end())
        for (size_t v : nit->second) adj[u].push_back(v);
    };
    for (const Stmt& st : fp->body)
      collect_udf_calls_stmt(st, add_edge, &has_target, &has_solver);
    node_lp[u] = has_target;
    node_solver[u] = has_solver;
  }

  std::vector<int> index(N, -1), lowlink(N, 0), on_stack(N, 0);
  std::vector<size_t> st;
  int next_idx = 0;
  auto state = std::make_shared<RecUdfState>();
  std::function<void(size_t)> dfs = [&](size_t u) {
    index[u] = lowlink[u] = next_idx++;
    st.push_back(u);
    on_stack[u] = 1;
    for (size_t v : adj[u]) {
      if (index[v] == -1) {
        dfs(v);
        lowlink[u] = std::min(lowlink[u], lowlink[v]);
      } else if (on_stack[v]) {
        lowlink[u] = std::min(lowlink[u], index[v]);
      }
    }
    if (lowlink[u] == index[u]) {
      std::vector<size_t> scc;
      while (true) {
        const size_t w = st.back();
        st.pop_back();
        on_stack[w] = 0;
        scc.push_back(w);
        if (w == u) break;
      }
      bool is_rec = scc.size() > 1;
      if (!is_rec) {
        for (size_t v : adj[u])
          if (v == u) {
            is_rec = true;
            break;
          }
      }
      if (is_rec) {
        bool any_lp = false;
        bool any_solver = false;
        for (size_t w : scc) {
          any_lp = any_lp || node_lp[w];
          any_solver = any_solver || node_solver[w];
        }
        for (size_t w : scc) {
          state->rec_fns.insert(nodes[w]);
          if (any_lp) state->lp_fns.insert(nodes[w]);
          if (any_solver) state->solver_fns.insert(nodes[w]);
        }
      }
    }
  };
  for (size_t u = 0; u < N; ++u)
    if (index[u] == -1) dfs(u);
  if (state->rec_fns.empty()) return nullptr;
  bool changed = true;
  while (changed) {
    changed = false;
    for (size_t u = 0; u < N; ++u) {
      if (state->lp_fns.count(nodes[u]) || !state->rec_fns.count(nodes[u]))
        continue;
      for (size_t v : adj[u]) {
        if (state->lp_fns.count(nodes[v])) {
          state->lp_fns.insert(nodes[u]);
          changed = true;
          break;
        }
      }
    }
  }
  return state;
}

optional<Val> Lowerer::try_recursive_udf_call(const Expr& e,
                                              const mir::FunDef& f,
                                              bool void_call) {
  if (in_prepare_data_) return nullopt;
  if (!rec_udfs_checked_) {
    rec_udfs_checked_ = true;
    if (!rec_udfs_) rec_udfs_ = compute_recursive_udf_sccs(funs_);
  }
  if (!rec_udfs_ || !rec_udfs_->rec_fns.count(&f)) return nullopt;
  if (f.vjp_fn() || f.grad_fn())
    refuse_cat(f.name, ": @vjp/@grad is unsupported on recursive UDFs");
  if (f.results.size() > 1)
    refuse_cat(f.name, ": tuple return is unsupported on recursive UDFs");
  if (f.arg_names.size() != e.args.size())
    refuse_cat("call of ", f.name, " with the wrong number of arguments");

  const bool propto = frame().propto && mir::inherits_propto(e);
  vector<Val> raw_args;
  vector<Type> param_types;
  vector<bool> vars;
  raw_args.reserve(e.args.size());
  param_types.reserve(e.args.size());
  vars.reserve(e.args.size());
  bool any_dyn = false;
  bool any_known = false;

  for (size_t k = 0; k < e.args.size(); ++k) {
    const Expr& a = e.args[k];
    Val av = expr(a);
    const mir::UnsizedView& view = f.arg_views[k];
    const Type pt = canonical_rec_view_type(view);
    const bool act = pt.elem != Elem::I32 && autodiff(a);
    if (av.is_dyn()) any_dyn = true;
    if (av.known) any_known = true;
    raw_args.push_back(std::move(av));
    param_types.push_back(pt);
    vars.push_back(act);
  }

  // Speculative bounded inlining for data-known recursive calls: try inlining
  // directly into the caller within (max_depth, max_ops) so constant folding
  // and kForBlock SIMD see straight-line IR; bail out cleanly to CallUdf on
  // depth/op-budget overflow, runtime-guarded branches/loops, or kDyn values.
  if (spec_inline_) {
    if (any_dyn || runtime_ifs_ > 0 || runtime_loops_ > 0 ||
        spec_inline_->depth + 1 > spec_inline_->max_depth ||
        ++spec_inline_->calls > spec_inline_->max_calls ||
        m_.num_ops() - spec_inline_->start_ops > spec_inline_->max_ops)
      throw SpecInlineBail{};
    DepthGuard depth_guard(spec_inline_->depth);
    optional<Val> out = function_body(f, raw_args, vars, propto);
    if ((out && out->is_dyn()) ||
        m_.num_ops() - spec_inline_->start_ops > spec_inline_->max_ops)
      throw SpecInlineBail{};
    if (void_call) return known_scalar(0, true);
    if (!out) refuse_cat(f.name, " returned no value");
    return *out;
  }

  if (whole_model_ && !any_dyn && any_known && runtime_ifs_ == 0 &&
      runtime_loops_ == 0 && !rec_udfs_->solver_fns.count(&f)) {
    OpenSnapshot open{*this, std::make_unique<LoopSnapshot>(take_snapshot())};
    ++open_snapshots_;
    const size_t start_ops = m_.num_ops();
    spec_inline_ = RecInlineBudget{1, 32, start_ops, 512, 1, 512};
    try {
      optional<Val> out = function_body(f, raw_args, vars, propto);
      if ((out && out->is_dyn()) ||
          m_.num_ops() - start_ops > spec_inline_->max_ops)
        throw SpecInlineBail{};
      spec_inline_.reset();
      if (void_call) return known_scalar(0, true);
      if (!out) refuse_cat(f.name, " returned no value");
      return *out;
    } catch (const SpecInlineBail&) {
      restore_snapshot(*open.at);
      spec_inline_.reset();
    } catch (...) {
      spec_inline_.reset();
      throw;
    }
  }

  vector<ValueId> arg_ids;
  arg_ids.reserve(raw_args.size());
  std::string sig_key = mir::function_key(f);
  sig_key += propto ? "|p1|" : "|p0|";

  for (size_t k = 0; k < raw_args.size(); ++k) {
    Val av = raw_args[k];
    const Type& pt = param_types[k];
    const bool act = vars[k];
    ValueId aid;
    if (pt.is_dyn()) {
      Val dv = to_dyn(av, pt.rank, pt.elem);
      aid = dv.v;
    } else if (pt.elem == Elem::I32) {
      aid = av.known ? b_.constant_i32(static_cast<int32_t>(av.kv[0]))
                     : materialize(av);
    } else {
      av = to_real(av);
      aid = av.known ? b_.constant(av.kv[0]) : materialize(av);
    }
    arg_ids.push_back(aid);
    sig_key += (act ? '1' : '0');
    sig_key += ':';
    sig_key += std::to_string(static_cast<int>(pt.elem));
    sig_key += ':';
    sig_key += std::to_string(pt.rank);
    sig_key += ':';
    sig_key += std::to_string(pt.has(kMatrixLeaf) ? 1 : 0);
    sig_key += ';';
  }

  vector<Type> out_types;
  if (!f.results.empty())
    out_types.push_back(canonical_rec_view_type(f.results[0]));

  uint32_t ufn = kNone;
  auto it = rec_udfs_->fn_map.find(sig_key);
  if (it != rec_udfs_->fn_map.end() && it->second < m_.functions.size() &&
      m_.functions[it->second].callable_udf) {
    ufn = it->second;
  } else {
    Lowerer sub(m_, funs_);
    sub.opts = opts;
    sub.rec_udfs_ = rec_udfs_;
    sub.rec_udfs_checked_ = true;
    sub.whole_model_ = false;
    sub.begin(FunctionRole::LogProb);
    ufn = sub.fn_;
    m_.functions[ufn].callable_udf = true;
    rec_udfs_->fn_map[sig_key] = ufn;

    try {
      vector<Val> pvals;
      pvals.reserve(param_types.size());
      for (size_t k = 0; k < param_types.size(); ++k) {
        const Type& pt = param_types[k];
        const bool act = vars[k];
        const ValueId pv = sub.b_.param(pt, act, act);
        pvals.push_back(sub.make_rec_param_val(pv, pt, f.arg_views[k]));
      }
      optional<Val> out = sub.function_body(f, pvals, vars, propto);
      if (!out_types.empty()) {
        if (!out) refuse_cat(f.name, " returned no value");
        const Type& rt = out_types[0];
        ValueId rv;
        if (rt.is_dyn()) {
          rv = sub.to_dyn(rt.elem == Elem::I32 ? *out : sub.to_real(*out),
                          rt.rank, rt.elem)
                   .v;
        } else if (rt.elem == Elem::I32) {
          rv = out->known
                   ? sub.b_.constant_i32(static_cast<int32_t>(out->kv[0]))
                   : sub.materialize(*out);
        } else {
          Val rr = sub.to_real(*out);
          rv = rr.known ? sub.b_.constant(rr.kv[0]) : sub.materialize(rr);
        }
        sub.b_.set_results({rv});
      } else {
        sub.b_.set_results({});
      }
    } catch (...) {
      rec_udfs_->fn_map.erase(sig_key);
      throw;
    }
  }

  vector<ValueId> outs;
  outs.reserve(out_types.size());
  for (const Type& rt : out_types) outs.push_back(b_.new_value(rt));
  const bool is_lp = rec_udfs_->lp_fns.count(&f) != 0;
  const uint8_t law = is_lp ? kCallUdfLp : 0;
  b_.emit(OpKind::CallUdf, static_cast<uint16_t>(CallUdfMode::Forward), arg_ids,
          outs, ufn, law, kEffect | kMayThrow);
  if (void_call || outs.empty()) return known_scalar(0, true);
  return make_rec_param_val(outs[0], out_types[0], f.results[0]);
}

struct SpeculativeSolverRecFallback {};

Val Lowerer::user_call(const Expr& e, const mir::FunDef& f, bool void_call) {
  auto inline_call = [&]() -> Val {
    if (f.arg_names.size() != e.args.size())
      refuse_cat("call of ", f.name, " with the wrong number of arguments");
    check_inline_depth();
    vector<Val> args;
    vector<bool> vars;
    std::map<string, Expr> formal_exprs;
    for (size_t k = 0; k < e.args.size(); ++k) {
      const Expr& a = e.args[k];
      args.push_back(expr(a));
      vars.push_back(!args.back().is_int && autodiff(a));
      // A data actual: a data name, or an expression of the caller's data
      // formals (`2 * c` where c is one), which literalize_locals rewrites
      // into data names.
      if (a.data_only || !autodiff(a)) {
        Expr literal = a;
        if (literalize_locals(&literal))
          formal_exprs.emplace(f.arg_names[k], std::move(literal));
      }
    }
    pending_formal_exprs_ = std::move(formal_exprs);
    const bool propto = frame().propto && mir::inherits_propto(e);
    const bool any_var =
        std::any_of(vars.begin(), vars.end(), [](bool v) { return v; });
    optional<mir::FunDef> check_only;
    if (stdlib_depth_ > 0 && propto && !any_var && !void_call && !f.grad_fn())
      check_only = mir::density_check_only_prefix(f);
    // A @vectorize density with propto runs its lowered SSA body through
    // prune_additive_terms to drop additive terms that read no autodiff
    // argument while preserving non-finite support guards and throwing /
    // side-effect checks.
    const bool prune_user = !check_only && propto && e.fn_propto &&
                            stdlib_depth_ == 0 && mir::propto_user_density(f) &&
                            vars.size() <= 32;
    const size_t start_op = m_.region(b_.current_region()).ops.size();
    bool used_custom = false;
    optional<Val> out =
        eval_function_with_vjp(f, args, vars, propto, check_only, &used_custom);
    if (!used_custom && prune_user && !void_call && out)
      prune_propto_scalar(start_op, args, vars, &*out);
    if (void_call) return known_scalar(0, true);
    if (!out) refuse_cat(f.name, " returned no value");
    return *out;
  };
  if (!in_prepare_data_) {
    if (!rec_udfs_checked_) {
      rec_udfs_checked_ = true;
      if (!rec_udfs_) rec_udfs_ = compute_recursive_udf_sccs(funs_);
    }
    if (rec_udfs_ && rec_udfs_->rec_fns.count(&f)) {
      const bool in_rec_udf = !whole_model_ && m_.functions[fn_].callable_udf;
      const bool is_solver_rec = rec_udfs_->solver_fns.count(&f) != 0;
      if (!is_solver_rec || in_rec_udf) {
        if (optional<Val> rec = try_recursive_udf_call(e, f, void_call))
          return *rec;
      } else if (speculative_solver_rec_depth_ > 0) {
        // Bounded compile-time specialization for solver-containing recursive
        // SCCs (e.g. mutual recursion terminating on known data args like
        // primarycensored_lcdf -> primarycensored_truncation_bounds ->
        // primarycensored_lcdf). Bail out immediately if recursion continues.
        constexpr int kMaxSpeculativeSolverRecDepth = 3;
        if (speculative_solver_rec_depth_ >= kMaxSpeculativeSolverRecDepth)
          throw SpeculativeSolverRecFallback{};
        const DepthGuard dg(speculative_solver_rec_depth_, true);
        return inline_call();
      } else {
        // Top-level call to a solver-containing recursive SCC: try normal
        // inlining first so known-data specialization stays 100% inlined and
        // native JIT-compiled; fall back cleanly to CallUdf on deeper
        // recursion or refusal.
        {
          const size_t saved_frames = frames_.size();
          const size_t saved_scopes = scopes_.size();
          OpenSnapshot open{*this,
                            std::make_unique<LoopSnapshot>(take_snapshot())};
          ++open_snapshots_;
          try {
            const DepthGuard dg(speculative_solver_rec_depth_, true);
            return inline_call();
          } catch (const SpeculativeSolverRecFallback&) {
          } catch (const Refuse&) {
          }
          frames_.resize(saved_frames);
          scopes_.resize(saved_scopes);
          trim_scope_decls(saved_scopes);
          pending_formal_exprs_.clear();
          restore_snapshot(*open.at);
        }
        if (optional<Val> rec = try_recursive_udf_call(e, f, void_call))
          return *rec;
      }
    }
  }
  return inline_call();
}

Val Lowerer::grad_call(const mir::FunDef& f, const string& vg_name,
                       const vector<Val>& args, const vector<bool>& vars,
                       bool propto) {
  // stanc3's rule: the arguments that are neither data nor integers take a
  // partial, and vg returns the value and then one partial per such
  // argument, in order.
  bool any_var = false;
  const vector<size_t> diff = collect_diff_args(f, vars, &any_var);
  const mir::FunDef* vg = find_matching_fun(*funs_, vg_name, f.arg_views);
  if (vg == nullptr || vg->results.size() != 1 + diff.size())
    refuse_cat(f.name, ": no definition of its @grad function ", vg_name,
               " takes these argument types");
  // The derivative leaves through the CustomVjp. write_array, a call inside
  // a @vjp primal or pullback (pullback_depth_), and a call with no active
  // argument need only the value. So does a user function in a solver
  // callback, whose reverse sweeps then differentiate vg's value, as
  // CmdStan does (a user @vjp is refused there).
  const bool pullback =
      any_var && !opts.in_write_array && pullback_depth_ == 0 &&
      !(m_.functions[fn_].role == FunctionRole::Callback && stdlib_depth_ == 0);
  // vg's formals may have other names than f's.
  std::map<string, Expr> formal_exprs;
  for (size_t k = 0; k < f.arg_names.size(); ++k) {
    auto it = pending_formal_exprs_.find(f.arg_names[k]);
    if (it != pending_formal_exprs_.end())
      formal_exprs.emplace(vg->arg_names[k], std::move(it->second));
  }
  pending_formal_exprs_ = std::move(formal_exprs);
  {
    const DepthGuard depth(pullback_depth_, pullback);
    const uint32_t first = (uint32_t)m_.num_ops();
    function_body(*vg, args, vars, propto);
    grad_values_.bodies.emplace_back(first, (uint32_t)m_.num_ops());
  }
  vector<Val> out = results_;
  if (out.size() != 1 + diff.size())
    refuse_cat(vg_name, ", the @grad function of ", f.name,
               ", returned no tuple");
  if (out[0].is_int) refuse_cat(f.name, ": @grad of an integer result");
  const auto lowered = [](const Val& v) { return !v.known && v.v.valid(); };
  if (lowered(out[0])) grad_values_.values.push_back(out[0].v);
  for (size_t j = 1; j < out.size(); ++j)
    if (lowered(out[j])) grad_values_.partials.push_back(out[j].v);
  if (!pullback) return out[0];

  // The CustomVjp takes only the active arguments, and its pullback
  // captures only their partials. An inactive argument gets no adjoint, and
  // the CustomVjp does not read it: an argument that nothing else reads is
  // then unread, and its checks still run (mark_unread_ops).
  const ValueId z = materialize(out[0]);
  vector<ValueId> ins, partial;
  for (size_t j = 0; j < diff.size(); ++j) {
    if (!vars[diff[j]]) continue;
    ValueId x = materialize(args[diff[j]]);
    if (m_.type(x).elem != Elem::F64) x = to_f64(b_, x);
    ins.push_back(x);
    partial.push_back(materialize(out[1 + j]));
  }
  const RegionId parent = b_.current_region();
  const RegionId pr = begin_region(b_);
  Type t = m_.type(z);
  t.flags = 0;
  const ValueId dy = b_.new_value(t);
  m_.region(pr).args.push_back(dy);
  b_.set_region(pr);
  // Each adjoint is dy * p, except that dy = 0 gives 0 whatever p is (no
  // NaN from 0 * inf): the gradient does not depend on whether the passes
  // removed a call whose value nothing reads.
  vector<ValueId> dx;
  const ValueId zero = b_.constant(0.0);
  for (const ValueId p : partial) {
    // A 0-element container partial keeps its empty shape (wider() would
    // otherwise widen an empty tensor against the scalar 0.0 / dy).
    if (m_.type(p).size() == 0) {
      dx.push_back(m_.type(p).elem == Elem::F64 ? p : to_f64(b_, p));
      continue;
    }
    const ValueId product = b_.binary(BinaryOp::Mul, dy, p);
    const ValueId dy_zero = b_.cmp(CmpOp::Eq, dy, zero);
    dx.push_back(b_.select(dy_zero, zero, product));
  }
  b_.emit(OpKind::Yield, 0, dx, {});
  b_.set_region(parent);
  const uint32_t n_active = (uint32_t)ins.size();
  ins.push_back(z);
  t.flags = kStaticVar;
  const ValueId y = b_.new_value(t);
  b_.emit(OpKind::CustomVjp, 0, ins, {y}, n_active, 0, 0, 1, pr);
  return with_value(out[0], y);
}

optional<Val> Lowerer::custom_vjp_call(const mir::FunDef& f,
                                       const vector<Val>& args,
                                       const vector<bool>& vars, bool propto) {
  if (const string* vg_name = f.grad_fn())
    return grad_call(f, *vg_name, args, vars, propto);
  const string* g_name = f.vjp_fn();
  // write_array and a pullback take no derivative, so the primal alone
  // serves; so does a primal that another primal calls, whose results no
  // derivative leaves.
  if (g_name == nullptr || opts.in_write_array || pullback_depth_ > 0 ||
      f.results.empty())
    return nullopt;
  // A primal that adds to target or to the Jacobian would have those terms
  // differentiated through its body, while its result takes the pullback.
  const auto ends_with = [&](string_view suffix) {
    return f.name.size() >= suffix.size() &&
           string_view(f.name).substr(f.name.size() - suffix.size()) == suffix;
  };
  if (ends_with("_lp") || ends_with("_jacobian"))
    refuse_cat("@vjp function '", f.name,
               "' adds to target or to the Jacobian, which a pullback cannot "
               "differentiate");
  // stanc3's rule: the arguments that are neither data nor integers take
  // an adjoint, and g returns one per such argument, in order.
  bool any_var = false;
  const vector<size_t> diff = collect_diff_args(f, vars, &any_var);
  if (!any_var) return nullopt;
  // A user @vjp stays refused in a solver callback. A stdlib density that
  // reaches @vjp (normal_lcdf, std_normal_lcdf) is inlined there like any
  // other call, and the callback's reverse sweeps run its pullback, so it
  // keeps Stan Math's derivative (test_stdlib_custom_vjp's ODE case).
  if (m_.functions[fn_].role == FunctionRole::Callback && stdlib_depth_ == 0 &&
      callback_values_only_)
    return nullopt;
  vector<mir::UnsizedView> g_views = f.arg_views;
  g_views.insert(g_views.end(), f.results.begin(), f.results.end());
  g_views.insert(g_views.end(), f.results.begin(), f.results.end());
  const mir::FunDef* g = find_matching_fun(*funs_, *g_name, g_views);
  if (g == nullptr || g->results.size() != diff.size())
    refuse_cat(f.name, ": no definition of its @vjp function ", *g_name,
               " takes these argument types");

  // The primal, inline: its values, which the model reads, and no
  // derivative (the CustomVjp's activity starts at its arguments). It keeps
  // the formal expressions that user_call found, as a plain call would.
  // A @vjp call inside it takes no pullback: no derivative leaves z.
  const auto collect_fn_results = [&](const mir::FunDef& fn,
                                      const optional<Val>& ret) {
    if (fn.results.size() > 1) return results_;
    if (!ret) refuse_cat(fn.name, " returned no value");
    return vector<Val>{*ret};
  };
  optional<Val> primal;
  {
    const DepthGuard depth(pullback_depth_);
    primal = function_body(f, args, vars, propto);
  }
  const vector<Val> z = collect_fn_results(f, primal);
  vector<ValueId> zv;
  for (const Val& v : z) {
    if (v.is_int) refuse_cat(f.name, ": @vjp of an integer result");
    zv.push_back(materialize(v));
  }

  // The pullback: g(args..., z..., dy...) over the outputs' adjoints, as
  // plain values.
  const RegionId parent = b_.current_region();
  const RegionId pr = begin_region(b_);
  vector<Val> g_args = args;
  for (const Val& v : z) g_args.push_back(with_value(v, materialize(v)));
  for (size_t k = 0; k < z.size(); ++k) {
    Type t = m_.type(zv[k]);
    t.flags = 0;
    const ValueId dy = b_.new_value(t);
    m_.region(pr).args.push_back(dy);
    g_args.push_back(with_value(z[k], dy));
  }
  b_.set_region(pr);
  optional<Val> g_out;
  {
    const DepthGuard depth(pullback_depth_);
    pending_formal_exprs_.clear();
    g_out =
        function_body(*g, g_args, vector<bool>(g_args.size(), false), false);
  }
  const vector<Val> dx = collect_fn_results(*g, g_out);
  vector<ValueId> dxv;
  for (const Val& v : dx) dxv.push_back(materialize(v));
  b_.emit(OpKind::Yield, 0, dxv, {});
  b_.set_region(parent);
  // The reverse sweep runs the pullback once for each gradient: it may
  // compute, and nothing else.
  vector<RegionId> stack{pr};
  while (!stack.empty()) {
    const RegionId cur = stack.back();
    stack.pop_back();
    for (OpId oi : m_.region(cur).ops) {
      const Op op = m_.op(oi);
      const uint16_t eff = op.kind == OpKind::CallUdf
                               ? callee_effects(m_, op.aux)
                               : op_effects(m_, oi);
      if (eff & (kEffSideEffect | kEffTargetAdd | kEffRng | kEffNonDet))
        refuse(*g_name + ", the @vjp function of " + f.name + ", may " +
               (op.kind == OpKind::Print ? "print" : "raise an error") +
               " for this model's data, and a pullback cannot");
      for (int k = 0; k < op.n_regions; ++k) stack.push_back(op.region_id(k));
    }
  }

  // An int actual of a real formal (`f(2, theta)`, an int array for a real
  // array) takes its adjoint as a real.
  vector<ValueId> ins;
  for (size_t k : diff) {
    ValueId x = materialize(args[k]);
    if (m_.type(x).elem != Elem::F64) x = to_f64(b_, x);
    ins.push_back(x);
  }
  ins.insert(ins.end(), zv.begin(), zv.end());
  vector<ValueId> outs;
  vector<Val> ys;
  for (size_t k = 0; k < z.size(); ++k) {
    Type t = m_.type(zv[k]);
    t.flags = kStaticVar;
    outs.push_back(b_.new_value(t));
    ys.push_back(with_value(z[k], outs.back()));
  }
  b_.emit(OpKind::CustomVjp, 0, ins, outs, (uint32_t)diff.size(), 0, 0, 1, pr);
  if (f.results.size() > 1) results_ = ys;
  return ys.front();
}

void Lowerer::lower_body_with_seeding(const mir::FunDef& f, size_t scope_base) {
  OpenSnapshot snap{*this, std::make_unique<LoopSnapshot>(take_snapshot())};
  ++open_snapshots_;
  vector<optional<Val>> seeded(f.results.size());
  while (true) {
    for (size_t k = 0; k < seeded.size(); ++k)
      if (seeded[k]) bind(result_key(k), filler(*seeded[k]), false);
    try {
      stmts(f.body);
      break;
    } catch (const SeedResult& sr) {
      if (!snap.at || sr.scope_base != scope_base) throw;
      bool progressed = false;
      for (const auto& [slot, shape] : sr.seeds) {
        if (slot >= seeded.size() || seeded[slot].has_value())
          refuse_cat("could not determine return shape of ", f.name);
        seeded[slot] = shape;
        progressed = true;
      }
      if (!progressed)
        refuse_cat("could not determine return shape of ", f.name);
      restore_snapshot(*snap.at);
    }
  }
}

optional<Val> Lowerer::function_body(const mir::FunDef& f,
                                     const vector<Val>& args,
                                     const vector<bool>& arg_var, bool propto,
                                     const Val* result) {
  ActiveUdfGuard active_udf(active_udfs_, f);
  Frame fr;
  fr.scope_base = scopes_.size();
  fr.typed = true;
  fr.locals = false;
  fr.formal_exprs = std::move(pending_formal_exprs_);
  pending_formal_exprs_.clear();
  for (size_t k = 0; k < f.arg_names.size(); ++k) {
    fr.formals[f.arg_names[k]] = arg_var[k];
    fr.locals = fr.locals || arg_var[k];
  }
  fr.propto = propto;
  if (!f.results.empty()) fr.result_view = f.results[0];
  fr.result_views = f.results;
  frames_.push_back(fr);
  push_scope();
  for (size_t k = 0; k < f.arg_names.size(); ++k)
    bind(f.arg_names[k], args[k], arg_var[k]);
  bind(kReturn, known_scalar(0, true), false);
  for (size_t k = 0; k < f.results.size(); ++k) {
    const mir::UnsizedView& view = f.results[k];
    if (view.depth == 0 &&
        (view.leaf == UnsizedLeaf::Real || view.leaf == UnsizedLeaf::Int))
      bind(result_key(k),
           filler(known_scalar(0, view.leaf == UnsizedLeaf::Int)), false);
    else if (k == 0 && result && f.results.size() == 1) {
      bind(kResult, filler(*result), false);
      frames_.back().seeded_region = b_.current_region();
    }
  }
  bool need_seed_snap = false;
  for (size_t k = 0; k < f.results.size(); ++k)
    if (!find_local(result_key(k))) need_seed_snap = true;
  if (!need_seed_snap)
    stmts(f.body);
  else
    lower_body_with_seeding(f, fr.scope_base);
  optional<Val> out;
  if (const Binding* r = find_local(kResult)) out = r->val;
  results_.clear();
  for (size_t k = 0; f.results.size() > 1 && k < f.results.size(); ++k) {
    const Binding* r = find_local(result_key(k));
    if (!r) refuse_cat(f.name, " returned no value");
    results_.push_back(r->val);
  }
  scopes_.resize(fr.scope_base);
  trim_scope_decls(scopes_.size());
  frames_.pop_back();
  return out;
}

}  // namespace
}  // namespace ir
}  // namespace stanli
