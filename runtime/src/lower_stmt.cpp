#include "lower_internal.hpp"
#include <stanli/debug_switch.hpp>
#include <stanli/inplace.hpp>

namespace stanli {
namespace lower_detail {

// A guard that stays decidable and never false is the model's own
// nontermination. Stop unrolling and let it compile as a loop.
constexpr long kWhileUnrollLimit = 1L << 16;

// A statement budget must not hide an expensive interpreter calculation in
// every guard. The bounded alternative only rechecks scalar arithmetic,
// scalar selectors and direct shape queries. Other guards keep runtime loops.
static bool bounded_while_guard(const mir::Expr& e) {
  using E = mir::Expr;
  if (e.kind == E::LitInt || e.kind == E::LitReal) return true;
  if (e.kind == E::Var) return mir::language_scalar(e);
  if (e.kind == E::Indexed) {
    if (e.args.empty() || e.args[0].kind != E::Var ||
        (!mir::is_unsized(e, mir::UnsizedLeaf::Int) &&
         !mir::is_unsized(e, mir::UnsizedLeaf::Real)))
      return false;
    for (size_t i = 1; i < e.args.size(); ++i) {
      const auto& index = e.args[i];
      if (index.kind != E::IndexSingle || index.args.size() != 1 ||
          !bounded_while_guard(index.args[0]))
        return false;
    }
    return true;
  }
  if (e.kind == E::FunApp) {
    if (e.fn_lib != E::Lib::StanLib) return false;
    if ((e.name == "num_elements" || e.name == "rows" || e.name == "cols" ||
         e.name == "size") &&
        e.args.size() == 1 && e.args[0].kind == E::Var)
      return true;
    static const std::set<std::string> scalar{
        "Plus__",      "Minus__",   "Times__",   "Divide__",
        "IntDivide__", "PMinus__",  "PPlus__",   "PNot__",
        "Less__",      "Leq__",     "Greater__", "Geq__",
        "Equals__",    "NEquals__", "min",       "max"};
    if (!scalar.count(e.name)) return false;
  } else if (e.kind != E::EAnd && e.kind != E::EOr && e.kind != E::TernaryIf) {
    return false;
  }
  for (const auto& a : e.args)
    if (!bounded_while_guard(a)) return false;
  return true;
}

// Stan permits target and Jacobian increments in a user function precisely
// when its name has the `_lp` or `_jacobian` suffix. Conservatively carry a
// target through such a call; an unused zero is cheaper than dropping a
// nested increment.
static bool user_call_adds_to_target(mir::Expr::Lib lib, mir::FnSuffix suffix) {
  return lib == mir::Expr::Lib::UserDefined &&
         (suffix == mir::FnSuffix::Target || suffix == mir::FnSuffix::Jacobian);
}
bool Lowering::expr_adds_to_target(const mir::Expr& e) {
  if (e.kind == mir::Expr::FunApp) {
    CallableTransformSpec transform;
    if (callable_transform(e.name, &transform) &&
        transform.direction == TransformDirection::Jacobian)
      return true;
    if (user_call_adds_to_target(e.fn_lib, e.fn_suffix)) return true;
  }
  for (const auto& a : e.args)
    if (expr_adds_to_target(a)) return true;
  return false;
}
// Does `s` increment the target, explicitly or through a call?
bool Lowering::has_target_pe(const mir::Stmt& s) {
  if (s.kind == mir::Stmt::TargetPE) return true;
  if (s.kind == mir::Stmt::NRFunApp &&
      user_call_adds_to_target(s.fn_lib, s.fn_suffix))
    return true;
  if ((s.has_init && expr_adds_to_target(s.init)) ||
      expr_adds_to_target(s.rhs) || expr_adds_to_target(s.target) ||
      expr_adds_to_target(s.lower) || expr_adds_to_target(s.upper) ||
      expr_adds_to_target(s.cond))
    return true;
  for (const auto& e : s.fn_args)
    if (expr_adds_to_target(e)) return true;
  for (const auto& e : s.lhs_idx)
    if (expr_adds_to_target(e)) return true;
  for (const auto& k : s.body)
    if (has_target_pe(k)) return true;
  return false;
}
static void bound_names(const mir::Stmt& s, std::set<std::string>* out) {
  if (s.kind == mir::Stmt::Decl) out->insert(s.decl_id);
  mir::for_each_assigned(s,
                         [&](const std::string& name) { out->insert(name); });
  for (const auto& child : s.body) bound_names(child, out);
}
static bool sized_from(const mir::Stmt& s, const std::set<std::string>& names) {
  if (s.kind == mir::Stmt::Decl)
    for (const auto& extent : s.decl_type.dims)
      for (const auto& name : names)
        if (Lowering::expr_references(extent, name)) return true;
  for (const auto& child : s.body)
    if (sized_from(child, names)) return true;
  return false;
}
// A local whose extent the body itself computes: brms sizes
// `array[nobs[i]] int` from the while's own counter.
bool Lowering::while_sizes_from_loop_state(const mir::Stmt& s) {
  std::set<std::string> names;
  for (const auto& child : s.body) bound_names(child, &names);
  for (const auto& child : s.body)
    if (sized_from(child, names)) return true;
  return false;
}
// Unroll `s` while the data interpreter answers its guard.  Returns nothing
// where the guard stopped being decidable, leaving the rest of the loop to
// the caller.
std::optional<Lowering::Flow> Lowering::unroll_while(const mir::Stmt& s) {
  return unroll_or_region(s, [&]() -> std::optional<Flow> {
    for (long trip = 0; trip < kWhileUnrollLimit; ++trip) {
      bool open = false;
      if (auto evaluated = try_eval_pure(s.cond)) {
        open = evaluated->r.at(0) != 0.0;
      } else {
        try {
          open = eval_int(s.cond) != 0;
        } catch (const CompileError&) {
          return std::nullopt;
        }
      }
      if (!open) return Flow::Next;
      const Flow flow = lower_stmts(s.body);
      if (flow == Flow::Break) return Flow::Next;
      if (flow == Flow::Return) return flow;
    }
    return std::nullopt;
  });
}
static bool stmt_contains_return(const mir::Stmt& s) {
  if (s.kind == mir::Stmt::Return) return true;
  for (const auto& c : s.body)
    if (stmt_contains_return(c)) return true;
  return false;
}

bool Lowering::structured_wa_for(const mir::Stmt& s) {
  if (!in_write_array || !scanned_calls.empty() || scan_for_depth != 0 ||
      structured_outer_depth != 0 || structured_policy == StructuredMode::Off ||
      s.kind != mir::Stmt::For || expr_effectful(s.lower) ||
      !invariant_for_upper(s))
    return false;
  long lo = 0, hi = 0;
  try {
    lo = eval_int(s.lower);
    hi = eval_int(s.upper);
  } catch (const CompileError&) {
    return false;
  }
  if (hi - lo + 1 < 32 || static_int_bookkeeping(s.body) ||
      stmt_contains_return(s))
    return false;
  return region_runtime_control(s);
}

// Both control scans run before the block is lowered, but loop bounds and
// conditions later in the block can depend on scalar-int locals established
// by earlier statements.  Mirror just that compile-time environment in
// statement order.  In particular, stanc spells `int d = rows(x)` as a
// default declaration followed by an assignment, and UDFs commonly use d to
// size locals, to bound a loop and to guard an early return.  Looking
// through the whole block without this lexical state rejects an otherwise
// static UDF.
bool Lowering::scan_block(const std::vector<mir::Stmt>& body,
                          const std::function<bool(const mir::Stmt&)>& stop,
                          bool skip_structured_wa_for) {
  const IntEnvScope saved{*this};
  std::set<std::string> local_ints;
  // The container locals passed so far, with what decls held for each name
  // before, so `int n = rows(x)` on a local declared earlier in the block
  // answers from x's declared type the way the lowering that follows will.
  // Without the view the query threw here and sent the whole write_array
  // section to the interpreter.
  std::vector<std::pair<std::string, std::optional<DeclView>>> local_views;
  // Their values too: a local declared again on each pass of an enclosing
  // loop must not be read with the previous pass's value or extent.
  struct LocalValue {
    std::string name;
    std::optional<DataMap::Entry> data;
    std::optional<Val> value;
  };
  std::vector<LocalValue> local_values;
  std::set<std::string> local_containers;
  const ScopeExit restore{[&] {
    if (!local_views.empty() || !local_values.empty()) ++scan_env_epoch;
    for (auto it = local_views.rbegin(); it != local_views.rend(); ++it) {
      if (it->second)
        decls[it->first] = *it->second;
      else
        decls.erase(it->first);
    }
    for (auto it = local_values.rbegin(); it != local_values.rend(); ++it) {
      if (it->data)
        td.env()[it->name] = *it->data;
      else
        td.env().erase(it->name);
      if (it->value)
        scope[it->name] = *it->value;
      else
        scope.erase(it->name);
    }
  }};
  // A value the scan cannot work out yet (one written inside a nested block,
  // say) stays unknown; lowering evaluates it in order.
  const auto set_local_int = [&](const std::string& name,
                                 const mir::Expr* rhs) {
    scan_erase_int(name);
    if (!rhs) return;
    try {
      scan_set_int(name, eval_int(*rhs));
    } catch (const CompileError&) {
    }
  };
  // Container locals are mirrored by running their declaration and every
  // assignment to them in the data interpreter, which reads loop integers
  // from int_env. One it cannot run, or one that would draw, is dropped;
  // one that reads a parameter is dropped without the failed attempt.
  const auto mirror_value = [&](const mir::Stmt& st, const std::string& name) {
    ++scan_env_epoch;
    const auto unrunnable = [&](const mir::Expr& e) {
      return expr_effectful(e) || missing_input(e);
    };
    bool dropped = unrunnable(st.kind == mir::Stmt::Decl ? st.init : st.rhs);
    for (const auto& index : st.lhs_idx) dropped = dropped || unrunnable(index);
    if (!dropped) {
      try {
        (void)td.exec(st);
        return;
      } catch (const std::exception&) {
      }
    }
    td.env().erase(name);
  };
  // An integer a runtime while writes is known only when the loop runs, so a
  // later `if (flag) break` must not read the value it held before the loop.
  const std::function<bool(const mir::Stmt&)> runtime_while =
      [&](const mir::Stmt& st) {
        if (st.kind == mir::Stmt::While && while_unroll_depth == 0 &&
            !while_sizes_from_loop_state(st) &&
            !static_int_bookkeeping(st.body))
          return true;
        for (const auto& c : st.body)
          if (runtime_while(c)) return true;
        return false;
      };
  // A large counted loop with runtime control in write_array is lowered as its
  // own OP_LOOP (or loop island) by lower_stmt_impl. Promoting the enclosing
  // block instead would force ProgramCompiler to unroll the whole loop before
  // failing on unsupported ops (e.g. matrix_exp) and rolling back. Skip
  // promoting only when no subsequent statement in this block references any
  // outer integer variable the loop assigns.
  const auto self_contained_wa_for = [&](size_t idx, const mir::Stmt& child) {
    if (!skip_structured_wa_for || !structured_wa_for(child)) return false;
    std::set<std::string> after_names;
    for (size_t j = idx + 1; j < body.size(); ++j)
      mir::collect_names(body[j], &after_names);
    if (after_names.empty()) return true;
    return !loop_assigns_outer_int(child, &after_names);
  };
  bool found = false;
  for (size_t idx = 0; idx < body.size(); ++idx) {
    const auto& child = body[idx];
    const bool wa_loop_owned = self_contained_wa_for(idx, child);
    if (!wa_loop_owned && stop(child)) {
      found = true;
      break;
    }
    if (child.kind == mir::Stmt::Decl && child.decl_type.base == "SInt") {
      local_ints.insert(child.decl_id);
      set_local_int(child.decl_id, child.has_init ? &child.init : nullptr);
    } else if (child.kind == mir::Stmt::Assignment && child.lhs_idx.empty() &&
               local_ints.count(child.lhs)) {
      set_local_int(child.lhs, &child.rhs);
    } else if (child.kind == mir::Stmt::Decl && !child.decl_type.base.empty()) {
      ++scan_env_epoch;
      try {
        DeclView sh;
        sh.len = sized_len(child.decl_type, nullptr, nullptr, child.decl_id);
        sh.si = view_of(child.decl_type);
        const auto old = decls.find(child.decl_id);
        local_views.emplace_back(child.decl_id,
                                 old == decls.end()
                                     ? std::nullopt
                                     : std::optional<DeclView>(old->second));
        decls[child.decl_id] = sh;
      } catch (const CompileError&) {
        // A runtime-sized local answers nothing here; the scan went on
        // without it before and still does.
      }
      const auto data = td.env().find(child.decl_id);
      const auto value = scope.find(child.decl_id);
      local_values.push_back(
          {child.decl_id,
           data == td.env().end() ? std::nullopt
                                  : std::optional<DataMap::Entry>(data->second),
           value == scope.end() ? std::nullopt
                                : std::optional<Val>(value->second)});
      scope.erase(child.decl_id);
      local_containers.insert(child.decl_id);
      mirror_value(child, child.decl_id);
    } else if (child.kind == mir::Stmt::Assignment &&
               local_containers.count(child.lhs)) {
      mirror_value(child, child.lhs);
    } else if (child.kind == mir::Stmt::MultiAssign) {
      // The scan does not run the call, so its results are unknown here.
      for (const mir::Expr& target : child.fn_args) {
        if (local_ints.count(target.name)) set_local_int(target.name, nullptr);
        if (local_containers.count(target.name)) {
          td.env().erase(target.name);
          ++scan_env_epoch;
        }
      }
    } else if (const bool runtime = wa_loop_owned || runtime_while(child);
               runtime || !local_containers.empty()) {
      std::vector<std::string> writes;
      assigned_names(child, &writes);
      for (const auto& name : writes) {
        if (runtime) scan_erase_int(name);
        if (local_containers.count(name)) {
          td.env().erase(name);
          ++scan_env_epoch;
        }
      }
    }
  }
  return found;
}
bool Lowering::needs_runtime_control(const mir::Stmt& s) {
  // A scan that has not decided within kControlScanSteps statements of
  // called functions answers as it does for anything else that it cannot
  // work out.
  const bool cacheable = scanned_calls.empty();
  const uint64_t entry_epoch = scan_env_epoch;
  if (cacheable) {
    const auto hit = stmt_scan_cache.find(&s);
    if (hit != stmt_scan_cache.end() && hit->second.first == entry_epoch)
      return hit->second.second;
  }
  const auto finish = [&](bool answer) {
    if (cacheable && !call_scan_partial)
      stmt_scan_cache[&s] = {entry_epoch, answer};
    return answer;
  };
  ++prep.scan_statements;
  if (!scanned_calls.empty() && ++control_scan_steps > kControlScanSteps) {
    call_scan_partial = true;
    return true;
  }
  // Never execute an RNG while the lexical scan tries to discover integer
  // constants. Its result belongs in a runtime register even when MIR marks
  // it DataOnly. The program compiler will still refuse dynamic extents.
  if (s.kind == mir::Stmt::Decl && s.decl_type.base == "SInt" && s.has_init &&
      expr_effectful(s.init))
    return finish(true);
  if (s.kind == mir::Stmt::Assignment && s.lhs_idx.empty() &&
      s.rhs.unsized.depth == 0 && s.rhs.unsized.leaf == mir::UnsizedLeaf::Int &&
      expr_effectful(s.rhs))
    return finish(true);
  // A structured while owns every runtime decision in its body.  Promoting
  // its enclosing block would absorb UDF-local declarations and returns,
  // which are not live-outs of that outer region.
  if (s.kind == mir::Stmt::While) return finish(false);
  if (const auto call = mir::user_defined_statement_call(s))
    if (call_needs_runtime_control(*call)) return finish(true);
  bool called = false;
  mir::for_each_expr(s, [&](const mir::Expr& e) {
    called = called || call_needs_runtime_control(e);
  });
  if (called) return finish(true);
  if (s.kind == mir::Stmt::Block || s.kind == mir::Stmt::SList)
    return finish(scan_block(
        s.body,
        [&](const mir::Stmt& child) { return needs_runtime_control(child); },
        /*skip_structured_wa_for=*/true));
  if (s.kind == mir::Stmt::IfElse) {
    // This is a speculative write_array scan, so follow an already-known
    // arm exactly as ordinary lowering will.  Besides avoiding needless
    // work, this preserves Stan's reachability semantics for invalid shape
    // selectors in a dead statement arm.
    if (auto evaluated = try_eval_pure(s.cond)) {
      const size_t arm = evaluated->r.at(0) != 0.0 ? 0 : 1;
      return finish(arm < s.body.size() && needs_runtime_control(s.body[arm]));
    }
    if (s.cond.data_only) return finish(true);
  }
  if (s.kind == mir::Stmt::For) {
    if (!invariant_for_upper(s)) return finish(true);
    long lo, hi;
    try {
      lo = eval_int(s.lower);
      hi = eval_int(s.upper);
    } catch (const CompileError&) {
      // Including a bound this scan cannot work out yet: the caller then
      // tries a register program and otherwise lowers in order.
      return finish(true);
    }
    if (lo > hi) return finish(false);
    ++scan_for_depth;
    const ScopeExit leave_for{[&] { --scan_for_depth; }};
    const auto old = int_env.find(s.loopvar);
    const bool had_old = old != int_env.end();
    const long old_value = had_old ? old->second : 0;
    bool found = false;
    // The scan answers yes to whatever it cannot work out, so a body that
    // needs no runtime control with the loop variable unknown needs none on
    // any trip, and the trips need not be scanned one by one.
    if (hi > lo) {
      scan_erase_int(s.loopvar);
      found = std::any_of(s.body.begin(), s.body.end(), [&](const auto& k) {
        return needs_runtime_control(k);
      });
    }
    const bool per_trip = hi == lo || found;
    found = false;
    // Scan under the same compile-time loop bindings ordinary lowering
    // will use. This keeps static conditions such as `if (t < N)` out of
    // a region without overlooking an arm that exists only at a later t.
    for (int64_t v = lo; per_trip && v <= hi && !found; ++v) {
      scan_set_int(s.loopvar, static_cast<long>(v));
      for (const auto& k : s.body)
        if (needs_runtime_control(k)) {
          found = true;
          break;
        }
    }
    if (had_old)
      scan_set_int(s.loopvar, old_value);
    else
      scan_erase_int(s.loopvar);
    return finish(found);
  }
  for (const auto& k : s.body)
    if (needs_runtime_control(k)) return finish(true);
  return finish(false);
}
// A user call is scanned as its inlined body would be. The formals take what
// the scan can work out of the arguments, and the caller's names are out of
// reach, as in lower_call_udf. So the answer depends only on the function,
// what the formals hold and the few flags that eval_int and the interpreter
// read, and a call with the same ones reuses it. A function already being
// scanned is not entered again (stanc3 does not inline a recursive call
// either). An answer that met such a call, or that the step limit cut short,
// is not reused.
bool Lowering::call_needs_runtime_control(const mir::Expr& e) {
  for (const auto& a : e.args)
    if (call_needs_runtime_control(a)) return true;
  if (e.kind != mir::Expr::FunApp || e.fn_lib != mir::Expr::Lib::UserDefined)
    return false;
  const auto found = fun_defs.find(mir::function_key(e));
  if (found == fun_defs.end()) return false;
  if (scanned_calls.count(found->second)) {
    call_scan_partial = true;
    return false;
  }
  const auto specialized = call_site_def(*found->second, e.args);
  const mir::FunDef& f = specialized ? *specialized : *found->second;
  struct Formal {
    std::optional<long> i;
    std::optional<DataMap::Entry> data;
    std::optional<DeclView> view;
  };
  std::vector<Formal> formals(std::min(e.args.size(), f.arg_names.size()));
  std::string key;
  const auto append = [&](const void* bytes, size_t n) {
    key.append(static_cast<const char*>(bytes), n);
  };
  const auto append_vector = [&](const auto& v) {
    const size_t n = v.size();
    append(&n, sizeof n);
    if (n) append(v.data(), n * sizeof v[0]);
  };
  const mir::FunDef* const def = &f;
  append(&def, sizeof def);
  const bool flags[2] = {region_current != nullptr, data_extent_scope};
  append(&while_unroll_depth, sizeof while_unroll_depth);
  append(flags, sizeof flags);
  for (size_t k = 0; k < formals.size(); ++k) {
    const mir::Expr& a = e.args[k];
    if (mir::is_unsized(a, mir::UnsizedLeaf::Int)) {
      try {
        formals[k].i = eval_int(a);
      } catch (const CompileError&) {
      }
    } else {
      formals[k].data = try_eval_pure(a);
      const auto view = try_static_view(a);
      if (view.state == StaticProbeState::Known)
        formals[k].view = DeclView{view.value.len, false, view.value.si};
    }
    const char tags[3] = {formals[k].i ? 'i' : '-', formals[k].data ? 'd' : '-',
                          formals[k].view ? 'v' : '-'};
    append(tags, sizeof tags);
    if (formals[k].i) append(&*formals[k].i, sizeof(long));
    if (const auto& d = formals[k].data) {
      append(&d->is_int, sizeof d->is_int);
      append_vector(d->dims);
      append_vector(d->r);
      append_vector(d->i);
    }
    if (const auto& v = formals[k].view) {
      const int64_t shape[5] = {v->len, v->si.rows, v->si.cols,
                                v->si.param_free,
                                static_cast<int64_t>(v->si.kind)};
      append(shape, sizeof shape);
      append(&v->si.shape, sizeof v->si.shape);
    }
  }
  if (const auto known = call_scan_answers.find(key);
      known != call_scan_answers.end())
    return known->second;
  IntEnvLog* const log_saved = int_env_log;
  auto scope_saved = std::move(scope);
  auto ie_saved = std::move(int_env);
  auto decls_saved = std::move(decls);
  auto il_saved = std::move(int_locals);
  auto env_saved = std::move(td.env());
  const bool partial_saved = call_scan_partial;
  int_env_log = nullptr;
  scope.clear();
  int_env.clear();
  decls.clear();
  int_locals.clear();
  td.env().clear();
  call_scan_partial = false;
  scanned_calls.insert(found->second);
  ++prep.call_scans;
  const ScopeExit restore{[&] {
    scope = std::move(scope_saved);
    int_env = std::move(ie_saved);
    decls = std::move(decls_saved);
    int_locals = std::move(il_saved);
    td.env() = std::move(env_saved);
    int_env_log = log_saved;
    scanned_calls.erase(found->second);
    call_scan_partial = call_scan_partial || partial_saved;
  }};
  for (size_t k = 0; k < formals.size(); ++k) {
    const std::string& name = f.arg_names[k];
    if (formals[k].i) int_env[name] = *formals[k].i;
    if (formals[k].data) td.env()[name] = *formals[k].data;
    if (formals[k].view) decls[name] = *formals[k].view;
  }
  const bool answer = scan_block(f.body, [&](const mir::Stmt& child) {
    return needs_runtime_control(child);
  });
  if (!call_scan_partial) call_scan_answers.emplace(std::move(key), answer);
  return answer;
}
// Whether `s` holds a break or continue of the loop around it.
static bool has_loop_control(const mir::Stmt& s) {
  if (s.kind == mir::Stmt::Break || s.kind == mir::Stmt::Continue) return true;
  if (s.kind == mir::Stmt::For || s.kind == mir::Stmt::While) return false;
  return std::any_of(s.body.begin(), s.body.end(), has_loop_control);
}
const Lowering::LoopNames& Lowering::loop_names(const mir::Stmt& loop,
                                                LoopNames* scratch) {
  const bool owned = program_loops && program_loops->count(&loop);
  if (owned)
    if (const auto found = loop_names_cache.find(&loop);
        found != loop_names_cache.end())
      return found->second;
  ++prep.loop_name_sets;
  LoopNames names;
  mir::collect_names(loop, &names.mentioned);
  if (loop.kind == mir::Stmt::For) names.mentioned.insert(loop.loopvar);
  std::vector<std::string> assigned;
  assigned_names(loop, &assigned);
  collect_loop_locals(loop, &names.written);
  names.written.insert(assigned.begin(), assigned.end());
  if (owned) return loop_names_cache[&loop] = std::move(names);
  *scratch = std::move(names);
  return *scratch;
}
void Lowering::index_program_loops(const mir::Program& p) {
  auto loops = std::make_shared<std::unordered_set<const mir::Stmt*>>();
  const std::function<void(const mir::Stmt&)> visit = [&](const mir::Stmt& s) {
    if (s.kind == mir::Stmt::For || s.kind == mir::Stmt::While)
      loops->insert(&s);
    for (const auto& child : s.body) visit(child);
  };
  for (const auto* section : {&p.prepare_data, &p.log_prob,
                              &p.generate_quantities, &p.transform_inits})
    for (const auto& s : *section) visit(s);
  for (const auto& f : p.fun_defs)
    for (const auto& s : f.body) visit(s);
  program_loops = std::move(loops);
  loop_names_cache.clear();
}
// The scan before an unroll can find a branch decided where lowering finds
// it undecided, for example when a local that the scan evaluates lives in
// the graph. Lowering's own answer is the one that counts.
std::optional<Lowering::Flow> Lowering::unroll_or_region(
    const mir::Stmt& loop, const std::function<std::optional<Flow>()>& unroll) {
  if (!std::any_of(loop.body.begin(), loop.body.end(), has_loop_control))
    return unroll();
  LoopNames scratch;
  const LoopNames& names = loop_names(loop, &scratch);
  WaSnapshot before = wa_snapshot(names.mentioned, &names.written);
  try {
    return unroll();
  } catch (const LoopControlInBranch&) {
  }
  wa_restore(before);
  lower_runtime_ifelse(loop);
  return Flow::Next;
}
std::optional<Lowering::Flow> Lowering::lower_wa_loop_or_region(
    const mir::Stmt& loop, int64_t trips) {
  if (!in_write_array || wa_trial_loop || bounded_specialization ||
      structured_unroll_depth > 0 || structured_policy == StructuredMode::Off ||
      structured_outer_depth != 1 || trips < 32 || stmt_contains_return(loop))
    return std::nullopt;
  LoopNames scratch;
  const LoopNames& names = loop_names(loop, &scratch);
  const WaSnapshot before = wa_snapshot(names.mentioned, &names.written);
  const auto lower_trips = [&](bool armed) {
    wa_trial_loop = &loop;
    wa_trial_armed = armed;
    const ScopeExit leave{[&] {
      wa_trial_loop = nullptr;
      wa_trial_armed = false;
    }};
    return lower_stmt_impl(loop);
  };
  try {
    return lower_trips(true);
  } catch (const WideTripIsland&) {
  }
  WaSnapshot copy = before;
  wa_restore(copy);
  try {
    lower_runtime_ifelse(loop);
    return Flow::Next;
  } catch (const CompileError&) {
  } catch (const std::logic_error&) {
  }
  // The loop cannot be one island; its trips keep their own.
  copy = before;
  wa_restore(copy);
  return lower_trips(false);
}
// A Break/Continue selected by a runtime condition cannot be lowered as a
// standalone conditional island: its jump target belongs to the enclosing
// loop. Promote that whole loop to the necessity island instead. Nested
// loops own their own control statements and therefore stop this search.
bool Lowering::runtime_loop_control(const mir::Stmt& s, bool runtime_path) {
  if (s.kind == mir::Stmt::Break || s.kind == mir::Stmt::Continue)
    return runtime_path;
  if (s.kind == mir::Stmt::For || s.kind == mir::Stmt::While) return false;
  if (s.kind == mir::Stmt::IfElse) {
    if (auto evaluated = try_eval_pure(s.cond)) {
      const bool take_then = evaluated->r.at(0) != 0.0;
      if (take_then && !s.body.empty())
        return runtime_loop_control(s.body[0], runtime_path);
      if (!take_then && s.body.size() > 1)
        return runtime_loop_control(s.body[1], runtime_path);
      return false;
    }
    for (const auto& arm : s.body)
      if (runtime_loop_control(arm, true)) return true;
    return false;
  }
  if (s.kind == mir::Stmt::Block || s.kind == mir::Stmt::SList) {
    try {
      return scan_block(s.body, [&](const mir::Stmt& child) {
        if (runtime_loop_control(child, runtime_path)) return true;
        forget_runtime_ints(child);
        return false;
      });
    } catch (const CompileError&) {
      // A local this scan cannot fold leaves every later condition
      // undecided, which is the answer the unmirrored walk below gives.
    }
  }
  for (const auto& child : s.body)
    if (runtime_loop_control(child, runtime_path)) return true;
  return false;
}
// Whether every condition and integer value in `s` folds at compile time.
bool Lowering::decided_statically(const mir::Stmt& s) {
  switch (s.kind) {
    case mir::Stmt::IfElse: {
      const auto evaluated = try_eval_pure(s.cond);
      if (!evaluated) return false;
      const size_t arm = evaluated->r.at(0) != 0.0 ? 0 : 1;
      return arm >= s.body.size() || decided_statically(s.body[arm]);
    }
    case mir::Stmt::For: {
      long lo, hi;
      try {
        lo = eval_int(s.lower);
        hi = eval_int(s.upper);
      } catch (const CompileError&) {
        return false;
      }
      const auto saved = int_env;
      const ScopeExit restore{[&] { int_env = saved; }};
      for (long v = lo; v <= hi; ++v) {
        int_env[s.loopvar] = v;
        for (const auto& k : s.body)
          if (!decided_statically(k)) return false;
      }
      return true;
    }
    case mir::Stmt::While:
      return false;
    case mir::Stmt::Assignment:
      if (int_env.count(s.lhs) && !try_eval_pure(s.rhs)) return false;
      break;
    case mir::Stmt::MultiAssign:
      for (const mir::Expr& target : s.fn_args)
        if (int_env.count(target.name)) return false;
      break;
    default:
      break;
  }
  return std::all_of(s.body.begin(), s.body.end(),
                     [&](const mir::Stmt& k) { return decided_statically(k); });
}
// Every name an assignment in `s` targets, nested statements included.
template <class F>
static void visit_assigned(const mir::Stmt& s, const F& visit) {
  mir::for_each_assigned(s, visit);
  for (const auto& k : s.body) visit_assigned(k, visit);
}
void Lowering::forget_runtime_ints(const mir::Stmt& s) {
  bool writes_int = false;
  visit_assigned(s, [&](const std::string& n) {
    writes_int = writes_int || int_env.count(n);
  });
  if (!writes_int || decided_statically(s)) return;
  visit_assigned(s, [&](const std::string& n) { scan_erase_int(n); });
}
void Lowering::configure_island_compiler(ProgramCompiler& c,
                                         IslandProg& prog_ref,
                                         IslandRegion& region,
                                         const std::set<std::string>& names,
                                         const mir::Stmt* s) {
  IslandProg* const prog = &prog_ref;
  IslandRegion* const reg = &region;
  c.propto_ctx = td.propto_context();
  if (udf_depth > 0) {
    c.call_types =
        ProgramCompiler::CallTypes{udf_formal_autodiff, udf_autodiff_ctx};
  }
  for (const std::string& name : names)
    if (const auto found = int_env.find(name); found != int_env.end())
      c.ints[name] = {found->second};
  // Data the region reads as a compile-time integer, answered by the
  // same interpreter that answers a size expression. The region has
  // already resolved the indices, so what arrives is a literal read of a
  // data-only value -- nothing here depends on the region's own scope.
  c.extern_int = [&](const mir::Expr& x, long* out) {
    if (!x.data_only) return false;
    auto evaluated = try_eval_pure(x);
    if (!evaluated || !evaluated->is_int || evaluated->i.size() != 1)
      return false;
    *out = evaluated->i[0];
    return true;
  };
  c.extern_ints = [&](const mir::Expr& x, std::vector<long>* values,
                      std::vector<int64_t>* dims) {
    if (!x.data_only || x.unsized.depth == 0 ||
        x.unsized.leaf != mir::UnsizedLeaf::Int)
      return false;
    auto evaluated = try_eval_pure(x);
    if (!evaluated || !evaluated->is_int ||
        evaluated->i.size() != evaluated->r.size())
      return false;
    values->assign(evaluated->i.begin(), evaluated->i.end());
    *dims = evaluated->dims;
    return true;
  };
  c.extern_real = [&](const mir::Expr& x, double* value) {
    if (!mir::is_unsized(x, mir::UnsizedLeaf::Real)) return false;
    auto evaluated = try_eval_pure(x);
    if (!evaluated || evaluated->is_int || evaluated->r.size() != 1)
      return false;
    *value = evaluated->r[0];
    return true;
  };
  c.lower_higher_order = [&](const mir::Expr& x, Range* result) {
    return lower_program_higher_order(c, x, result);
  };
  {
    std::vector<std::string> region_assigned;
    if (s) assigned_names(*s, &region_assigned);
    const std::set<std::string> reassigned(region_assigned.begin(),
                                           region_assigned.end());
    for (const std::string& name : names) {
      const auto found = scope.find(name);
      if (found == scope.end()) continue;
      const Val& value = found->second;
      if (reassigned.count(name) || value.slot < 0 ||
          value.slot >= (int)g.slots.size() || !is_scalar(value))
        continue;
      const DataMap::Entry* known = observation(value);
      if (known && !known->is_int && known->r.size() == 1)
        c.known_reals[name] = known->r[0];
    }
  }
  c.bind_extern = [this, &c, prog, reg](const std::string& name, Range* r) {
    auto sc = scope.find(name);
    int slot = sc != scope.end() ? sc->second.slot : env_slot(name);
    if (slot < 0) slot = uninitialized_decl_slot(name);
    if (slot < 0) return false;
    const int64_t len = g.slots[slot].len;
    r->reg = c.alloc((int)len);
    r->len = (int)len;
    const SlotInfo& si = scope.at(name).si;
    r->rows = si.rows;
    r->cols = si.cols;
    r->kind = si.kind;
    if (is_array(si)) {
      const ArrayShape& arr = array_shape(si);
      r->dims = arr.dims;
      r->leaf = arr.leaf;
    }
    if (len > 0) {
      prog->ins.push_back(IslandProg::LiveIn{r->reg, (int)len});
      reg->in_slots.push_back(slot);
    }
    if (const auto dl = decls.find(name);
        dl != decls.end() && dl->second.sized_by_region)
      c.region_sized.insert(name);
    return true;
  };
  c.bind_empty_status = [this, &c, prog, reg](const std::string& name,
                                              int* status) {
    const auto found = empty_status_slots.find(name);
    if (found == empty_status_slots.end()) return false;
    *status = c.alloc(1);
    prog->ins.push_back(IslandProg::LiveIn{*status, 1});
    reg->in_slots.push_back(found->second);
    return true;
  };
  // A container that comes into the region empty, or with the empty status
  // of an earlier region, is bound before the region's first branch, so
  // that every path through the region knows it.
  for (const std::string& name : names) {
    const auto bound = scope.find(name);
    if (bound == scope.end() || bound->second.slot < 0 || c.reals.count(name) ||
        c.ints.count(name) ||
        (!empty_status_slots.count(name) &&
         g.slots[bound->second.slot].len != 0))
      continue;
    Range r;
    if (c.bind_outer(name, &r)) {
      c.reals[name] = r;
      c.extern_bound.insert(name);
    }
  }
}
// A pass whose program is already longer than max_code skips gen_adjoint,
// which keeps every forward instruction and so could only make it longer.
// Without copy propagation a program can come out shorter, and whether that
// pass runs depends on the first pass's adjoint, so both adjoints are skipped
// only when both programs are too long; otherwise the passes run as before.
void Lowering::finalize_island_program(IslandProg& prog, bool native,
                                       bool keep_every_clear,
                                       bool propagate_copies, size_t max_code,
                                       int64_t* adjoints,
                                       bool copies_across_checks) {
  if (propagate_copies && native) {
    const IslandProg before = prog;
    finalize_island_program_once(prog, native, keep_every_clear, true, max_code,
                                 adjoints, copies_across_checks);
    if (prog.native_adj) return;
    if (prog.code.size() > max_code) {
      IslandProg plain = before;
      finalize_island_program_once(plain, native, keep_every_clear, false,
                                   max_code, adjoints, false);
      if (plain.code.size() > max_code) {
        static_cast<IslandProg&>(prog) = std::move(plain);
        return;
      }
      static_cast<IslandProg&>(prog) = before;
      finalize_island_program_once(prog, native, keep_every_clear, true,
                                   std::numeric_limits<size_t>::max(), adjoints,
                                   copies_across_checks);
      if (!prog.native_adj) static_cast<IslandProg&>(prog) = std::move(plain);
      return;
    }
    static_cast<IslandProg&>(prog) = before;
  }
  finalize_island_program_once(prog, native, keep_every_clear, false, max_code,
                               adjoints, false);
}
void Lowering::finalize_island_program_once(IslandProg& prog, bool native,
                                            bool keep_every_clear,
                                            bool propagate_copies,
                                            size_t max_code, int64_t* adjoints,
                                            bool copies_across_checks) {
  // Forward-only branches can record the executed path for generated
  // adjoints. Unsupported derivatives and loops retain the replay.
  // The register compactor's liveness analysis is straight-line (with
  // forward branches as barriers).  A while adds a back edge, so retaining
  // the uncompact program is the correctness-first choice: a state register
  // written in one iteration is necessarily live at the next head.
  bool has_back_edge = false;
  bool has_unmodelled_ranges = false;
  // Copy propagation also sees the spans of a few opcodes without an
  // adjoint, such as REJECT and EXTREMA_RANGE (program_copy_modelled). With
  // copies_across_checks, a guard then does not turn it off for the
  // statements that share its island.
  bool has_unmodelled_copy_ranges = false;
  for (size_t pc = 0; pc < prog.code.size(); ++pc) {
    const Program::Instr& instr = prog.code[pc];
    const bool jump = instr.code == Program::JZ || instr.code == Program::JMP;
    if (!jump && program_code_spec(instr.code).has(kProgramNoAdjoint)) {
      has_unmodelled_ranges = true;
      if (!copies_across_checks || !program_copy_modelled(instr.code))
        has_unmodelled_copy_ranges = true;
    }
    if (jump && instr.dst <= static_cast<int>(pc)) has_back_edge = true;
  }
  if (propagate_copies && !has_back_edge && !has_unmodelled_copy_ranges) {
    std::vector<std::pair<int, int>> seeded;
    for (const auto& input : prog.ins)
      seeded.emplace_back(input.reg, input.len);
    propagate_program_copies(prog, seeded);
  }
  if (!has_back_edge && !has_unmodelled_ranges)
    elide_acyclic_program_constants(prog);
  // Narrow input windows before register compaction. Otherwise an unused
  // vector prefix/suffix is pinned by the seed range and survives in every
  // invocation's scratch. Offsets stay relative to the graph descriptor;
  // emit_island adds any descriptor-packing offset later.
  std::vector<std::pair<int, int>> input_ranges;
  for (const auto& input : prog.ins)
    input_ranges.emplace_back(input.reg, input.len);
  const auto used_inputs = used_program_inputs(prog, input_ranges);
  for (size_t k = 0; k < prog.ins.size(); ++k) {
    auto& input = prog.ins[k];
    input.offset += used_inputs[k].first - input.reg;
    input.reg = used_inputs[k].first;
    input.len = used_inputs[k].second;
  }
  // The straight-line compactor derives every range width from Instr::len.
  // Structured matrix calls use that field for the result width while
  // their operands can have different widths, so retain the original
  // register numbering until those instructions carry explicit spans.
  if (!has_back_edge && !has_unmodelled_ranges) compact_island(prog);
  if (has_back_edge) {
    sink_program_fills(prog);
    elide_program_dead_constants(prog);
  }
  if (prog.code.size() > max_code) {
    prog.native_adj = false;
    return;
  }
  if (native && adjoints) ++*adjoints;
  // Generated quantities have no backward consumer.
  prog.native_adj = native && gen_adjoint(prog, keep_every_clear) &&
                    !debug_env("STANLI_NO_NATIVE_ADJ");
}
const std::vector<char>& Lowering::slot_activity() {
  if (swept_activity_ops > g.ops.size()) {
    swept_slot_active.clear();
    swept_activity_ops = 0;
  }
  for (size_t k = swept_slot_active.size(); k < g.slots.size(); ++k)
    swept_slot_active.push_back(g.slots[k].is_param ? 1 : 0);
  for (; swept_activity_ops < g.ops.size(); ++swept_activity_ops) {
    const Op& op = g.ops[swept_activity_ops];
    bool any = false;
    for (int j = 0; j < op.n_in && !any; ++j)
      any = op.in[j] >= 0 && swept_slot_active[(size_t)op.in[j]];
    if (!any) continue;
    if (op.out >= 0) swept_slot_active[(size_t)op.out] = 1;
    if (op.out2 >= 0) swept_slot_active[(size_t)op.out2] = 1;
  }
  return swept_slot_active;
}
void Lowering::mark_live_in_activity(IslandProg& prog,
                                     const std::vector<int>& in_slots) {
  if (in_write_array || region_current || prog.ins.size() != in_slots.size() ||
      debug_env("STANLI_NO_LIVE_IN_ACTIVITY"))
    return;
  const std::vector<char>& active = slot_activity();
  for (size_t k = 0; k < in_slots.size(); ++k)
    prog.ins[k].active = active[(size_t)in_slots[k]] != 0;
}
// Compile `s` (a statement region) or `e` (a ternary) into a program.
void Lowering::lower_island(const mir::Stmt* s, const mir::Expr* e,
                            IslandRegion* reg, Range* expr_out,
                            std::shared_ptr<IslandProg>* prog_out,
                            bool copies_across_checks) {
  auto prog = std::make_shared<IslandProg>();
  ProgramCompiler c{*prog, fun_defs};
  c.in_write_array = in_write_array;
  c.checked_region = s;
  // Non-returning statement calls may print or reject. A register program
  // would replay them during reverse mode, so ProgramCompiler refuses them
  // until necessity islands have an execute-once effect path.
  std::set<std::string> names;
  if (s) mir::collect_names(*s, &names);
  if (e) mir::collect_names(*e, &names);
  configure_island_compiler(c, *prog, *reg, names, s);
  if (!in_write_array) {
    c.bind_target = [&](Range* r) {
      const int slot = current_target_slot();
      r->reg = c.alloc(1);
      r->len = 1;
      prog->ins.push_back(IslandProg::LiveIn{r->reg, 1});
      reg->in_slots.push_back(slot);
      return true;
    };
  }
  std::set<std::string> outer_names, outer_int_names;
  // `target +=` inside the region accumulates into a register of its
  // own, seeded to zero, and the total leaves as one more live-out that
  // lowering registers as a target term. A `~` statement cannot go here
  // (its dropped constants depend on argument types the program binds
  // uniformly), and stanc lowers `~` to TargetPE with the propto form
  // already chosen, so the compiler refuses what it cannot reproduce.
  int target_reg = -1;
  if (s) {
    target_reg = c.alloc(1);
    const double zero = 0.0;
    c.emit_const(target_reg, &zero, 1);
    c.target_reg = target_reg;
  }
  // The names the statement assigns that it does not declare itself.
  std::vector<std::string> pre;
  // The integers among them that leave the region folded, not as live-outs.
  std::set<std::string> folded_out;
  if (s) outer_assigned_names(*s, &pre);
  try {
    if (s) {
      // A local declared before the region but never assigned has no
      // slot yet (lowering makes one on first assignment), so there is
      // no outside value to read: the region declares it itself. Stan
      // initializes a local to NaN, and an arm that does not assign it
      // has to leave it that way.
      for (const std::string& name : pre) {
        if (scope.count(name) || decls.count(name)) outer_names.insert(name);
        if (int_locals.count(name)) outer_int_names.insert(name);
      }
      for (const std::string& name : pre) {
        if (scope.count(name) || int_locals.count(name)) continue;
        auto dl = decls.find(name);
        if (dl == decls.end()) continue;
        Range view;
        view.rows = dl->second.si.rows;
        view.cols = dl->second.si.cols;
        view.kind = dl->second.si.kind;
        if (is_array(dl->second.si)) {
          const ArrayShape& arr = array_shape(dl->second.si);
          view.dims = arr.dims;
          view.leaf = arr.leaf;
        }
        const double fill =
            dl->second.int_array
                ? static_cast<double>(std::numeric_limits<int>::min())
                : std::numeric_limits<double>::quiet_NaN();
        c.declare(name, (int)dl->second.len, view, fill);
      }
      c.stmt(*s);
      std::vector<std::string> assigned;
      outer_assigned_names(*s, &assigned);
      for (const std::string& name : assigned) {
        const bool is_outer_int = outer_int_names.count(name) != 0;
        if (!outer_names.count(name) && !is_outer_int) continue;
        auto it = c.reals.find(name);
        if (it == c.reals.end()) continue;
        reg->out_names.push_back(name);
        reg->out_is_int.push_back(is_outer_int);
        reg->out_views.push_back(it->second);
        for (int k = 0; k < it->second.len; ++k)
          prog->out_regs.push_back(it->second.reg + k);
      }
      if (has_target_pe(*s)) {
        reg->has_target = true;
        prog->out_regs.push_back(target_reg);
      }
      for (size_t k = 0; k < reg->out_names.size(); ++k) {
        if (reg->out_is_int[k] || !c.may_be_empty(reg->out_names[k])) continue;
        reg->out_empty_status.push_back(k);
        prog->out_regs.push_back(c.empty_status_register(reg->out_names[k]));
      }
      // An integer the region folded is one this lowering holds a copy
      // of, and the copy is a compile-time constant every later size,
      // index and read would keep using. The region compiler folds only
      // what certainly happens, so the value it ends with is the one
      // every path through the region leaves behind. Nothing carries an
      // integer out of the program itself: a live-out is a register, and
      // registers hold doubles.
      for (const std::string& name : assigned) {
        auto folded = c.ints.find(name);
        auto held = int_env.find(name);
        if (folded != c.ints.end() && folded->second.size() == 1 &&
            held != int_env.end()) {
          held->second = folded->second[0];
          folded_out.insert(name);
        }
      }
    } else {
      *expr_out = c.expr(*e);
      for (int k = 0; k < expr_out->len; ++k)
        prog->out_regs.push_back(expr_out->reg + k);
    }
    c.finish();
  } catch (Bail& b) {
    fail("runtime-control region: " + b.why, s ? s->raw : e->raw);
  }
  // No live-out register is legitimate when the region found live-outs
  // and every one of them is zero-width: the data made the values empty,
  // as `matrix[0, 0]` from a dimension table does, so there is nothing
  // for the program to carry out. Finding no live-out at all is the
  // mistake this catches -- a region that lost what it was to produce --
  // unless the region's entire purpose was a conditional effect: that has
  // no data output by design, its value being the output or exception.
  // A statement that assigns nothing outside itself has nothing to lose.
  // Neither does one whose outer writes all leave as folded integers or
  // were never compiled, as in a loop that runs no times. It still runs,
  // because its checks can reject.
  reg->has_effect = island_has_effect(*prog);
  const bool loses_assignment =
      std::any_of(pre.begin(), pre.end(), [&](const std::string& name) {
        return (c.reals.count(name) || c.ints.count(name)) &&
               !folded_out.count(name);
      });
  if (prog->out_regs.empty() && !(e && expr_out->len == 0) &&
      (s == nullptr || (reg->out_names.empty() && loses_assignment)) &&
      !reg->has_effect)
    fail("runtime-control region produces nothing", s ? s->raw : e->raw);
  // The live-ins are read where the island op will go, after every op so
  // far, so a slot that no parameter reaches yet holds data there. Stan
  // holds such a value as a double, so it takes no adjoint, and dropping
  // its adjoint code moves no op and changes no other adjoint.
  mark_live_in_activity(*prog, reg->in_slots);
  finalize_island_program(*prog, !in_write_array, false, true,
                          std::numeric_limits<size_t>::max(), nullptr,
                          copies_across_checks);
  *prog_out = std::move(prog);
}
std::vector<int> Lowering::pack_island_inputs(IslandProg& prog,
                                              std::vector<int> inputs) {
  if (inputs.size() <= 6) {
    for (size_t k = 0; k < inputs.size(); ++k) {
      prog.ins[k].input = (int)k;
    }
  } else {
    // Op::in is deliberately compact. Pack just enough leading live-ins
    // to leave five ordinary descriptors; the program's LiveIn records
    // retain the individual register ranges and point into the packed one.
    const size_t packed_count = inputs.size() - 5;
    for (size_t k = 0; k < packed_count; ++k) {
      auto& input = prog.ins[k];
      if (input.len == 0 || input.len == g.slots[inputs[k]].len) continue;
      inputs[k] = emit_raw(input.len == 1 ? OP_INDEX : OP_SLICE, {inputs[k]},
                           input.len, {}, {input.offset})
                      .slot;
      input.offset = 0;
    }
    int packed = inputs[0];
    int64_t packed_len = g.slots[packed].len;
    for (size_t k = 1; k < packed_count; ++k) {
      packed_len += g.slots[inputs[k]].len;
      packed = emit_raw(OP_CONCAT2, {packed, inputs[k]}, packed_len, {}).slot;
    }
    int offset = 0;
    for (size_t k = 0; k < packed_count; ++k) {
      prog.ins[k].input = 0;
      prog.ins[k].offset += offset;
      offset += g.slots[inputs[k]].len;
    }
    std::vector<int> compact{packed};
    for (size_t k = packed_count; k < inputs.size(); ++k) {
      prog.ins[k].input = (int)compact.size();
      compact.push_back(inputs[k]);
    }
    inputs = std::move(compact);
  }
  return inputs;
}
// The OP_ISLAND for a compiled region, plus one extraction per live-out.
void Lowering::emit_island(const std::shared_ptr<IslandProg>& prog,
                           const IslandRegion& reg,
                           const std::vector<int>& out_lens,
                           std::vector<int>* out_slots) {
  int64_t packed = 0;
  for (int len : out_lens) packed += len;
  Op is;
  is.opcode = OP_ISLAND;
  std::vector<int> inputs = pack_island_inputs(*prog, reg.in_slots);
  for (int slot : inputs) prep.island_inputs += g.slots[slot].len;
  if (!prog->native_adj) {
    std::vector<std::pair<int, int>> input_ranges;
    for (const auto& input : prog->ins)
      input_ranges.emplace_back(input.reg, input.len);
    prog->replay_initialized = program_initializes_reads(*prog, input_ranges);
  }
  is.n_in = (int)inputs.size();
  for (int k = 0; k < is.n_in; ++k) is.in[k] = inputs[k];
  is.out = add_slot(packed, false);
  is.udata = prog.get();
  g.udata_pool.push_back(prog);
  g.ops.push_back(is);
  // A single nonempty live-out already occupies this entire fresh slot.
  // Keep it distinct from all live-ins, but avoid an identity extraction.
  if (out_lens.size() == 1 && out_lens[0] > 0 &&
      !debug_env("STANLI_NO_REGION_DIRECT_OUTPUT")) {
    out_slots->push_back(is.out);
    return;
  }
  int64_t off = 0;
  for (size_t k = 0; k < out_lens.size(); ++k) {
    const int len = out_lens[k];
    const Val v =
        emit_raw(len == 1 ? OP_INDEX : OP_SLICE, {is.out}, len, {}, {(int)off});
    out_slots->push_back(v.slot);
    off += len;
  }
}
// `if (<not known while building the graph>) ... else ...`
void Lowering::lower_runtime_ifelse(const mir::Stmt& s) {
  if (structured_unroll_depth > 0) throw SpecializationRefused{};
  if (s.kind == mir::Stmt::IfElse && has_loop_control(s))
    throw LoopControlInBranch{};
  IslandRegion reg;
  std::shared_ptr<IslandProg> prog;
  Range ignored;
  lower_island(&s, nullptr, &reg, &ignored, &prog);
  if (wa_trial_armed && &s != wa_trial_loop) {
    int64_t width = 0;
    for (int slot : reg.in_slots) width += g.slots[slot].len;
    if (width > kWideTripIsland) throw WideTripIsland{};
  }
  if (runtime_island_log) runtime_island_log->push_back({&s, prog, reg, false});
  commit_island_region(prog, reg);
}
void Lowering::commit_island_region(const std::shared_ptr<IslandProg>& prog,
                                    const IslandRegion& reg) {
  // Widths come from the region compiler's own registers: they are what
  // out_regs packs, and they already reflect a zero-size declaration the
  // region's assignment sized.
  std::vector<int> out_lens;
  for (const Range& v : reg.out_views) out_lens.push_back(v.len);
  if (reg.has_target) out_lens.push_back(1);
  out_lens.insert(out_lens.end(), reg.out_empty_status.size(), 1);
  const auto region_view = [&](size_t k) {
    const Range& out_view = reg.out_views[k];
    if (out_view.kind == ViewKind::Array)
      return array_view(out_view.dims, out_view.leaf);
    SlotInfo si;
    si.rows = out_view.rows;
    si.cols = out_view.cols;
    si.kind = out_view.kind;
    return si;
  };
  // Nothing to carry out and no target to accumulate: every live-out is
  // zero-width, so the region has no observable effect and its values
  // keep the empty shape they already have outside. A `target +=` would
  // have put its own register here, so this cannot drop one -- and a
  // print()/reject() have no live-out by design, so it cannot either.
  // An unsized local that the region assigned only empty values still
  // takes their shape, so a later read sees an empty container.
  if (prog->out_regs.empty() && !reg.out_names.empty() && !reg.has_effect) {
    for (size_t k = 0; k < reg.out_names.size(); ++k) {
      auto dl = decls.find(reg.out_names[k]);
      if (dl != decls.end() && dl->second.deferred_shape) {
        dl->second.si = region_view(k);
        dl->second.deferred_shape = false;
        dl->second.sized_by_region = true;
      }
    }
    return;
  }
  std::vector<int> out_slots;
  emit_island(prog, reg, out_lens, &out_slots);
  if (runtime_island_log && !runtime_island_log->empty() &&
      runtime_island_log->back().prog == prog)
    runtime_island_log->back().emitted = true;
  // Later statements read the island's results, not the old values.
  for (size_t k = 0; k < reg.out_names.size(); ++k) {
    const std::string& name = reg.out_names[k];
    SlotInfo si;
    if (reg.out_is_int[k]) {
      // This local was an SInt before the loop.  Its loop-carried value is
      // now a register-program result; retain the UInt type but make it a
      // graph-local runtime value so later branches and scalar reads use
      // the value the loop actually produced.
      si = view_of(mir::UnsizedView{0, mir::UnsizedLeaf::Int});
      si.param_free = false;
      scope[name] = Val{out_slots[k], false, si};
      decls[name] = DeclView{1, false, si};
      int_env.erase(name);
      int_locals.erase(name);
      td_erase(name);
      continue;
    }
    bool shaped_outside = false;
    auto old = scope.find(name);
    if (old != scope.end()) {
      si = old->second.si;
      shaped_outside = g.slots[old->second.slot].len != 0;
    } else {
      auto dl = decls.find(name);
      if (dl != decls.end()) {
        si = dl->second.si;
        shaped_outside = dl->second.len != 0;
      }
    }
    if (!shaped_outside) {
      // The outside declaration was zero-size, which Stan's assignment
      // resizes; the region's registers carry the real shape.
      si = region_view(k);
      auto dl = decls.find(name);
      if (dl != decls.end()) {
        dl->second.len = reg.out_views[k].len;
        dl->second.si = si;
        dl->second.sized_by_region = true;
      }
    }
    // Runtime regions conservatively return parameter-dependent live-outs;
    // treating one as data without a per-output dependency proof would
    // select kernels that deliberately omit adjoints for that input.
    si.param_free = false;
    scope[name] = Val{out_slots[k], scalar_autodiff(), si};
    // Its value is now known only at run time, as with an integer above.
    td_erase(name);
  }
  for (const std::string& name : reg.out_names) empty_status_slots.erase(name);
  size_t next = reg.out_views.size();
  if (reg.has_target) push_target_term(out_slots[next++]);
  for (size_t k : reg.out_empty_status)
    empty_status_slots[reg.out_names[k]] = out_slots[next++];
}
namespace {

// Whether the merged island's generated adjoint is the separate islands'
// adjoints, last statement first, instruction for instruction: the same
// opcode and immediates, cells and value registers related by one map,
// segments at the corresponding places, and the same live-out cells. Two
// statements share a merged cell or register only where both are the same
// element of a live-in slot. The merged program can be finalized with other
// passes than a statement alone (a reject gates constant removal and
// compaction, and, unless the merged lowering asks for copies_across_checks,
// copy propagation), and this check is what proves that it was not changed
// by that.
class AdjointCorrespondence {
 public:
  // Slots numbered from `fresh` on were created by the lowering itself (a
  // data value is materialized on first use), so the separate and the
  // merged lowering number them differently; they are matched one to one.
  AdjointCorrespondence(const IslandProg& merged,
                        const std::vector<int>& merged_slots, int fresh)
      : merged_(merged),
        fresh_(fresh),
        why_(),
        cell_owner_((size_t)merged.adj.n_regs, -1),
        reg_owner_((size_t)merged.n_regs, -1),
        merged_cell_in_(live_in_cells(merged, merged_slots)),
        merged_reg_in_(live_in_regs(merged, merged_slots)) {}

  // Piece `k` is the statement's own program; its code must follow next.
  bool add_piece(int k, const IslandProg& piece,
                 const std::vector<int>& piece_slots) {
    const AdjProgram& a = piece.adj;
    const AdjProgram& m = merged_.adj;
    if (a.empty() || !piece.calls.empty())
      return fail("a statement has no adjoint or has a call");
    std::vector<int> cells((size_t)a.n_regs, -1),
        regs((size_t)piece.n_regs, -1);
    const auto cell_in = live_in_cells(piece, piece_slots);
    const auto reg_in = live_in_regs(piece, piece_slots);
    const auto bind = [&](std::vector<int>& map, std::vector<int>& owner,
                          const std::vector<std::pair<int, int>>& from_in,
                          const std::vector<std::pair<int, int>>& to_in, int x,
                          int y, int width) {
      for (int i = 0; i < width; ++i) {
        const int u = x + i, v = y + i;
        if (u < 0 || v < 0 || (size_t)u >= map.size() ||
            (size_t)v >= owner.size())
          return fail("register out of range");
        if (map[(size_t)u] >= 0) {
          if (map[(size_t)u] != v) return fail("inconsistent map");
          continue;
        }
        // A live-in element maps to the same element of the same slot.
        if (!same_element(from_in[(size_t)u], to_in[(size_t)v]))
          return fail("live-in element differs");
        const bool live_in = from_in[(size_t)u].first >= 0;
        // Within one statement the map is one to one; across statements
        // only a live-in element is shared.
        if (owner[(size_t)v] >= 0 && (owner[(size_t)v] == k || !live_in))
          return fail("two cells share a merged cell");
        map[(size_t)u] = v;
        owner[(size_t)v] = k;
      }
      return true;
    };
    const auto cell = [&](int x, int y, int width) {
      return bind(cells, cell_owner_, cell_in, merged_cell_in_, x, y, width);
    };
    const auto reg = [&](int x, int y, int width) {
      return bind(regs, reg_owner_, reg_in, merged_reg_in_, x, y, width);
    };
    const int begin = pos_;
    for (const AdjInstr& A : a.code) {
      if ((size_t)pos_ >= m.code.size())
        return fail("merged adjoint is shorter");
      const AdjInstr& B = m.code[(size_t)pos_++];
      if (A.code != B.code || A.len != B.len || A.mask != B.mask ||
          A.sub != B.sub || A.bcast != B.bcast || A.code == Program::CALL)
        return fail("instruction differs");
      int width[4] = {0, 0, 0, 0};  // dst, a, b, c
      if (!field_widths(A, width)) return fail("unknown field widths");
      const int xa[4] = {A.dst, A.a, A.b, A.c}, xb[4] = {B.dst, B.a, B.b, B.c};
      const int va[4] = {A.vd, A.va, A.vb, A.vc},
                vb[4] = {B.vd, B.va, B.vb, B.vc};
      for (int f = 0; f < 4; ++f) {
        if (width[f] == 0) {
          // EXTREMA_RANGE keeps immediates in b and c.
          if (A.code == Program::EXTREMA_RANGE && f > 1 && xa[f] != xb[f])
            return fail("immediate differs");
          continue;
        }
        if (!cell(xa[f], xb[f], width[f]) || !reg(va[f], vb[f], width[f]))
          return false;  // bind said why
      }
    }
    // Segments at the corresponding places. A statement without control
    // runs its whole adjoint; inside the merged program that is one block.
    if (a.segments.empty()) {
      if (pos_ > begin) expected_.push_back({k, {begin, pos_}});
    } else {
      for (const auto& seg : a.segments)
        expected_.push_back({k, {seg.begin + begin, seg.end + begin}});
    }
    pieces_.push_back({&piece, std::move(cells), std::move(regs)});
    return true;
  }

  const std::string& why() const { return why_; }
  bool fail(const char* why) const {
    why_ = why;
    return false;
  }

  // After every piece: nothing left over, the segments in forward order,
  // and the last statement's live-outs on the merged live-out cells.
  bool finish(const IslandProg& last) const {
    const AdjProgram& m = merged_.adj;
    if ((size_t)pos_ != m.code.size() || pieces_.empty())
      return fail("merged adjoint is longer");
    // Forward order is statement order, which is the reverse of the order
    // the pieces were added in (last statement first).
    std::vector<AdjProgram::Segment> want;
    for (size_t k = pieces_.size(); k-- > 0;)
      for (const auto& e : expected_)
        if ((size_t)e.first == k) want.push_back(e.second);
    if (m.segments.empty()) {
      if (want.size() > 1) return fail("segments differ");
      if (want.size() == 1 && !(want[0].begin == 0 && want[0].end == pos_))
        return fail("segments differ");
    } else {
      if (want.size() != m.segments.size())
        return fail("segment count differs");
      for (size_t s = 0; s < want.size(); ++s)
        if (want[s].begin != m.segments[s].begin ||
            want[s].end != m.segments[s].end)
          return fail("segments differ");
    }
    const Piece& p = pieces_.front();
    if (last.out_regs.size() != merged_.out_regs.size())
      return fail("live-out count differs");
    for (size_t q = 0; q < last.out_regs.size(); ++q) {
      const int cell =
          p.cells[(size_t)last.adj.adj_reg[(size_t)last.out_regs[q]]];
      const int want_cell = m.adj_reg[(size_t)merged_.out_regs[q]];
      if (cell >= 0 && cell != want_cell) return fail("live-out cell differs");
      if (cell < 0 && cell_owner_[(size_t)want_cell] >= 0)
        return fail("live-out cell differs");
    }
    return true;
  }

 private:
  struct Piece {
    const IslandProg* prog;
    std::vector<int> cells, regs;
  };

  // (slot, element) of every live-in register or cell; (-1, -1) elsewhere.
  static std::vector<std::pair<int, int>> live_in_regs(
      const IslandProg& p, const std::vector<int>& slots) {
    std::vector<std::pair<int, int>> out((size_t)p.n_regs, {-1, -1});
    for (size_t k = 0; k < p.ins.size() && k < slots.size(); ++k)
      for (int i = 0; i < p.ins[k].len; ++i)
        out[(size_t)(p.ins[k].reg + i)] = {slots[k], p.ins[k].offset + i};
    return out;
  }
  static std::vector<std::pair<int, int>> live_in_cells(
      const IslandProg& p, const std::vector<int>& slots) {
    std::vector<std::pair<int, int>> out((size_t)p.adj.n_regs, {-1, -1});
    for (size_t k = 0; k < p.ins.size() && k < slots.size(); ++k)
      for (int i = 0; i < p.ins[k].len; ++i)
        out[(size_t)p.adj.adj_reg[(size_t)(p.ins[k].reg + i)]] = {
            slots[k], p.ins[k].offset + i};
    return out;
  }

  // The width of each register field an adjoint instruction names, as
  // gen_adjoint mapped it; zero where the field is not a register.
  static bool field_widths(const AdjInstr& A, int* w) {
    Program::Instr probe;
    probe.code = A.code;
    probe.len = A.len;
    probe.sub = A.sub;
    probe.bcast = A.bcast;
    probe.c = A.c;
    const ProgramOpSpec& spec = program_spec_of(probe);
    w[0] = program_output_len(probe);
    if (A.code == Program::DENSITY) {
      const int ar = program_density_arity(A.len);
      if (ar > 3) {
        w[1] = ar;
      } else {
        w[1] = 1;
        w[2] = ar > 1 ? 1 : 0;
        w[3] = ar > 2 ? 1 : 0;
      }
      return true;
    }
    if (A.code == Program::DYN_INDEX) {
      w[1] = A.len;
      return true;
    }
    if (A.code == Program::EXTREMA_RANGE) {
      w[1] = A.len;
      return true;
    }
    if (spec.has(kProgramNoInputs)) return true;
    w[1] = program_input_len(probe, 0);
    w[2] = program_reads(probe, 1) ? program_input_len(probe, 1) : 0;
    w[3] = program_reads(probe, 2) ? program_input_len(probe, 2) : 0;
    return true;
  }

  bool same_element(std::pair<int, int> x, std::pair<int, int> y) {
    if (x.first < 0 || y.first < 0) return x.first < 0 && y.first < 0;
    if (x.second != y.second) return false;
    if (x.first < fresh_ || y.first < fresh_) return x.first == y.first;
    const auto [at, added] = fresh_map_.emplace(x.first, y.first);
    if (!added) return at->second == y.first;
    return fresh_taken_.insert(y.first).second;
  }

  const IslandProg& merged_;
  const int fresh_;
  std::map<int, int> fresh_map_;
  std::set<int> fresh_taken_;
  mutable std::string why_;
  std::vector<int> cell_owner_, reg_owner_;
  std::vector<std::pair<int, int>> merged_cell_in_, merged_reg_in_;
  std::vector<std::pair<int, AdjProgram::Segment>> expected_;
  std::vector<Piece> pieces_;
  int pos_ = 0;
};

}  // namespace

// Guard-chain merge. A user function often starts with argument checks,
// `if (bad) reject(...)`, and continues with a branch that produces the
// result. Each check becomes an island with no live-out of its own, and each
// island pays for its live-in copies, its adjoint file and an executor step.
// A chain of such guards and the runtime `if` after them compile to one
// island, which runs the same statement bodies in source order.
//
// The chain is first lowered exactly as before, one statement at a time,
// which is also what decides that each statement reaches
// lower_runtime_ifelse. When the separate programs prove the merge exact
// (below), the lowering rolls back to the first statement and commits one
// island for the whole chain. A refused merge rolls back again and lowers the
// statements one at a time once more, so its graph is the one it was.
//
// Exactness. Every guard assigns no outer name, adds no target term and has
// an effect, so no statement reads what an earlier one wrote and the target
// term keeps its one position. Every statement has a generated adjoint whose
// active live-ins are immutable: island_bwd_native then continues each
// slot's adjoint from the slot (load, the terms in reverse instruction
// order, store), so the separate islands form one chain per slot, and the
// merged island adds the same terms in the same order between one load and
// one store. Each statement has an active live-in, so constfold could not
// have folded any of them. The merged island must again have a generated
// adjoint with immutable active live-ins, at most six inputs (no packing),
// no slot bound twice, and the last statement's live-outs, target term and
// empty statuses. Each guard emitted only its island, so the merged island's
// effect sits where the first guard's did, and partition sees the same
// barrier (an island never joins a fused lane).
bool Lowering::guard_chain_candidate(const std::vector<mir::Stmt>& body,
                                     size_t i) {
  const auto runtime_if = [&](const mir::Stmt& s) {
    return s.kind == mir::Stmt::IfElse && !has_loop_control(s);
  };
  if (i + 1 >= body.size() || !runtime_if(body[i]) || !runtime_if(body[i + 1]))
    return false;
  if (in_write_array || region_current || structured_unroll_depth > 0 ||
      bounded_specialization || debug_env("STANLI_NO_ISLAND_MERGE"))
    return false;
  // The first statement must be a guard, which assigns no outer name, and
  // must reach lower_runtime_ifelse (lower_stmt_impl asks the same question).
  std::vector<std::string> assigned;
  outer_assigned_names(body[i], &assigned);
  return assigned.empty() && !try_eval_pure(body[i].cond);
}

Lowering::Flow Lowering::lower_guard_chain(const std::vector<mir::Stmt>& body,
                                           size_t i, size_t* next) {
  // The statements that could join: consecutive runtime `if`s.
  size_t limit = i;
  while (limit < body.size() && body[limit].kind == mir::Stmt::IfElse &&
         !has_loop_control(body[limit]))
    ++limit;
  std::set<std::string> mentioned, written;
  for (size_t k = i; k < limit; ++k) {
    mir::collect_names(body[k], &mentioned);
    std::vector<std::string> assigned;
    assigned_names(body[k], &assigned);
    written.insert(assigned.begin(), assigned.end());
  }
  mentioned.insert(written.begin(), written.end());
  const WaSnapshot before = wa_snapshot(mentioned, &written);
  const std::map<std::string, int> empty_before = empty_status_slots;
  const auto roll_back = [&] {
    WaSnapshot copy = before;
    wa_restore(copy);
    empty_status_slots = empty_before;
  };

  // The separate lowering, recording what each statement compiled to.
  struct Alone {
    RuntimeIsland island;
    bool island_only = false;  // one island op and nothing else
    bool joinable = false;     // native adjoint, immutable active live-ins
    bool guard = false;
  };
  std::vector<Alone> alone;
  std::vector<RuntimeIsland> log;
  Flow flow = Flow::Next;
  size_t k = i;
  for (; k < limit; ++k) {
    // Only a statement that goes straight to lower_runtime_ifelse is lowered
    // here, so a rollback undoes nothing but islands. A decided condition
    // ends the chain before its statement.
    if (k > i && try_eval_pure(body[k].cond)) break;
    log.clear();
    const size_t ops_before = g.ops.size();
    std::vector<RuntimeIsland>* const outer_log = runtime_island_log;
    runtime_island_log = &log;
    try {
      flow = lower_stmt(body[k]);
    } catch (...) {
      runtime_island_log = outer_log;
      throw;
    }
    runtime_island_log = outer_log;
    Alone a;
    if (log.size() == 1 && log[0].stmt == &body[k] && log[0].emitted) {
      a.island = log[0];
      const IslandProg& p = *a.island.prog;
      bool any_active = false;
      a.joinable = p.native_adj;
      for (const auto& li : p.ins)
        if (li.active) {
          any_active = true;
          a.joinable = a.joinable && li.immutable;
        }
      a.joinable = a.joinable && any_active;
      a.island_only = g.ops.size() == ops_before + 1;
      std::vector<std::string> assigned;
      outer_assigned_names(body[k], &assigned);
      a.guard = a.joinable && a.island_only && assigned.empty() &&
                a.island.reg.out_names.empty() && p.out_regs.empty() &&
                !a.island.reg.has_target && a.island.reg.has_effect;
    }
    alone.push_back(std::move(a));
    if (flow != Flow::Next || !alone.back().guard) {
      ++k;
      break;
    }
  }
  *next = k;
  // The chain: guards, then the statement after them if it can join.
  size_t m = 0;
  while (m < alone.size() && alone[m].guard) ++m;
  if (m < alone.size() && alone[m].joinable && flow == Flow::Next) ++m;
  if (m < 2) return flow;

  // Compile the chain as one statement list, from the state before it.
  roll_back();
  mir::Stmt chain;
  chain.kind = mir::Stmt::SList;
  chain.raw = body[i].raw;
  for (size_t j = 0; j < m; ++j) chain.body.push_back(body[i + j]);
  // The first attempt finalizes the merged program as any island. A reject
  // or a max() in a guard turns copy propagation off for that whole program,
  // while a last statement without them gets it alone, so when the adjoint
  // check refuses the first attempt, the second propagates copies across
  // them (finalize_island_program's copies_across_checks). Both attempts
  // are checked against the same separate statements, so a chain that
  // merges on the first attempt gets the program that it got before.
  IslandRegion reg;
  std::shared_ptr<IslandProg> prog;
  std::string refusal;
  bool adjoint_refused = false;
  for (int attempt = 0; attempt < 2; ++attempt) {
    if (attempt > 0) {
      if (!adjoint_refused || debug_env("STANLI_NO_GUARD_CHAIN_COPY_PROP"))
        break;
      roll_back();
      reg = IslandRegion{};
      prog.reset();
      refusal.clear();
      adjoint_refused = false;
    }
    try {
      Range ignored;
      lower_island(&chain, nullptr, &reg, &ignored, &prog, attempt > 0);
      const RuntimeIsland& last = alone[m - 1].island;
      const std::set<int> slots(reg.in_slots.begin(), reg.in_slots.end());
      bool immutable = true;
      for (const auto& li : prog->ins) immutable &= !li.active || li.immutable;
      if (!prog->native_adj)
        refusal = "no generated adjoint";
      else if (!immutable)
        refusal = "an active live-in is written";
      else if (reg.in_slots.size() > 6)
        refusal = "more than six inputs";
      else if (slots.size() != reg.in_slots.size())
        refusal = "two names on one slot";
      else if (!reg.has_effect || reg.out_names != last.reg.out_names ||
               reg.out_is_int != last.reg.out_is_int ||
               reg.has_target != last.reg.has_target ||
               reg.out_empty_status != last.reg.out_empty_status)
        refusal = "live-outs differ from the last statement's";
      if (refusal.empty()) {
        AdjointCorrespondence same(*prog, reg.in_slots, (int)before.n_slots);
        for (size_t j = m; refusal.empty() && j-- > 0;)
          if (!same.add_piece((int)(m - 1 - j), *alone[j].island.prog,
                              alone[j].island.reg.in_slots))
            refusal = "adjoint of statement " + std::to_string(j + 1) +
                      " differs: " + same.why();
        if (refusal.empty() && !same.finish(*alone[m - 1].island.prog))
          refusal = "adjoint layout differs: " + same.why();
        adjoint_refused = !refusal.empty();
      }
    } catch (const std::exception& error) {
      // A compile refusal (CompileError) or an internal limit of the region
      // compiler: keep the separate islands.
      refusal = std::string("compile: ") + error.what();
    }
    if (refusal.empty()) break;
  }
  const bool merged = refusal.empty();
  if (merged) {
    commit_island_region(prog, reg);
    *next = i + m;
    return Flow::Next;
  }
  // Refused: the statements as they were, one at a time.
  roll_back();
  if (debug_env("STANLI_DEBUG_ISLAND"))
    emit_diagnostic("island: guard chain of " + std::to_string(m) +
                    " statements kept separate: " + refusal);
  for (k = i; k < *next; ++k)
    if (const Flow f = lower_stmt(body[k]); f != Flow::Next) {
      *next = k + 1;
      return f;
    }
  return flow;
}
void Lowering::require_assigned(const std::string& name) {
  if (empty_status_slots.empty()) return;
  const auto found = empty_status_slots.find(name);
  if (found == empty_status_slots.end()) return;
  IslandRegion reg;
  reg.in_slots.push_back(found->second);
  reg.has_effect = true;
  // Graph code runs on every path, so after this check it is assigned.
  empty_status_slots.erase(found);
  auto prog = std::make_shared<IslandProg>();
  ProgramCompiler c{*prog, fun_defs};
  const int status = c.alloc(1);
  prog->ins.push_back(IslandProg::LiveIn{status, 1});
  c.emit_empty_check(name, status);
  mark_live_in_activity(*prog, reg.in_slots);
  finalize_island_program(*prog, !in_write_array, false, true);
  std::vector<int> out_slots;
  emit_island(prog, reg, {}, &out_slots);
}
// `<not known while building the graph> ? a : b`
Lowering::Val Lowering::lower_runtime_ternary(const mir::Expr& e) {
  if (structured_unroll_depth > 0) throw SpecializationRefused{};
  IslandRegion reg;
  std::shared_ptr<IslandProg> prog;
  Range value;
  lower_island(nullptr, &e, &reg, &value, &prog);
  std::vector<int> out_slots;
  emit_island(prog, reg, {value.len}, &out_slots);
  SlotInfo si;
  if (value.kind == ViewKind::Array) {
    si = array_view(value.dims, value.leaf, false);
  } else {
    si.rows = value.rows;
    si.cols = value.cols;
    si.kind = value.kind;
  }
  return {out_slots[0], scalar_autodiff(), si};
}
// Stan evaluates only the taken arm of a ternary. A select evaluates both,
// so each arm must be safe to run when it is not taken:
//  - no op of an arm may throw, or the untaken arm could reject a draw that
//    Stan accepts;
//  - no op of an arm may multiply its output adjoint by a value in its
//    backward. The untaken arm still runs backward with a zero seed, and
//    0 * inf would make an active adjoint NaN where Stan never ran the arm.
// is_pure_dce_op is exactly that pair of facts. The condition is evaluated
// in Stan as well, so it may also index at run time or do integer
// arithmetic; those ops throw where Stan's evaluation throws, before the
// arms run, and neither has an adjoint that multiplies by a value.
// `&&`, `||`, effectful conditions and non-scalar results keep the island.
std::optional<Lowering::Val> Lowering::try_lower_select(const mir::Expr& e) {
  if (debug_env("STANLI_NO_SELECT") || e.args.size() != 3 ||
      !mir::is_unsized(e, mir::UnsizedLeaf::Real) || e.unsized.depth != 0)
    return {};
  const mir::Expr& cond = e.args[0];
  if (cond.kind != mir::Expr::FunApp ||
      cond.fn_lib != mir::Expr::Lib::StanLib || cond.args.empty() ||
      cond.args.size() > 2)
    return {};
  const auto comparison = runtime_comparisons().find(cond.name);
  if (comparison == runtime_comparisons().end()) return {};
  // A cheap syntactic screen keeps the rollback below rare. The ops that
  // lowering emits remain the proof.
  const auto simple = [&](const auto& self, const mir::Expr& x) -> bool {
    switch (x.kind) {
      case mir::Expr::Var:
      case mir::Expr::LitInt:
      case mir::Expr::LitReal:
        return true;
      case mir::Expr::Indexed:
      case mir::Expr::IndexSingle:
        break;
      case mir::Expr::FunApp:
        if (x.fn_lib != mir::Expr::Lib::StanLib ||
            (x.name != "PMinus__" && x.name != "PPlus__" &&
             x.name != "Plus__" && x.name != "Minus__"))
          return false;
        break;
      default:
        return false;
    }
    for (const auto& a : x.args)
      if (!self(self, a)) return false;
    return true;
  };
  for (const auto& a : cond.args)
    if (!mir::language_scalar(a) || !simple(simple, a)) return {};
  for (int k = 1; k <= 2; ++k)
    if (!mir::language_scalar(e.args[k]) || expr_effectful(e.args[k]) ||
        !simple(simple, e.args[k]))
      return {};

  const WaMark mark = wa_mark();
  const size_t emitted = region_emitted;
  const size_t children = region_current ? region_current->children.size() : 0;
  const auto abandon = [&]() -> std::optional<Val> {
    wa_rollback(mark);
    region_emitted = std::min(emitted, g.ops.size());
    if (region_current)
      region_current->children.erase(region_current->children.begin() +
                                         static_cast<std::ptrdiff_t>(children),
                                     region_current->children.end());
    return std::nullopt;
  };
  const auto ops_satisfy = [&](size_t from, const auto& allowed) {
    for (size_t i = from; i < g.ops.size(); ++i)
      if (!allowed(g.ops[i])) return false;
    return true;
  };
  try {
    std::optional<Val> condition = lower_runtime_scalar(cond);
    if (!condition || !ops_satisfy(mark.n_ops, [](const Op& op) {
          return is_pure_dce_op(op) || op.opcode == OP_INDEX_DYNAMIC ||
                 op.opcode == OP_INT_ARITH;
        }))
      return abandon();
    const size_t arms_from = g.ops.size();
    const Val a = lower_expr(e.args[1]);
    const Val b = lower_expr(e.args[2]);
    if (!ops_satisfy(arms_from,
                     [](const Op& op) { return is_pure_dce_op(op); }))
      return abandon();
    for (const Val* v : {static_cast<const Val*>(&*condition), &a, &b})
      if (g.slots[v->slot].len != 1 || has_runtime_shape(*v)) return abandon();
    Val v = emit_value(OP_SELECT, {*condition, a, b}, 1, view_of(e.unsized));
    v.autodiff = a.autodiff || b.autodiff;
    return v;
  } catch (const CompileError&) {
    return abandon();
  } catch (const SpecializationRefused&) {
    return abandon();
  } catch (const std::logic_error&) {
    return abandon();
  }
}
// Use the runtime-control compiler as a graph producer for higher-order
// families whose shared implementation already lives there. This keeps a
// straight-line graph call and a call under dynamic control on one callback
// binder and one kernel path instead of growing a second graph-only parser.
Lowering::Val Lowering::lower_program_expression(const mir::Expr& e) {
  IslandRegion reg;
  std::shared_ptr<IslandProg> prog;
  Range value;
  lower_island(nullptr, &e, &reg, &value, &prog);
  std::vector<int> out_slots;
  emit_island(prog, reg, {value.len}, &out_slots);
  SlotInfo si;
  if (value.kind == ViewKind::Array)
    si = array_view(value.dims, value.leaf, e.data_only);
  else {
    si = view_of(e.unsized);
    si.rows = value.rows;
    si.cols = value.cols;
    si.kind = value.kind;
    si.param_free = e.data_only;
  }
  return {out_slots[0], expression_autodiff(e), si};
}
bool Lowering::stmt_effectful(const mir::Stmt& s) {
  return stmt_effects(s) != 0;
}
unsigned Lowering::stmt_effects(const mir::Stmt& s) {
  unsigned effects = 0;
  if (message_action(mir::internal_name(s))) effects |= kMessageEffect;
  // A void function runs only for its effects.
  if (s.fn_lib == mir::Expr::Lib::UserDefined) effects |= kStatefulEffect;
  for (const auto& e : s.fn_args) effects |= expr_effects(e);
  if (s.has_init) effects |= expr_effects(s.init);
  effects |= expr_effects(s.rhs) | expr_effects(s.target) |
             expr_effects(s.lower) | expr_effects(s.upper) |
             expr_effects(s.cond);
  for (const auto& e : s.lhs_idx) effects |= expr_effects(e);
  for (const auto& k : s.body) effects |= stmt_effects(k);
  return effects;
}
// Repeating an expression fewer times is observable for more than RNGs:
// target() reads the accumulator, compiler-internal calls may validate or
// emit, and the callback families can hide effects in another function.
// Admit the ordinary Stan-library expression grammar and explicitly keep
// those effect-capable seams out. User functions are refused wholesale;
// proving a UDF repeatable needs its own interprocedural effect summary.
bool Lowering::repeatable_target_expr(const mir::Expr& e,
                                      const std::string& loopvar) {
  if (e.kind == mir::Expr::Unsupported || expr_references(e, loopvar))
    return false;
  if (e.kind == mir::Expr::FunApp) {
    if (e.fn_lib != mir::Expr::Lib::StanLib) return false;
    if (e.fn_suffix == mir::FnSuffix::Rng || mir::higher_order_call(e) ||
        mir::stateful_intrinsic_kind(e))
      return false;
  }
  for (const auto& a : e.args)
    if (!repeatable_target_expr(a, loopvar)) return false;
  return true;
}
// Conservative statement whitelist for a loop whose only externally
// visible effect is adding iterator-independent terms to target. Locals
// declared under the loop may be initialized and updated; any assignment
// to a name from the enclosing scope refuses the rewrite.
bool Lowering::repeatable_target_stmt(const mir::Stmt& s,
                                      const std::string& loopvar,
                                      const std::set<std::string>& locals,
                                      bool* has_target) {
  const auto expression_ok = [&](const mir::Expr& e) {
    return repeatable_target_expr(e, loopvar);
  };
  switch (s.kind) {
    case mir::Stmt::Block:
    case mir::Stmt::SList:
      for (const auto& child : s.body)
        if (!repeatable_target_stmt(child, loopvar, locals, has_target))
          return false;
      return true;
    case mir::Stmt::TargetPE:
      if (!expression_ok(s.target)) return false;
      *has_target = true;
      return true;
    case mir::Stmt::Decl:
      if (s.read_transform) return false;
      for (const auto& dim : s.decl_type.dims)
        if (!expression_ok(dim)) return false;
      return !s.has_init || expression_ok(s.init);
    case mir::Stmt::Assignment:
      if (!locals.count(s.lhs) || !expression_ok(s.rhs)) return false;
      for (const auto& index : s.lhs_idx)
        if (!expression_ok(index)) return false;
      return true;
    case mir::Stmt::For:
      if (!expression_ok(s.lower) || !expression_ok(s.upper)) return false;
      for (const auto& child : s.body)
        if (!repeatable_target_stmt(child, loopvar, locals, has_target))
          return false;
      return true;
    case mir::Stmt::IfElse:
      if (!expression_ok(s.cond)) return false;
      for (const auto& arm : s.body)
        if (!repeatable_target_stmt(arm, loopvar, locals, has_target))
          return false;
      return true;
    case mir::Stmt::Skip:
      return true;
    default:
      // Checks, print/reject, while/control transfer, returns, and new
      // statement kinds all keep the ordinary per-iteration path.
      return false;
  }
}
// True when every statement assigns a scalar integer local a value that
// needs nothing from run time, possibly under conditions that need nothing
// either. Such statements lower to compile-time integers and no graph ops.
bool Lowering::static_int_bookkeeping(const std::vector<mir::Stmt>& body) {
  if (body.empty()) return false;
  for (const mir::Stmt& s : body) {
    switch (s.kind) {
      case mir::Stmt::Skip:
        break;
      case mir::Stmt::Block:
      case mir::Stmt::SList:
        if (!static_int_bookkeeping(s.body)) return false;
        break;
      case mir::Stmt::Assignment:
        if (!s.lhs_idx.empty() || !int_locals.count(s.lhs) ||
            expr_effectful(s.rhs) || needs_runtime_value(s.rhs))
          return false;
        break;
      case mir::Stmt::IfElse:
        if (expr_effectful(s.cond) || needs_runtime_value(s.cond) ||
            !static_int_bookkeeping(s.body))
          return false;
        break;
      case mir::Stmt::For:
        if (expr_effectful(s.lower) || needs_runtime_value(s.lower) ||
            expr_effectful(s.upper) || needs_runtime_value(s.upper) ||
            !static_int_bookkeeping(s.body))
          return false;
        break;
      default:
        return false;
    }
  }
  return true;
}
// Availability is independent of both MIR's AD type and param_free. A
// data-only loop result lives in a slot without a compile-time observation.
// This probe does not lower or execute anything (in particular, no UDF loop).
bool Lowering::needs_runtime_value(const mir::Expr& e) {
  if (e.kind == mir::Expr::LitInt || e.kind == mir::Expr::LitReal) return false;
  if (e.kind == mir::Expr::Var) {
    const auto v = scope.find(e.name);
    return v != scope.end() && !observation(v->second) &&
           (!v->second.si.param_free ||
            (!int_env.count(e.name) && !td.find(e.name)));
  }
  if (e.kind == mir::Expr::FunApp) {
    if (is_shape_query(e) &&
        try_static_shape_query(e).state == StaticProbeState::Known)
      return false;
    if (mir::stateful_intrinsic_kind(e) || e.fn_suffix == mir::FnSuffix::Rng ||
        (e.fn_lib == mir::Expr::Lib::UserDefined &&
         fun_effectful(mir::function_key(e))) ||
        (mir::is_reduce_sum(e) && reduce_sum_effectful(e)))
      return true;
  }
  for (const auto& arg : e.args)
    if (needs_runtime_value(arg)) return true;
  return false;
}
bool Lowering::runtime_int_value(const mir::Expr& e) const {
  if (!mir::is_unsized(e, mir::UnsizedLeaf::Int) || e.unsized.depth != 0)
    return false;
  if (e.kind == mir::Expr::Var) {
    auto it = scope.find(e.name);
    return it != scope.end() && !it->second.si.param_free;
  }
  if (e.kind == mir::Expr::Indexed && !e.args.empty() &&
      e.args[0].kind == mir::Expr::Var) {
    auto it = scope.find(e.args[0].name);
    return it != scope.end() && !it->second.si.param_free;
  }
  return false;
}
Lowering::Val Lowering::lower_runtime_int_sum(const mir::Expr& e,
                                              CallArguments& actuals) {
  if (!in_write_array)
    fail("runtime integer sum is supported only in generated quantities",
         e.raw);
  if (!is_int_sum_surface(e, bounded_output))
    fail(
        "runtime integer sum needs one one-dimensional int-array argument "
        "and a scalar int result",
        e.raw);

  actuals.require_arity(1);
  Val a = actuals.at(0).value();
  if (!is_array(a.si))
    fail("runtime integer sum argument is not an array", e.raw);
  const ArrayShape& shape = array_shape(a.si);
  const int64_t len = g.slots[a.slot].len;
  if (shape.leaf != ViewKind::Flat || shape.dims.size() != 1)
    fail("runtime integer sum needs a one-dimensional int array", e.raw);
  if (len <= 0) fail("runtime integer sum needs a nonempty int array", e.raw);
  if (a.si.param_free && !bounded_output)
    fail("runtime integer sum needs a runtime-produced int array", e.raw);

  const auto initialized = int_initialized_prefix.find(a.slot);
  const bool logical_fill = bounded_output && has_runtime_shape(a) &&
                            initialized != int_initialized_prefix.end() &&
                            initialized->second == -1;
  if (!logical_fill && (initialized == int_initialized_prefix.end() ||
                        initialized->second != len))
    fail("runtime integer sum array is not definitely initialized", e.raw);
  const auto known = int_ranges.find(a.slot);
  if (known == int_ranges.end())
    fail("runtime integer sum has unproved integral slot values", e.raw);
  const IntRange range = known->second;
  const uint64_t n = static_cast<uint64_t>(len);
  if (range.lo < 0) {
    const uint64_t magnitude =
        static_cast<uint64_t>(-static_cast<int64_t>(range.lo));
    const uint64_t capacity = static_cast<uint64_t>(
        -static_cast<int64_t>(std::numeric_limits<int32_t>::min()));
    if (n > capacity / magnitude)
      fail("runtime integer sum may overflow int32 in a partial sum", e.raw);
  }
  if (range.hi > 0 &&
      n > static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) /
              static_cast<uint64_t>(range.hi))
    fail("runtime integer sum may overflow int32 in a partial sum", e.raw);

  Val result = with_layout(
      emit_value(OP_SUM_VEC, {a}, 1,
                 view_of(mir::UnsizedView{0, mir::UnsizedLeaf::Int})),
      ExpressionLayout::scalar());
  result.autodiff = false;
  // A range is only a static proof. The elements or logical extent may be
  // runtime-produced; do not let compile-time geometry/control consume the
  // result through Val metadata.
  result.si.param_free = false;
  const int64_t lo = static_cast<int64_t>(range.lo) * len;
  const int64_t hi = static_cast<int64_t>(range.hi) * len;
  set_int_range(result, has_runtime_shape(a) ? std::min<int64_t>(0, lo) : lo,
                has_runtime_shape(a) ? std::max<int64_t>(0, hi) : hi);
  return result;
}
Lowering::Val Lowering::checked_binding(const Val& v, int64_t len,
                                        const SlotInfo& expected,
                                        const std::string& name,
                                        const std::string& raw) {
  validate_view(v.si, g.slots[v.slot].len, "binding ", name);
  validate_view(expected, len, "declaration ", name);
  if (g.slots[v.slot].len == len &&
      same_view(v.si, g.slots[v.slot].len, expected, len))
    return v;
  const std::optional<std::string> error =
      assign_size_error(v, len, expected, name);
  if (!error) {
    require_binding(v, len, expected, name, raw);
    fail("assignment logical view mismatch for " + name, raw);
  }
  emit_error(MessageError::InvalidArgument, *error);
  SlotInfo si = expected;
  si.param_free = false;
  Val placeholder{add_slot(len, false), v.autodiff, si, owning_layout(si)};
  out.fills.emplace_back(
      placeholder.slot,
      std::vector<double>(len, std::numeric_limits<double>::quiet_NaN()));
  return placeholder;
}
// stan::model::assign checks no size of a destination with no elements
// beyond its nonzero outer extents, and the destination then holds the
// value as it is.
bool Lowering::takes_value_shape(const Val& v, const SlotInfo& expected,
                                 const std::string& name) {
  validate_view(v.si, g.slots[v.slot].len, "binding ", name);
  validate_view(expected, 0, "declaration ", name);
  return !assign_size_error(v, 0, expected, name);
}
// stan::model::assign's size check, which throws at every evaluation that
// reaches the assignment.
std::optional<std::string> Lowering::assign_size_error(
    const Val& v, int64_t len, const SlotInfo& expected,
    const std::string& name) {
  const auto dims = [&](const SlotInfo& si, int64_t n) {
    if (is_array(si)) return array_shape(si).dims;
    if (is_matrix(si)) return std::vector<int64_t>{si.rows, si.cols};
    if (si.kind == ViewKind::Flat) return std::vector<int64_t>{};
    return std::vector<int64_t>{n};
  };
  const ViewKind kind =
      is_array(expected) ? array_shape(expected).leaf : expected.kind;
  const AssignLeaf leaf = kind == ViewKind::Matrix      ? AssignLeaf::Matrix
                          : kind == ViewKind::Vector    ? AssignLeaf::Vector
                          : kind == ViewKind::RowVector ? AssignLeaf::RowVector
                                                        : AssignLeaf::Scalar;
  const std::vector<int64_t> dst = dims(expected, len);
  const std::string message =
      assign_size_mismatch(name, leaf, dst.size() - leaf_rank(kind), dst,
                           dims(v.si, g.slots[v.slot].len));
  if (message.empty()) return std::nullopt;
  return message;
}
void Lowering::emit_error(MessageError error, const std::string& message) {
  auto spec = std::make_shared<MessageSpec>();
  spec->chunks = {message};
  spec->error = error;
  Op op;
  op.opcode = OP_REJECT;
  op.n_in = 0;
  op.out = add_slot(1, false);
  op.udata = spec.get();
  g.udata_pool.push_back(std::move(spec));
  g.ops.push_back(op);
}
void Lowering::assign_plain(const mir::Stmt& s) {
  const Val rhs = assign_value(s.lhs, lower_expr(s.rhs), s.raw);
  sync_data_local(s.lhs, s.rhs, rhs);
}
Lowering::Val Lowering::assign_value(const std::string& lhs, Val rhs,
                                     const std::string& raw) {
  empty_status_slots.erase(lhs);
  auto old = scope.find(lhs);
  if (old != scope.end()) {
    const int64_t len = g.slots[old->second.slot].len;
    if (len == 0 && g.slots[rhs.slot].len == 0 &&
        takes_value_shape(rhs, old->second.si, lhs)) {
      rhs.autodiff = old->second.autodiff;
    } else {
      rhs = checked_binding(rhs, len, old->second.si, lhs, raw);
      const bool param_free = rhs.si.param_free;
      rhs.autodiff = old->second.autodiff;
      rhs.si = old->second.si;
      rhs.si.param_free = param_free;
    }
  } else {
    auto dl = decls.find(lhs);
    if (dl != decls.end()) {
      if (dl->second.deferred_shape) {
        dl->second.len = g.slots[rhs.slot].len;
        dl->second.si = rhs.si;
        dl->second.deferred_shape = false;
      } else if (dl->second.len == 0 &&
                 takes_value_shape(rhs, dl->second.si, lhs)) {
        // Slots do not resize, so the first whole-variable assignment
        // defines the shape instead.
        dl->second.len = g.slots[rhs.slot].len;
        dl->second.si = rhs.si;
      } else {
        SlotInfo expected = dl->second.si;
        rhs = checked_binding(rhs, dl->second.len, expected, lhs, raw);
        const bool pf = rhs.si.param_free;
        rhs.si = expected;
        rhs.si.param_free = pf;
      }
      rhs.autodiff = dl->second.autodiff;
    }
  }
  rhs.layout = owning_layout(rhs.si);
  scope[lhs] = rhs;
  return rhs;
}
// The statements that hold no child statements, so none of them can leave a
// loop or a function.
void Lowering::lower_simple_stmt(const mir::Stmt& s) {
  switch (s.kind) {
    case mir::Stmt::Decl:
      // --O1 reuses one symbol id for block-local declarations at the same
      // source position. A preceding scalar-int declaration may therefore
      // leave a folded binding under the id subsequently assigned to an
      // array or real container. The fresh declaration shadows every
      // representation of that old scalar before its initializer is read.
      if (s.decl_type.base != "SInt") {
        int_env.erase(s.decl_id);
        int_locals.erase(s.decl_id);
      }
      if (s.read_transform) {
        lower_read_param(s);
      } else if (s.decl_type.base == "SInt") {
        if (s.has_init && in_write_array && runtime_int_binding(s.init)) {
          bind_runtime_int(s.decl_id, s.init, s.raw);
          return;
        }
        // A fresh scalar-int declaration shadows every representation of
        // an earlier declaration with the same optimized MIR id.  In
        // particular, a preceding runtime sum may have installed a graph
        // value in scope/decls; leaving it there would make a later Var
        // read win over the compile-time literal installed below.
        scope.erase(s.decl_id);
        decls.erase(s.decl_id);
        td_erase(s.decl_id);
        int_env.erase(s.decl_id);
        int_locals.erase(s.decl_id);
        // Only compile-time integers belong in int_env. MIR's DataOnly
        // AD level alone does not make a parameter-selected integer known.
        int_locals.insert(s.decl_id);
        // eval_int, not the interpreter directly: the initializer may be
        // a shape query on a slot-bound value (rows(lscale) inside an
        // inlined function), which only eval_int can answer.
        if (s.has_init) {
          if (auto value = static_int(s.init))
            int_env[s.decl_id] = *value;
          else
            bind_runtime_int(s.decl_id, s.init, s.raw);
        } else {
          // Stan initializes scalar integers to the same INT_MIN sentinel
          // as integer containers. Keep a fresh binding after shadowing so
          // reading or emitting an unwritten local cannot revive an old value.
          int_env[s.decl_id] = std::numeric_limits<int>::min();
        }
      } else if (s.decl_type.base.empty() &&
                 s.decl_type.unsized.leaf != mir::UnsizedLeaf::Unknown) {
        // O1 introduces unsized container temporaries for expressions such
        // as a for-loop sequence built with append_array. C++ assignment
        // gives these locals the RHS shape, so delay allocating or checking
        // their view until the first whole-variable assignment does likewise.
        scope.erase(s.decl_id);
        DeclView sh;
        sh.autodiff = s.decl_type.unsized.leaf != mir::UnsizedLeaf::Int &&
                      !s.decl_data_only && scalar_autodiff();
        sh.int_array = s.decl_type.unsized.leaf == mir::UnsizedLeaf::Int;
        sh.deferred_shape = true;
        if (s.has_init) {
          Val v = lower_expr(s.init);
          sh.len = g.slots[v.slot].len;
          sh.si = v.si;
          sh.deferred_shape = false;
          v.autodiff = sh.autodiff;
          v.layout = owning_layout(v.si);
          scope[s.decl_id] = v;
          sync_data_local(s.decl_id, s.init, v);
        } else {
          td_erase(s.decl_id);
        }
        decls[s.decl_id] = sh;
      } else {
        // A redeclaration shadows whatever the name held: a local declared
        // in a loop body gets one symbol on every iteration, and its size
        // can differ per iteration. The stale binding must not constrain
        // the fresh variable's width.
        scope.erase(s.decl_id);
        DeclView sh;
        sh.len = sized_len(s.decl_type, nullptr, nullptr, s.decl_id);
        sh.autodiff = !s.decl_data_only && scalar_autodiff();
        sh.si = view_of(s.decl_type);
        // CmdStan fills every uninitialized integer container with the
        // INT_MIN sentinel.  Runtime-sum provenance remains deliberately
        // one-dimensional, but the value-level initialization contract is
        // independent of rank.
        sh.int_array =
            s.decl_type.base == "SArray" && s.decl_type.elem_base == "SInt";
        if (s.has_init) {
          Val v = lower_expr(s.init);
          if (sh.len == 0 && takes_value_shape(v, sh.si, s.decl_id)) {
            sh.len = g.slots[v.slot].len;
            sh.si = v.si;
          } else {
            v = checked_binding(v, sh.len, view_of(s.decl_type), s.decl_id,
                                s.raw);
            v.si = view_of(s.decl_type, v.si.param_free);
          }
          v.autodiff = sh.autodiff;
          v.layout = owning_layout(v.si);
          scope[s.decl_id] = v;
        }
        decls[s.decl_id] = sh;
        if (s.has_init)
          sync_data_local(s.decl_id, s.init, scope.at(s.decl_id));
        else
          td_erase(s.decl_id);
      }
      return;
    case mir::Stmt::Assignment: {
      if (s.lhs_idx.empty() && int_locals.count(s.lhs)) {
        if (in_write_array && runtime_int_binding(s.rhs)) {
          bind_runtime_int(s.lhs, s.rhs, s.raw);
          return;
        }
        if (auto value = static_int(s.rhs))
          int_env[s.lhs] = *value;
        else
          bind_runtime_int(s.lhs, s.rhs, s.raw);
        return;
      }
      if (!s.lhs_idx.empty()) {
        require_assigned(s.lhs);
        const auto bound = scope.find(s.lhs);
        const auto declared = decls.find(s.lhs);
        if (bound == scope.end() && declared == decls.end())
          fail("indexed assignment to undeclared " + s.lhs);
        const bool runtime = std::any_of(
            s.lhs_idx.begin(), s.lhs_idx.end(),
            [&](const mir::Expr& ix) { return runtime_selector(ix); });
        const bool whole = std::all_of(
            s.lhs_idx.begin(), s.lhs_idx.end(),
            [](const mir::Expr& ix) { return ix.kind == mir::Expr::IndexAll; });
        if (whole && bound == scope.end() && declared->second.len == 0) {
          assign_plain(s);
          return;
        }
        BuiltinIndexMap map;
        bool empty_selection = false;
        bool element_of_array = false;
        SlotInfo expected_view;
        if (!runtime) {
          const SlotInfo& lhs_si =
              bound != scope.end() ? bound->second.si : declared->second.si;
          const int64_t lhs_len = bound != scope.end()
                                      ? g.slots[bound->second.slot].len
                                      : declared->second.len;
          const size_t rank =
              is_array(lhs_si)    ? array_shape(lhs_si).dims.size()
              : is_matrix(lhs_si) ? 2
              : lhs_si.kind == ViewKind::Flat && lhs_si.shape == 0 ? 0
                                                                   : 1;
          const bool all_single =
              s.lhs_idx.size() <= rank &&
              std::all_of(s.lhs_idx.begin(), s.lhs_idx.end(),
                          [](const mir::Expr& ix) {
                            return ix.kind == mir::Expr::IndexSingle;
                          });
          if (whole) {
            map.count = lhs_len;
          } else if (all_single) {
            if (is_array(lhs_si)) {
              element_of_array = true;
              const ArrayShape& shape = array_shape(lhs_si);
              const size_t n_lhs_idx = s.lhs_idx.size();
              int64_t ix_stack[8];
              std::vector<int64_t> ix_heap;
              int64_t* ix = ix_stack;
              if (n_lhs_idx > 8) {
                ix_heap.resize(n_lhs_idx);
                ix = ix_heap.data();
              }
              for (size_t d = 0; d < n_lhs_idx; ++d) {
                const int64_t i = eval_int(s.lhs_idx[d].args[0]);
                check_uni_index(i, shape.dims[d], "array[uni,...] assign",
                                s.raw);
                ix[d] = i - 1;
              }
              const Addr a = flat_addr(
                  shape.dims, shape.leaf == ViewKind::Matrix, ix, n_lhs_idx);
              map.offset = a.off;
              map.stride = a.stride;
              map.count = a.len;
              expected_view = indexed_view(lhs_si, s.lhs_idx.size(), map.count,
                                           s.rhs.unsized);
            } else if (is_matrix(lhs_si)) {
              const int64_t i = eval_int(s.lhs_idx[0].args[0]);
              check_uni_index(i, lhs_si.rows,
                              s.lhs_idx.size() == 2
                                  ? "matrix[uni,uni] assign row"
                                  : "matrix[uni] assign row",
                              s.raw);
              if (s.lhs_idx.size() == 2) {
                const int64_t j = eval_int(s.lhs_idx[1].args[0]);
                check_uni_index(j, lhs_si.cols, "matrix[uni,uni] assign column",
                                s.raw);
                map.offset = (j - 1) * lhs_si.rows + (i - 1);
                map.count = 1;
                expected_view =
                    view_of(mir::UnsizedView{0, mir::UnsizedLeaf::Real});
              } else {
                map.offset = i - 1;
                map.stride = lhs_si.rows;
                map.count = lhs_si.cols;
                expected_view =
                    view_of(mir::UnsizedView{0, mir::UnsizedLeaf::RowVector});
                expected_view.param_free = lhs_si.param_free;
              }
            } else {
              const int64_t i = eval_int(s.lhs_idx[0].args[0]);
              check_uni_index(i, lhs_len, "vector[uni] assign", s.raw);
              map.offset = i - 1;
              map.count = 1;
              expected_view =
                  view_of(mir::UnsizedView{0, mir::UnsizedLeaf::Real});
            }
            map.kind = map.stride != 1 && map.count != 1
                           ? BuiltinSliceMap::Kind::Strided
                           : BuiltinSliceMap::Kind::Contiguous;
          } else {
            const BuiltinArgumentShape shape =
                view_argument_shape(lhs_si, lhs_len, BuiltinArgumentKind::Real);
            if (s.lhs_idx.size() > shape.dimensions.size())
              fail("unsupported indexed assignment: too many indexes for " +
                       s.lhs,
                   s.raw);
            std::vector<std::vector<int64_t>> selected;
            std::vector<bool> drops;
            selected.reserve(s.lhs_idx.size());
            drops.reserve(s.lhs_idx.size());
            for (size_t d = 0; d < s.lhs_idx.size(); ++d) {
              selected.push_back(index_positions(
                  s.lhs_idx[d], shape.dimensions[d],
                  selector_site(
                      d, shape.array_depth,
                      function_leaf(shape) == FunctionContainerKind::Matrix),
                  "assignment index", s.raw, true));
              drops.push_back(s.lhs_idx[d].kind == mir::Expr::IndexSingle);
            }
            try {
              map = builtin_index_map(shape, selected, drops,
                                      SliceStorageOrder::OuterMajor);
            } catch (const std::invalid_argument& error) {
              fail(std::string("unsupported indexed assignment: ") +
                       error.what(),
                   s.raw);
            }
            if (mir::language_scalar(s.rhs)) {
              expected_view = view_of(s.rhs.unsized);
            } else if (mir::is_unsized(s.rhs, mir::UnsizedLeaf::Vector) ||
                       mir::is_unsized(s.rhs, mir::UnsizedLeaf::RowVector)) {
              expected_view = view_of(s.rhs.unsized);
              expected_view.param_free = lhs_si.param_free;
            } else if (mir::is_unsized(s.rhs, mir::UnsizedLeaf::Matrix)) {
              if (map.dimensions.size() != 2)
                fail("unsupported indexed assignment: matrix shape", s.raw);
              expected_view = matrix_view(map.dimensions[0], map.dimensions[1],
                                          lhs_si.param_free);
            } else {
              const ViewKind leaf =
                  s.rhs.unsized.leaf == mir::UnsizedLeaf::Matrix
                      ? ViewKind::Matrix
                  : s.rhs.unsized.leaf == mir::UnsizedLeaf::Vector
                      ? ViewKind::Vector
                  : s.rhs.unsized.leaf == mir::UnsizedLeaf::RowVector
                      ? ViewKind::RowVector
                      : ViewKind::Flat;
              expected_view =
                  array_view(map.dimensions, leaf, lhs_si.param_free);
            }
          }
          empty_selection = map.count == 0;
        }
        Val prev_v{-1, false, {}};
        if (bound != scope.end()) {
          prev_v = bound->second;
        } else {
          SlotInfo si = declared->second.si;
          si.param_free = true;
          prev_v = Val{add_slot(declared->second.len, false),
                       declared->second.autodiff, si, owning_layout(si)};
          const double initial =
              declared->second.int_array
                  ? static_cast<double>(std::numeric_limits<int>::min())
                  : std::numeric_limits<double>::quiet_NaN();
          out.fills.emplace_back(
              prev_v.slot, std::vector<double>(declared->second.len, initial));
          if (declared->second.int_array) set_uninitialized_int_array(prev_v);
          observe_fill(prev_v, declared->second.int_array, initial,
                       declared->second.len);
        }
        Val rhs_v = lower_expr(s.rhs);
        if (runtime) {
          Val nv = region_index(prev_v, s.lhs_idx, s.rhs.unsized, &rhs_v);
          nv.autodiff = prev_v.autodiff;
          scope[s.lhs] = nv;
          sync_indexed_data_local(s.lhs, nv);
          return;
        }
        const int prev = prev_v.slot;
        if (whole)
          require_binding(rhs_v, g.slots[prev].len, prev_v.si, s.lhs, s.raw);
        else if (element_of_array)
          rhs_v =
              checked_binding(rhs_v, map.count, expected_view, s.lhs, s.raw);
        else
          require_binding(rhs_v, map.count, expected_view, s.lhs, s.raw);
        if (empty_selection) {
          extra_roots.push_back(rhs_v.slot);
          scope[s.lhs] = prev_v;
          sync_indexed_data_local(s.lhs, prev_v);
          return;
        }
        observe_indexed_rhs(s.rhs, rhs_v);
        const SlotInfo out_si = prev_v.si;
        std::vector<int64_t> descending;
        const std::vector<int64_t>* cells = &map.gather;
        if (map.kind == BuiltinSliceMap::Kind::Strided && map.stride <= 0) {
          for (int64_t k = 0; k < map.count; ++k)
            descending.push_back(map.offset + k * map.stride);
          cells = &descending;
        }
        Val nv = prev_v;
        if (!cells->empty()) {
          // Each element of a known right-hand side is known too, so the
          // written container stays known.
          const DataMap::Entry* known = observation(rhs_v);
          const auto known_at =
              known ? observed_positions(rhs_v) : std::nullopt;
          for (int64_t k = 0; k < map.count; ++k) {
            const int cell =
                checked_immediate((*cells)[(size_t)k], "assignment cell");
            const Val el = emit_value(
                OP_INDEX, {rhs_v}, 1,
                view_of(mir::UnsizedView{0, mir::UnsizedLeaf::Real}), {(int)k});
            if (known_at) {
              const size_t from = (size_t)(*known_at)[(size_t)k];
              DataMap::Entry one;
              one.r = {known->r.at(from)};
              if (known->is_int && !known->i.empty()) {
                one.is_int = true;
                one.i = {known->i.at(from)};
              }
              observe(el, std::move(one));
            }
            const Val next = emit_value(OP_SET_INDEX, {nv, el},
                                        g.slots[prev].len, out_si, {cell});
            propagate_int_update(next, nv, el, (*cells)[(size_t)k], 1);
            nv = next;
          }
        } else if (map.kind == BuiltinSliceMap::Kind::Contiguous) {
          nv = emit_value(map.count == 1 ? OP_SET_INDEX : OP_SET_SLICE,
                          {prev_v, rhs_v}, g.slots[prev].len, out_si,
                          {checked_immediate(map.offset, "assignment offset")});
          propagate_int_update(nv, prev_v, rhs_v, map.offset, 1);
        } else if (map.kind == BuiltinSliceMap::Kind::Strided) {
          nv = emit_value(OP_SET_SLICE_STRIDED, {prev_v, rhs_v},
                          g.slots[prev].len, out_si,
                          {checked_immediate(map.offset, "assignment offset"),
                           checked_immediate(map.stride, "assignment stride")});
          propagate_int_update(nv, prev_v, rhs_v, map.offset, map.stride);
        } else {
          fail("unsupported indexed assignment for " + s.lhs, s.raw);
        }
        nv = with_layout(nv, owning_layout(out_si));
        scope[s.lhs] = nv;
        sync_indexed_data_local(s.lhs, nv);
        return;
      }
      assign_plain(s);
      return;
    }
    case mir::Stmt::TargetPE: {
      // CmdStan's write_array runs with jacobian__ = false.
      if (in_write_array && s.jacobian) return;
      // Stan defines `target += e` for a container `e` as adding `sum(e)`
      // -- CmdStan's `lp_accum__.add(e)` reduces the whole container. A
      // target term is consumed as a scalar, so the reduction has to
      // happen here; pushing the container's slot would silently
      // contribute element zero alone.
      Val t = lower_expr(s.target);
      if (g.slots[t.slot].len != 1) t = emit_value(OP_SUM_VEC, {t}, 1);
      push_target_term(t.slot);
      return;
    }
    case mir::Stmt::Skip:
      return;
    case mir::Stmt::NRFunApp:
      if (mir::internal_name(s) == "FnCheck") {
        // prepare_data checks already ran in bind_data. Any check reaching
        // this lowering belongs to log_prob/write_array and must retain its
        // per-evaluation position, even when its value is parameter-free.
        if (!s.check_transform) fail("malformed FnCheck", s.raw);
        if (mir::is_structured_check(s.check_transform->kind)) {
          if (!s.check_transform->args.empty() || s.fn_args.size() != 1)
            fail("malformed structured FnCheck", s.raw);
          const Val value = lower_expr(s.fn_args[0]);
          const int64_t value_len = g.slots[value.slot].len;
          validate_view(value.si, value_len, "structured FnCheck value");

          auto spec = std::make_shared<StructuredCheckSpec>();
          spec->kind = s.check_transform->kind;
          spec->name =
              s.check_var_name.empty() ? s.fn_args[0].name : s.check_var_name;
          if (is_array(value.si)) {
            const ArrayShape& shape = array_shape(value.si);
            spec->dims = shape.dims;
            if (shape.leaf == ViewKind::Vector)
              spec->leaf = StructuredLeaf::Vector;
            else if (shape.leaf == ViewKind::Matrix)
              spec->leaf = StructuredLeaf::Matrix;
            else
              fail("structured FnCheck requires vector or matrix leaves",
                   s.raw);
          } else if (is_vector(value.si)) {
            spec->dims = {value_len};
            spec->leaf = StructuredLeaf::Vector;
          } else if (is_matrix(value.si)) {
            spec->dims = {value.si.rows, value.si.cols};
            spec->leaf = StructuredLeaf::Matrix;
          } else {
            fail("structured FnCheck requires a vector or matrix", s.raw);
          }

          const size_t leaf_rank = spec->leaf == StructuredLeaf::Matrix ? 2 : 1;
          const mir::UnsizedLeaf expr_leaf = s.fn_args[0].unsized.leaf;
          if (s.fn_args[0].unsized.depth != spec->dims.size() - leaf_rank ||
              (spec->leaf == StructuredLeaf::Vector &&
               expr_leaf != mir::UnsizedLeaf::Vector) ||
              (spec->leaf == StructuredLeaf::Matrix &&
               expr_leaf != mir::UnsizedLeaf::Matrix))
            fail("structured FnCheck type does not match its value", s.raw);
          const bool matrix_only = mir::is_matrix_only_check(spec->kind);
          const bool vector_only =
              spec->kind != mir::Transform::SumToZero && !matrix_only;
          if ((matrix_only && spec->leaf != StructuredLeaf::Matrix) ||
              (vector_only && spec->leaf != StructuredLeaf::Vector))
            fail("structured FnCheck transform and leaf disagree", s.raw);

          (void)emit_value(OP_CHECK_STRUCTURED, {value}, 1);
          g.ops.back().udata = spec.get();
          g.udata_pool.push_back(std::move(spec));
          return;
        }
        if (s.check_transform->args.size() != 1 || s.fn_args.size() != 2)
          fail("malformed FnCheck", s.raw);
        const uint16_t opcode =
            s.check_transform->kind == mir::Transform::Lower   ? OP_CHECK_LOWER
            : s.check_transform->kind == mir::Transform::Upper ? OP_CHECK_UPPER
                                                               : 0;
        if (opcode == 0)
          fail("this constraint check is not supported yet", s.raw);

        const Val value = lower_expr(s.fn_args[0]);
        const Val bound = lower_expr(s.fn_args[1]);
        const int64_t value_len = g.slots[value.slot].len;
        const int64_t bound_len = g.slots[bound.slot].len;
        validate_view(value.si, value_len, "FnCheck value");
        validate_view(bound.si, bound_len, "FnCheck bound");
        const bool bound_is_scalar = is_scalar(bound);
        const bool shapes_match =
            is_scalar(value)
                ? bound_is_scalar
                : (bound_is_scalar ||
                   same_view(value.si, value_len, bound.si, bound_len));

        auto spec = std::make_shared<BoundCheckSpec>();
        spec->name =
            s.check_var_name.empty() ? s.fn_args[0].name : s.check_var_name;
        spec->bound_is_scalar = bound_is_scalar;
        spec->shapes_match = shapes_match;
        spec->geometry = check_geometry(value.si, value_len);
        (void)emit_value(opcode, {value, bound}, 1);
        g.ops.back().udata = spec.get();
        g.udata_pool.push_back(std::move(spec));
        return;
      }
      if (mir::internal_name(s) == "FnValidateSize") {
        if (s.fn_args.size() != 3 || s.fn_args[0].kind != mir::Expr::LitStr ||
            s.fn_args[1].kind != mir::Expr::LitStr)
          fail("malformed FnValidateSize", s.raw);
        long extent;
        try {
          extent = eval_int(s.fn_args[2]);
        } catch (const CompileError&) {
          return;
        }
        if (extent < 0)
          fail(
              "Found negative dimension size in variable declaration; "
              "variable=" +
                  s.fn_args[0].lit_s +
                  "; dimension size expression=" + s.fn_args[1].lit_s +
                  "; expression value=" + std::to_string(extent),
              s.raw);
        return;
      }
      if (mir::library_name(s) == "check_matching_dims") {
        if (s.fn_args.size() != 5 || s.fn_args[0].kind != mir::Expr::LitStr ||
            s.fn_args[1].kind != mir::Expr::LitStr ||
            s.fn_args[3].kind != mir::Expr::LitStr)
          fail("malformed check_matching_dims", s.raw);
        const Val value = lower_expr(s.fn_args[2]);
        const Val bound = lower_expr(s.fn_args[4]);
        const int64_t value_len = g.slots[value.slot].len;
        const int64_t bound_len = g.slots[bound.slot].len;
        validate_view(value.si, value_len, "check_matching_dims value");
        validate_view(bound.si, bound_len, "check_matching_dims bound");
        auto spec = std::make_shared<BoundCheckSpec>();
        spec->name = s.fn_args[1].lit_s;
        spec->shapes_match =
            same_view(value.si, value_len, bound.si, bound_len);
        (void)emit_value(OP_CHECK_MATCHING_DIMS, {value, bound}, 1);
        g.ops.back().udata = spec.get();
        g.udata_pool.push_back(std::move(spec));
        return;
      }
      // Deliberately not a `check_*` prefix match: a value check like
      // check_positive_finite rejects a draw at runtime, and skipping one
      // would silently accept points CmdStan refuses.
      // reject() and print(): the message is a mix of string literals
      // and expressions, so the literals become the op's chunk list and
      // the expressions become its inputs. reject throws
      // std::domain_error at forward time, which is the same exception
      // from the same place CmdStan's generated code throws it, so the
      // sampler counts it as a rejected proposal rather than a failure.
      if (const auto action = message_action(mir::internal_name(s))) {
        auto spec = std::make_shared<MessageSpec>();
        std::vector<int> ins;
        std::vector<MessageShape> shapes;
        *spec = lower_message_arguments(
            s.fn_args, s.print_layout, [&](const mir::Expr& argument) {
              // Op::in holds six. Keep that backend capacity check here;
              // parsing and semantic dispatch remain shared.
              if (ins.size() >= 6)
                fail(std::string(*action == MessageAction::Print ? "print"
                                                                 : "reject") +
                         " with more than 6 printed values",
                     s.raw);
              const Val v = lower_expr(argument);
              ins.push_back(v.slot);
              shapes.push_back(message_shape(argument, v));
            });
        spec->error = message_error(*action);
        spec->shapes = std::move(shapes);
        Op op;
        op.opcode = *action == MessageAction::Print ? OP_PRINT : OP_REJECT;
        op.n_in = (int)ins.size();
        for (size_t k = 0; k < ins.size(); ++k) op.in[k] = ins[k];
        // The output is a dead scalar: every op writes somewhere, and
        // nothing reads this one.
        op.out = add_slot(1, false);
        op.udata = spec.get();
        g.udata_pool.push_back(spec);
        g.ops.push_back(op);
        return;
      }
      if (mir::internal_name(s) == "FnWriteParam") {
        // One CSV column, at the point the emission happens: this is what
        // fixes the column order to CmdStan's. Arrays of containers are
        // emitted one element at a time -- `array[K] simplex[K] theta`
        // arrives as K writes of `theta[k]` -- and CmdStan names those
        // columns outer-index-first, theta.1.1 .. theta.1.K, theta.2.1 ...
        // so the index path becomes part of the column name.
        if (s.fn_args.size() != 1) fail("FnWriteParam arity", s.raw);
        std::vector<long> ixs;
        const mir::Expr* base = &s.fn_args[0];
        while (base->kind == mir::Expr::Indexed) {
          for (size_t k = base->args.size(); k-- > 1;) {
            if (base->args[k].kind != mir::Expr::IndexSingle)
              fail("FnWriteParam under a non-scalar index", s.raw);
            ixs.push_back(eval_int(base->args[k].args[0]));
          }
          base = &base->args[0];
        }
        const Val v = lower_expr(s.fn_args[0]);
        const mir::detail::TupleLeaf* leaf = tuple_leaf(*base);
        const mir::OutputVar* owner = output_cursor.take(
            leaf                           ? leaf->base
            : base->kind == mir::Expr::Var ? base->name
                                           : std::string(),
            mir::detail::leaf_index(tuples, leaf), g.slots[v.slot].len,
            [&](const mir::OutputVar& var) {
              if (mir::detail::is_tuple(var.type))
                return mir::detail::output_parts(
                    tuples, var,
                    [&](const mir::Expr& d) { return eval_int(d); });
              return std::vector<int64_t>{
                  sized_len(var.type, nullptr, nullptr, var.name)};
            });
        if (owner == nullptr)
          fail("FnWriteParam matches no output variable", s.raw);
        leaf = mir::detail::output_leaf(tuples, *owner, leaf,
                                        output_cursor.part());
        if (!leaf && mir::detail::is_tuple(owner->type))
          fail("cannot name a write of part of tuple " + owner->name, s.raw);
        if (owner->block != mir::OutputVar::Block::Parameters && !n_tp_start)
          n_tp_start = out.views.size();
        if (owner->block == mir::OutputVar::Block::GeneratedQuantities &&
            !n_gq_start)
          n_gq_start = out.views.size();
        auto named = mir::detail::output_name(
            owner->name, leaf, std::vector<int64_t>(ixs.rbegin(), ixs.rend()));
        if (!named) fail("FnWriteParam of a whole array of tuples", s.raw);
        // stanc peels the array dimensions, so what is left here is a
        // scalar, a vector/row_vector, or a matrix -- and its type decides
        // how CmdStan indexes the columns.
        using Naming = CompiledModel::ParamView::Naming;
        const mir::Expr& t = s.fn_args[0];
        CompiledModel::ParamView pv{std::move(named->name), v.slot,
                                    g.slots[v.slot].len};
        pv.variable = std::move(named->variable);
        pv.index = std::move(named->index);
        const std::string& name = pv.name;
        if (mir::language_scalar(t) ||
            mir::is_unsized(t, mir::UnsizedLeaf::Complex)) {
          pv.naming = Naming::Scalar;
        } else if (mir::is_unsized(t, mir::UnsizedLeaf::Matrix)) {
          if (!is_matrix(v.si))
            fail("FnWriteParam of a matrix with unknown shape: " + name, s.raw);
          pv.rows = v.si.rows;
          pv.naming = Naming::Matrix;
        } else {
          pv.naming = Naming::Container;
        }
        out.views.push_back(pv);
        return;
      }
      if (const auto call = mir::user_defined_statement_call(s)) {
        (void)lower_call_udf(*call);
        return;
      }
      fail("this kind of statement is not supported yet", s.raw);
    case mir::Stmt::MultiAssign:
      lower_multi_assign(s);
      return;
    default:
      fail("unsupported statement", s.raw);
  }
}
std::vector<Lowering::Val> Lowering::lower_library_results(const mir::Stmt& s,
                                                           bool folded) {
  std::vector<Val> values;
  if (folded) {
    // The arguments are data: each result is the value preparation computed.
    for (const mir::Expr& target : s.fn_args) {
      mir::Expr read = target;
      read.data_only = true;
      const std::optional<Val> value = fold_const(read);
      if (!value) fail(s.rhs.name + " did not fold at preparation", s.raw);
      values.push_back(*value);
    }
    return values;
  }
  if (s.rhs.name == "csr_extract")
    fail(s.rhs.name +
             ": the number of nonzero entries depends on the values, so the "
             "matrix must be data",
         s.raw);
  const BuiltinSpec* spec = shaped_builtin_spec(s.rhs.name, s.rhs.args.size(),
                                                BuiltinShapePolicy::MatrixOp);
  if (spec == nullptr)
    fail(s.rhs.name + ", which returns a tuple, is not supported yet", s.raw);
  CallArguments actuals(*this, s.rhs);
  BuiltinMatrixMap map;
  const Val packed = lower_matrix_op(s.rhs, actuals, *spec, &map);
  int64_t offset = 0;
  for (const BuiltinArgumentShape& part : map.parts) {
    SlotInfo si = part.container == FunctionContainerKind::Matrix
                      ? matrix_view(part.dimensions[0], part.dimensions[1])
                      : view_of(mir::UnsizedView{0, mir::UnsizedLeaf::Vector});
    si.param_free = packed.si.param_free;
    values.push_back(with_layout(
        emit_value(OP_SLICE, {packed}, part.storage_size, si,
                   {checked_immediate(offset, s.rhs.name + " result")}),
        owning_layout(si)));
    offset += part.storage_size;
  }
  return values;
}
void Lowering::lower_multi_assign(const mir::Stmt& s) {
  const bool library = s.rhs.fn_lib == mir::Expr::Lib::StanLib;
  if (!library && s.rhs.fn_lib != mir::Expr::Lib::UserDefined)
    fail(s.rhs.name + ", which returns a tuple, is not supported yet", s.raw);
  // A call without effects whose arguments are known at preparation folds
  // there too, so an integer result can size a later declaration.
  bool folded = false;
  if (!expr_effectful(s.rhs) &&
      std::all_of(s.rhs.args.begin(), s.rhs.args.end(),
                  [](const mir::Expr& arg) { return arg.data_only; })) {
    try {
      (void)td.exec(s);
      folded = true;
    } catch (const std::exception&) {
    }
  }
  std::vector<Val> values;
  if (library)
    values = lower_library_results(s, folded);
  else
    (void)lower_call_udf(s.rhs, {}, {}, &values);
  if (values.size() != s.fn_args.size())
    fail(s.rhs.name + " returned the wrong number of values", s.raw);
  for (size_t k = 0; k < values.size(); ++k) {
    const std::string& target = s.fn_args[k].name;
    const auto known = folded ? td.env().find(target) : td.env().end();
    if (int_locals.count(target) && known != td.env().end() &&
        known->second.is_int && known->second.i.size() == 1 &&
        known->second.dims.empty()) {
      int_env[target] = known->second.i[0];
      continue;
    }
    if (int_locals.count(target) && g.slots[values[k].slot].len == 1) {
      // An integer local now holds a value known only at run time.
      Val v = values[k];
      SlotInfo expected;
      expected.param_free = v.si.param_free;
      require_binding(v, 1, expected, target, s.raw);
      v.autodiff = false;
      v.si = expected;
      if (write_array_unregioned()) v.si.param_free = false;
      scope[target] = v;
      decls[target] = DeclView{1, false, expected};
      int_env.erase(target);
      int_locals.erase(target);
      td_erase(target);
      continue;
    }
    const Val bound = assign_value(target, std::move(values[k]), s.raw);
    if (!bound.si.param_free) {
      td_erase(target);
    } else if (const DataMap::Entry* en = observation(bound)) {
      td_assign(target, *en);
    } else if (known != td.env().end()) {
      DataMap::Entry value = known->second;
      td_assign(target, value);
      observe(bound, std::move(value));
    } else {
      td_erase(target);
    }
  }
}
Lowering::Flow Lowering::lower_stmt_impl(const mir::Stmt& s) {
  switch (s.kind) {
    case mir::Stmt::Block:
    case mir::Stmt::SList: {
      std::set<std::string> output_references;
      if (bounded_output_candidate(s, &output_references) &&
          try_lower_region(s, std::nullopt, &output_references))
        return Flow::Next;
      if (!write_array_known_static && in_write_array) {
        control_scan_steps = 0;
        call_scan_partial = false;
        ++scan_env_epoch;
        if (needs_runtime_control(s)) {
          std::set<std::string> mentioned;
          mir::collect_names(s, &mentioned);
          auto snapshot = wa_snapshot(mentioned);
          try {
            lower_runtime_ifelse(s);
            return Flow::Next;
          } catch (const CompileError&) {
          } catch (const std::logic_error&) {
          }
          wa_restore(snapshot);
        }
      }
      const bool outer_known_static = write_array_known_static;
      write_array_known_static = true;
      const ScopeExit leave{
          [&] { write_array_known_static = outer_known_static; }};
      return lower_stmts(s.body);
    }
    case mir::Stmt::For: {
      // Unrolled graphs and counted structured loops capture their upper
      // bound. Mutable or effectful bounds need the register loop's repeated
      // condition, including its final failed test.
      if (expr_effectful(s.lower) || !invariant_for_upper(s)) {
        lower_runtime_ifelse(s);
        return Flow::Next;
      }
      long lo = 0, hi = 0;
      try {
        lo = eval_int(s.lower);
        hi = eval_int(s.upper);
      } catch (const CompileError&) {
        if (!(needs_runtime_value(s.lower) || needs_runtime_value(s.upper)))
          throw;
        if (in_write_array) {
          lower_runtime_ifelse(s);
          return Flow::Next;
        }
        if (!try_lower_region(s)) lower_runtime_ifelse(s);
        return Flow::Next;
      }
      if (lo > hi) {
        int_env.erase(s.loopvar);
        return Flow::Next;
      }
      // Bound the control scan as well as graph emission in an isolated trial.
      if (bounded_specialization &&
          static_cast<long double>(hi) - lo + 1 >
              specialization_step_limit - specialization_steps)
        throw SpecializationRefused{};
      if (const auto flow = lower_wa_loop_or_region(s, hi - lo + 1))
        return *flow;
      // Both the pre-control target fold and the ordinary path ask the same
      // structural question.  A nonselected automatic candidate reaches
      // both sites, so retain the answer for this lowering encounter rather
      // than walking a potentially large body twice.
      std::optional<bool> repeatable_target;
      const auto has_repeatable_target = [&]() {
        if (!repeatable_target) repeatable_target = repeatable_target_body(s);
        return *repeatable_target;
      };
      const auto fold_repeatable_target = [&]() {
        const double old_scale = target_scale;
        target_scale *= static_cast<double>(hi) - static_cast<double>(lo) + 1;
        int_env[s.loopvar] = lo;
        const ScopeExit leave{[&] {
          target_scale = old_scale;
          int_env.erase(s.loopvar);
        }};
        return lower_stmts(s.body);
      };
      // Both cheap invariant folding and retained selection precede the
      // per-iteration control scan. Neither needs an expanded graph.
      if ((structured_policy == StructuredMode::Prefer ||
           structured_policy == StructuredMode::Force) &&
          lo != hi && has_repeatable_target())
        return fold_repeatable_target();
      // A loop that only counts into integer locals from values known now
      // (how many observations are zero, say) is evaluated here, emitting
      // nothing. Kept as a region its counters would exist only at run
      // time, and a later declaration sized by one could not be laid out.
      const bool bookkeeping = static_int_bookkeeping(s.body);
      if (bookkeeping && debug_env("STANLI_STRUCTURED_LOOP_DIAGNOSTICS") &&
          region_auto_profitable(s, std::pair<int64_t, int64_t>{lo, hi}))
        emit_diagnostic(
            "stanli_structured counting loop evaluated at compile "
            "time: " +
            std::to_string(hi - lo + 1) + " iterations");
      if (!bookkeeping && structured_outer_depth == 1 &&
          compact_loops.count(&s)) {
        // The program budget or the unroll ceiling sent this loop here. In
        // write_array the only compact form is OP_LOOP, which runs the
        // body's draws in the order the unrolled graph takes them.
        lowering_compact = true;
        const ScopeExit leave{[&] { lowering_compact = false; }};
        if (!in_write_array && lower_region_map(s, lo, hi)) return Flow::Next;
        if (in_write_array && structured_policy != StructuredMode::Off) {
          retaining_write_array_loop = true;
          const ScopeExit restore{[&] { retaining_write_array_loop = false; }};
          if (try_lower_region(s, std::pair<int64_t, int64_t>{lo, hi}))
            return Flow::Next;
        } else if (compact_op_loop &&
                   structured_policy != StructuredMode::Off) {
          const StructuredMode old_policy = structured_policy;
          structured_policy = StructuredMode::Prefer;
          const ScopeExit restore{[&] { structured_policy = old_policy; }};
          if (try_lower_region(s, std::pair<int64_t, int64_t>{lo, hi}))
            return Flow::Next;
        }
        if (required_compact.count(&s)) throw CompactRefused{&s};
      }
      if (!bookkeeping) {
        if (lower_region_map(s, lo, hi)) return Flow::Next;
        if (try_lower_region(s, std::pair<int64_t, int64_t>{lo, hi}))
          return Flow::Next;
        if (write_array_loop_retained(s, lo, hi)) {
          retaining_write_array_loop = true;
          const ScopeExit leave{[&] { retaining_write_array_loop = false; }};
          if (try_lower_region(s, std::pair<int64_t, int64_t>{lo, hi}))
            return Flow::Next;
        }
        if (in_write_array && structured_policy != StructuredMode::Off &&
            region_auto_profitable(s, std::pair<int64_t, int64_t>{lo, hi})) {
          lower_runtime_ifelse(s);
          return Flow::Next;
        }
      }
      // runtime_loop_control evaluates data-only conditions while looking
      // for a parameter-selected break/continue. Scan under the same loop
      // binding that ordinary unrolling will use: without it, an indexed
      // condition such as idx[ri] is either treated as spuriously dynamic
      // or can escape static-shape specialization as an unknown variable.
      // The bounds come first so a zero-trip loop never evaluates its body.
      // Only a break or continue can answer yes, so a body without one is
      // not scanned.
      //
      // A loop of one trip is not scanned either. The scan would evaluate
      // the same conditions that lowering the trip evaluates, and when one
      // of them selects a break or continue at run time, unroll_or_region
      // rolls the trip back and lowers the loop as one region, as a yes
      // from the scan would. stanc inlines a function with an early return
      // as a loop of one trip.
      bool has_runtime_loop_control = false;
      if (lo != hi &&
          std::any_of(s.body.begin(), s.body.end(), has_loop_control)) {
        const IntEnvScope saved{*this};
        for (int64_t v = lo; v <= hi && !has_runtime_loop_control; ++v) {
          ++prep.loop_control_scans;
          scan_set_int(s.loopvar, static_cast<long>(v));
          for (const auto& child : s.body) {
            if (runtime_loop_control(child)) {
              has_runtime_loop_control = true;
              break;
            }
            forget_runtime_ints(child);
          }
        }
      }
      if (has_runtime_loop_control) {
        lower_runtime_ifelse(s);
        return Flow::Next;
      }
      if (lo != hi && has_repeatable_target()) return fold_repeatable_target();
      const int unrolled =
          bounded_specialization &&
          region_auto_profitable(s, std::pair<int64_t, int64_t>{lo, hi});
      // Asked before the unroll, which leaves the loop variable bound.
      std::string carry_diagnostic;
      const bool diagnostics =
          structured_outer_depth <= 2 && structured_loop_diagnostics();
      if (diagnostics)
        carry_diagnostic = std::string(" carries=") +
                           (loop_carries_value(s) ? "1" : "0") +
                           " dep=" + (loop_carries_dependence(s) ? "1" : "0");
      const size_t ops_before = g.ops.size();
      const int slots_before = static_cast<int>(g.slots.size());
      // The budget accounts for the outermost loops that it may lower
      // compact. In log_prob, a loop that branches on a parameter keeps its
      // form, and a retained loop could not print or produce an integer that
      // a later size reads (log_prob_loop_may_retain). In write_array, a
      // loop may draw, but not print, and may not assign an integer that a
      // declared size reads.
      const auto contains_write_param = [](const auto& self,
                                           const mir::Stmt& st) -> bool {
        if (st.kind == mir::Stmt::NRFunApp &&
            mir::internal_name(st) == "FnWriteParam")
          return true;
        for (const auto& c : st.body)
          if (self(self, c)) return true;
        return false;
      };
      const bool budgeted =
          !bounded_specialization && structured_outer_depth == 1 &&
          !region_current && !compact_loops.count(&s) && hi > lo &&
          (in_write_array
               ? (stmt_effects(s) & ~kRngEffect) == 0 &&
                     !write_array_unrolled_loops.count(&s) &&
                     !loop_assigns_outer_int(s, &write_array_size_names) &&
                     !contains_write_param(contains_write_param, s)
               : !stmt_effectful(s) && !loop_assigns_outer_int(s) &&
                     !loop_has_parameter_control(s));
      // Whether a large loop is worth keeping depends on how many operations
      // it unrolls to, so unroll it and roll back if it should be kept.
      const int64_t trips = hi - lo + 1;
      const bool wa_may_retain =
          in_write_array && structured_policy == StructuredMode::Auto &&
          !bounded_specialization && structured_outer_depth == 1 &&
          !region_current && trips >= 32 &&
          (stmt_effects(s) & ~kRngEffect) == 0 &&
          !write_array_unrolled_loops.count(&s) &&
          !loop_assigns_outer_int(s, &write_array_size_names) &&
          !contains_write_param(contains_write_param, s);
      const bool lp_may_retain = log_prob_loop_may_retain(s, trips);
      std::optional<WaSnapshot> before_unroll;
      LoopNames retain_scratch;
      const LoopNames* retain_names = nullptr;
      if (lp_may_retain || wa_may_retain) {
        retain_names = &loop_names(s, &retain_scratch);
        before_unroll =
            wa_snapshot(retain_names->mentioned, &retain_names->written);
      }
      bool retained_early = false;
      bool retain_tried = false;
      const auto should_retain_now = [&](size_t so_far) -> bool {
        if (lp_may_retain) return log_prob_loop_retained(so_far, trips);
        return wa_may_retain && so_far >= kRetainWriteArrayLoopOps &&
               so_far / static_cast<size_t>(trips) >= kRetainLoopOpsPerTrip;
      };
      const auto try_retain_large = [&]() -> bool {
        retain_tried = true;
        // The trial sees the names as they were before the loop. Only an
        // accepted trial rolls the unroll back, so a refused one keeps it.
        WaSnapshot unrolled_state =
            wa_snapshot(retain_names->mentioned, &retain_names->written);
        WaSnapshot before_names = *before_unroll;
        wa_restore_names(before_names);
        bool kept = false;
        if (wa_may_retain) {
          retaining_write_array_loop = true;
          const ScopeExit leave{[&] { retaining_write_array_loop = false; }};
          kept = try_lower_region(s, std::pair<int64_t, int64_t>{lo, hi},
                                  nullptr, [&] { wa_restore(*before_unroll); });
        } else {
          const StructuredMode old_policy = structured_policy;
          structured_policy = StructuredMode::Prefer;
          const ScopeExit leave{[&] { structured_policy = old_policy; }};
          kept = try_lower_region(s, std::pair<int64_t, int64_t>{lo, hi},
                                  nullptr, [&] { wa_restore(*before_unroll); });
        }
        if (diagnostics)
          emit_diagnostic(std::string("stanli_structured large loop ") +
                          (kept ? "retained" : "kept unrolled") +
                          " loop=" + s.loopvar);
        if (!kept) wa_restore_names(unrolled_state);
        return kept;
      };
      const auto unroll = [&]() -> std::optional<Flow> {
        structured_unroll_depth += unrolled;
        const ScopeExit leave{[&] { structured_unroll_depth -= unrolled; }};
        for (int64_t v = lo; v <= hi; ++v) {
          int_env[s.loopvar] = static_cast<long>(v);
          const Flow flow = lower_stmts(s.body);
          if (flow == Flow::Break) break;
          if (flow == Flow::Return) return flow;
          const size_t so_far = g.ops.size() - ops_before;
          if (before_unroll && !retain_tried && should_retain_now(so_far)) {
            if (try_retain_large()) {
              retained_early = true;
              break;
            }
          }
          if (budgeted && unroll_ceiling && so_far > unroll_ceiling)
            throw UnrollCeiling{&s};
        }
        return std::nullopt;
      };
      if (const auto flow = unroll_or_region(s, unroll)) return *flow;
      const size_t loop_ops = g.ops.size() - ops_before;
      if (diagnostics)
        emit_diagnostic("stanli_structured unrolled loop=" + s.loopvar +
                        " trips=" + std::to_string(trips) +
                        " graph=" + (in_write_array ? "wa" : "lp") +
                        " ops=" + std::to_string(g.ops.size()) + " delta=" +
                        std::to_string(loop_ops) + carry_diagnostic);
      bool retained = retained_early;
      if (!retained && !retain_tried && before_unroll &&
          should_retain_now(loop_ops))
        retained = try_retain_large();
      if (budgeted && !retained) {
        std::string sum;
        const mir::Expr* read = nullptr;
        unrolled_loops.push_back(
            {&s, slots_before, static_cast<int>(g.slots.size()),
             !in_write_array && region_map_shape(s, &sum, &read).empty()});
      }
      int_env.erase(s.loopvar);
      return Flow::Next;
    }
    case mir::Stmt::While: {
      if (bounded_specialization) {
        if (!bounded_while_guard(s.cond)) throw SpecializationRefused{};
        if (const auto flow = unroll_while(s)) return *flow;
        throw SpecializationRefused{};
      }
      // A body that sizes a local from the loop's own state has no loop
      // form: the island and the retained loop both hold the counter at
      // runtime, and a declared extent has to be a compile-time integer.
      // Where the guard is data the trip count is one too, so unroll it the
      // way `for` unrolls and every such extent folds with it.
      const auto unroll_nested = [&] {
        ++while_unroll_depth;
        const ScopeExit leave{[&] { --while_unroll_depth; }};
        return unroll_while(s);
      };
      if (while_unroll_depth || while_sizes_from_loop_state(s))
        if (const auto flow = unroll_nested()) return *flow;
      if (static_int_bookkeeping(s.body))
        if (const auto flow = unroll_while(s)) return *flow;
      if (try_lower_region(s)) return Flow::Next;
      // Unlike `for`, a `while` has no statically supplied trip count.
      // Compile it as one structured register-program island, which
      // rechecks its guard at execution time and replays the executed
      // iterations under autodiff.  This deliberately has no lowering-time
      // iteration cap: nontermination is the model's runtime behaviour,
      // not a reason to silently truncate or reject a finite long loop.
      std::set<std::string> mentioned;
      mir::collect_names(s, &mentioned);
      auto snapshot = wa_snapshot(mentioned);
      try {
        lower_runtime_ifelse(s);
        return Flow::Next;
      } catch (const CompileError&) {
      } catch (const std::logic_error&) {
      }
      wa_restore(snapshot);
      auto unrolled = wa_snapshot(mentioned);
      if (const auto flow = unroll_nested()) return *flow;
      wa_restore(unrolled);
      lower_runtime_ifelse(s);
      return Flow::Next;
    }
    case mir::Stmt::IfElse: {
      bool known = false, c = false;
      if (auto evaluated = try_eval_pure(s.cond)) {
        c = evaluated->r.at(0) != 0.0;
        known = true;
      }
      if (known) {
        const size_t arm = c ? 0 : 1;
        return arm < s.body.size() ? lower_stmt(s.body[arm]) : Flow::Next;
      }
      // Data-only or not, an unfoldable condition compiles to an island.
      // Data-only says the MIR adlevel is DataOnly, not that the values are
      // in the interpreter's frame: a UDF local built by indexed assignment
      // lives in the graph, and only the region compiler can read it there.
      // The island's live-outs come back parameter-dependent, which costs
      // adjoints such a branch does not need but is never wrong.
      lower_runtime_ifelse(s);
      return Flow::Next;
    }
    case mir::Stmt::Return:
      // Only reachable inside an inlined UDF body; lower_call_udf collects
      // the value, or the values of a function with several results.
      if (s.has_init) return_value = lower_expr(s.rhs);
      return_values.clear();
      for (const mir::Expr& value : s.fn_args)
        return_values.push_back(lower_expr(value));
      return Flow::Return;
    case mir::Stmt::Break:
      return Flow::Break;
    case mir::Stmt::Continue:
      return Flow::Continue;
    default:
      lower_simple_stmt(s);
      return Flow::Next;
  }
}
}  // namespace lower_detail
}  // namespace stanli
