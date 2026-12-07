#include <stanli/debug_switch.hpp>

#include <cstdlib>
#include <functional>
#include <map>
#include <set>
#include <string>

#include "lower_internal.hpp"

namespace stanli {
namespace lower_detail {

namespace {

bool body_escapes(const mir::Stmt& s, bool in_inner_loop) {
  if (s.kind == mir::Stmt::Return) return true;
  if ((s.kind == mir::Stmt::Break || s.kind == mir::Stmt::Continue) &&
      !in_inner_loop)
    return true;
  const bool inner =
      in_inner_loop || s.kind == mir::Stmt::For || s.kind == mir::Stmt::While;
  for (const auto& child : s.body)
    if (body_escapes(child, inner)) return true;
  return false;
}

void collect_body_names(const mir::Stmt& s, std::set<std::string>* names) {
  if (s.kind == mir::Stmt::Decl) names->insert(s.decl_id);
  if (s.kind == mir::Stmt::For) names->insert(s.loopvar);
  for (const auto& child : s.body) collect_body_names(child, names);
}

void collect_reads(const mir::Expr& e, std::set<std::string>* names) {
  if (e.kind == mir::Expr::Var) names->insert(e.name);
  for (const auto& a : e.args) collect_reads(a, names);
}

void collect_reads(const mir::Stmt& s, std::set<std::string>* names) {
  mir::for_each_expr(s, [&](const mir::Expr& e) { collect_reads(e, names); });
  for (const auto& child : s.body) collect_reads(child, names);
}

// Whether a loop's control flow depends on a parameter. A name declared
// outside the loop depends on one when its lowered value does (`outer`). A
// name declared in the loop or in a called function depends on one when a
// value assigned to it does. The MIR's AD level is not used: stanc3 marks
// `real t = x[n];` autodiffable although t only ever holds data.
class ParameterControl {
 public:
  using Defs = std::map<std::string, const mir::FunDef*>;
  using Env = std::set<std::string>;

  ParameterControl(const Defs& defs,
                   std::function<bool(const std::string&)> outer)
      : defs_(defs), outer_(std::move(outer)) {}

  bool operator()(const mir::Stmt& loop) {
    Env body, names;
    collect_body_names(loop, &body);
    collect_reads(loop, &names);
    Env env;
    for (const auto& name : names)
      if (!body.count(name) && outer_(name)) env.insert(name);
    flow(loop.body, &env);
    for (const auto& child : loop.body)
      if (statement(child, &env, 0)) return true;
    return false;
  }

 private:
  const Defs& defs_;
  std::function<bool(const std::string&)> outer_;
  std::set<std::string> visited_;

  void flow(const std::vector<mir::Stmt>& body, Env* env) const {
    for (bool changed = true; changed;) {
      const size_t before = env->size();
      for (const auto& s : body) propagate(s, env);
      changed = env->size() != before;
    }
  }

  // An extent (rows, size, ...) of a parameter is fixed by the data, so a
  // loop bound or branch that reads only extents is data control.
  static bool shape_query(const mir::Expr& e) {
    return e.kind == mir::Expr::FunApp && e.args.size() == 1 &&
           (e.name == "FnLength" ||
            shaped_builtin_spec(e.name, 1, BuiltinShapePolicy::ShapeQuery));
  }

  static bool dependent(const mir::Expr& e, const Env* env) {
    if (shape_query(e)) return false;
    switch (e.kind) {
      case mir::Expr::Var:
        return env->count(e.name) != 0;
      case mir::Expr::LitInt:
      case mir::Expr::LitReal:
      case mir::Expr::LitStr:
        return false;
      case mir::Expr::Unsupported:
        return true;
      default:
        for (const auto& a : e.args)
          if (dependent(a, env)) return true;
        return false;
    }
  }

  static std::string pattern(const std::vector<mir::Expr>& args,
                             const Env* env) {
    std::string bits;
    for (const auto& a : args) bits += dependent(a, env) ? '1' : '0';
    return bits;
  }

  bool call(const std::string& name, const std::string& bits, unsigned depth) {
    if (depth > 32) return false;
    const auto found = defs_.find(name);
    if (found == defs_.end()) return false;
    if (!visited_.insert(name + ":" + bits).second) return false;
    const mir::FunDef& def = *found->second;
    Env env;
    for (size_t k = 0; k < def.arg_names.size(); ++k)
      if (k >= bits.size() || bits[k] == '1') env.insert(def.arg_names[k]);
    flow(def.body, &env);
    for (const auto& body : def.body)
      if (statement(body, &env, depth + 1)) return true;
    return false;
  }

  void propagate(const mir::Stmt& s, Env* env) const {
    switch (s.kind) {
      case mir::Stmt::Decl:
        if (s.has_init && dependent(s.init, env)) env->insert(s.decl_id);
        break;
      case mir::Stmt::Assignment: {
        bool dep = dependent(s.rhs, env);
        for (const auto& idx : s.lhs_idx) dep = dep || dependent(idx, env);
        if (dep) env->insert(s.lhs);
        break;
      }
      case mir::Stmt::For:
        if (dependent(s.lower, env) || dependent(s.upper, env))
          env->insert(s.loopvar);
        break;
      default:
        break;
    }
    for (const auto& child : s.body) propagate(child, env);
  }

  bool expression(const mir::Expr& e, const Env* env, unsigned depth) {
    if (depth > 32) return false;
    if (e.kind == mir::Expr::TernaryIf && !e.args.empty() &&
        dependent(e.args[0], env))
      return true;
    if ((e.kind == mir::Expr::EAnd || e.kind == mir::Expr::EOr) &&
        dependent(e, env))
      return true;
    if (e.kind == mir::Expr::FunApp &&
        e.fn_lib == mir::Expr::Lib::UserDefined &&
        call(mir::function_key(e), pattern(e.args, env), depth + 1))
      return true;
    for (const auto& a : e.args)
      if (expression(a, env, depth + 1)) return true;
    return false;
  }

  bool statement(const mir::Stmt& s, const Env* env, unsigned depth) {
    if (depth > 32) return false;
    if (s.kind == mir::Stmt::While && dependent(s.cond, env)) return true;
    if (s.kind == mir::Stmt::IfElse && dependent(s.cond, env)) return true;
    if (s.kind == mir::Stmt::For &&
        (dependent(s.lower, env) || dependent(s.upper, env)))
      return true;
    if (s.fn_lib == mir::Expr::Lib::UserDefined &&
        call(mir::function_key(s), pattern(s.fn_args, env), depth + 1))
      return true;
    for (const mir::Expr* value :
         {&s.init, &s.rhs, &s.target, &s.lower, &s.upper, &s.cond})
      if (expression(*value, env, depth + 1)) return true;
    for (const auto& value : s.lhs_idx)
      if (expression(value, env, depth + 1)) return true;
    for (const auto& value : s.fn_args)
      if (expression(value, env, depth + 1)) return true;
    for (const auto& value : s.decl_type.dims)
      if (expression(value, env, depth + 1)) return true;
    for (const auto& child : s.body)
      if (statement(child, env, depth + 1)) return true;
    return false;
  }
};

// The largest region-map body, in ops of its plain function, that gets a
// reverse-mode adjoint. Past it the loop is refused before AD runs. The
// largest body that the cogmod models map is about 6,200 ops (cm_lnr).
constexpr size_t kMaxRegionMapPlainOps = 16384;

bool reads_name(const mir::Stmt& s, const std::string& name) {
  const auto refs = [&](const mir::Expr& e) {
    return Lowering::expr_references(e, name);
  };
  if ((s.has_init && refs(s.init)) || refs(s.rhs) || refs(s.target) ||
      refs(s.lower) || refs(s.upper) || refs(s.cond))
    return true;
  for (const auto* list : {&s.lhs_idx, &s.fn_args, &s.decl_type.dims})
    for (const auto& e : *list)
      if (refs(e)) return true;
  return false;
}

// The body only adds to `name`: every write is `name = name + term` with a
// real scalar term that does not read `name`, and nothing else reads it.
// *read is the first `name` read on a right-hand side.
bool only_accumulates(const mir::Stmt& s, const std::string& name,
                      const mir::Expr** read) {
  if (s.kind == mir::Stmt::Assignment && s.lhs == name) {
    const mir::Expr& rhs = s.rhs;
    if (!s.lhs_idx.empty() || rhs.kind != mir::Expr::FunApp ||
        rhs.name != "Plus__" || rhs.args.size() != 2 ||
        !mir::is_unsized(rhs, mir::UnsizedLeaf::Real) ||
        rhs.args[0].kind != mir::Expr::Var || rhs.args[0].name != name ||
        Lowering::expr_references(rhs.args[1], name))
      return false;
    if (*read == nullptr) *read = &rhs.args[0];
    return true;
  }
  if (reads_name(s, name)) return false;
  for (const auto& child : s.body)
    if (!only_accumulates(child, name, read)) return false;
  return true;
}

}  // namespace

RegionMapSwitches read_region_map_switches() {
  const char* mode = debug_env("STANLI_REGION_MAP");
  RegionMapSwitches switches;
  switches.off = mode && std::string_view(mode) == "0";
  switches.all = mode && std::string_view(mode) == "all";
  switches.diagnostics = debug_env("STANLI_REGION_MAP_DIAGNOSTICS") != nullptr;
  return switches;
}
bool Lowering::loop_has_parameter_control(const mir::Stmt& s) {
  const auto outer_dependent = [&](const std::string& name) {
    const auto value = scope.find(name);
    if (value != scope.end()) return !value->second.si.param_free;
    return !int_env.count(name) && !td.find(name);
  };
  return ParameterControl(fun_defs, outer_dependent)(s);
}
std::string Lowering::region_map_shape(const mir::Stmt& s,
                                       std::string* accumulator,
                                       const mir::Expr** accumulator_read) {
  if (target_scale != 1.0) return "enclosing target scaling";
  if (contains_multi_assign(s)) return "a call returning several values";
  std::set<std::string> locals;
  for (const auto& child : s.body) collect_loop_locals(child, &locals);
  std::string& sum = *accumulator;
  sum.clear();
  *accumulator_read = nullptr;
  if (!has_target_pe(s)) {
    std::vector<std::string> writes;
    assigned_names(s, &writes);
    for (const auto& name : writes)
      if (!locals.count(name) && name != s.loopvar) {
        if (!sum.empty()) {
          sum.clear();
          break;
        }
        sum = name;
      }
    if (sum.empty()) return "body has no target increment";
    if (!only_accumulates(s, sum, accumulator_read))
      return "body does more than add to " + sum;
  }
  if (stmt_effectful(s)) return "body has effects";
  for (const auto& child : s.body)
    if (body_escapes(child, false)) return "break, continue or return";
  std::vector<std::string> writes;
  assigned_names(s, &writes);
  for (const auto& name : writes) {
    if (name == s.loopvar) return "loop variable assigned";
    if (!locals.count(name) && name != sum)
      return "assigns " + name + " declared outside the body";
  }
  return "";
}
bool Lowering::lower_region_map(const mir::Stmt& s, long lo, long hi) {
  if (region_map_switches.off) return false;
  if (in_write_array || region_current) return false;
  if (structured_policy == StructuredMode::Prefer ||
      structured_policy == StructuredMode::Force)
    return false;
  const bool diagnostics = region_map_switches.diagnostics;
  const auto refuse = [&](const std::string& why) {
    if (diagnostics)
      emit_diagnostic("stanli_region_map refused (" + s.loopvar + "): " + why);
    return false;
  };
  if (structured_outer_depth != 1) return false;
  if (hi - lo + 1 < 2) return refuse("fewer than two iterations");
  // A loop that the program budget sends here takes the compensated region
  // map or nothing; it never branches on a parameter (unrolled_loops).
  const bool budget = lowering_compact && !region_map_switches.all;
  if (!region_map_switches.all && !budget && !loop_has_parameter_control(s))
    return refuse("no parameter-dependent control");
  std::string accumulator;
  const mir::Expr* accumulator_read = nullptr;
  if (const std::string why =
          region_map_shape(s, &accumulator, &accumulator_read);
      !why.empty())
    return refuse(why);
  const mir::Stmt& loop = s;

  std::set<std::string> names;
  mir::collect_names(loop, &names);
  names.erase(accumulator);
  auto snapshot = wa_snapshot(names);
  const auto abandon = [&](const std::string& why) {
    wa_restore(snapshot);
    return refuse(why);
  };

  std::vector<std::pair<std::string, int>> bound;
  ir::MirIslandOptions options = island_options(names, &loop, &bound);
  // A loop that the program budget sends here adds its terms with
  // compensation, as its lane form did (MirIslandOptions::compensate_terms).
  options.compensate_terms = budget;
  options.max_plain_ops = kMaxRegionMapPlainOps;
  ir::LowerResult r = ir::lower_mir_region_map(loop, options, accumulator);
  if (!r.ok) return abandon(r.why);
  ++prep.region_map_adjoints;
  const ir::StanLirProgram& program = *r.program;
  if (program.has_effect) return abandon("program has effects");
  if (program.ins.empty()) return abandon("no live-in values");
  const int64_t n_out = program.n_outputs();
  if (accumulator.empty() ? (n_out != 0 || !program.has_target)
                          : (n_out != 1 || program.has_target))
    return abandon("unexpected live-outs");
  const std::map<std::string, int> slot_of(bound.begin(), bound.end());
  auto island = std::make_shared<SlrIsland>();
  island->program = r.program;
  island->target_out = program.has_target;
  island->trips = hi - lo + 1;
  IslandRegion reg;
  for (const ir::LiveIn& in : program.ins) {
    const auto found = slot_of.find(in.name);
    if (found == slot_of.end() || g.slots[(size_t)found->second].len != in.len)
      return abandon("live-in " + in.name + " has no matching slot");
    island->ins.push_back(SlrIsland::Input{0, 0, in.len});
    reg.in_slots.push_back(found->second);
  }
  std::vector<int> out_slots;
  emit_island(island, reg, {1}, &out_slots, OP_REGION_MAP);
  if (accumulator.empty()) {
    push_target_term(out_slots[0]);
  } else {
    SlotInfo si = view_of(mir::UnsizedView{0, mir::UnsizedLeaf::Real});
    si.param_free = false;
    assign_value(accumulator, Val{out_slots[0], scalar_autodiff(), si},
                 loop.raw);
    td_erase(accumulator);
  }
  (void)accumulator_read;
  int_env.erase(loop.loopvar);
  if (diagnostics)
    emit_diagnostic("stanli_region_map selected (" + loop.loopvar +
                    "): iterations=" + std::to_string(hi - lo + 1) +
                    " ops=" + std::to_string(program.module->ops.size()) +
                    " live_ins=" + std::to_string(program.ins.size()));
  return true;
}

}  // namespace lower_detail
}  // namespace stanli
