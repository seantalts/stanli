#include <stanli/debug_switch.hpp>
#include <stanli/execution_report.hpp>
#include <stanli/callback.hpp>
#include <stanli/compile.hpp>
#include <stanli/density_registry.hpp>
#include <stanli/ode.hpp>
#include <stanli/parfor_loop.hpp>
#include <stanli/quadrature.hpp>
#include <stanli/reduce_sum.hpp>
#include <stanli/stanlir_runner.hpp>
#include <stanli/optable.hpp>
#include <stanli/message_sink.hpp>
#include <stanli/json_writer.hpp>

#include <cstdlib>
#include <stdexcept>

namespace stanli {
namespace {
thread_local ExecutionTraceScope* current_scope = nullptr;

struct Report {
  JsonWriter w;
  void str(const char* key, const std::string& value) {
    w.Key(key);
    w.String(value.data(), value.size());
  }
  void number(const char* key, int64_t value) {
    w.Key(key);
    w.Int64(value);
  }
  void flag(const char* key, bool value) {
    w.Key(key);
    w.Bool(value);
  }
  void start(const char* kind) {
    w.StartObject();
    // 2: StanLIR replaced the register programs ("stanlir" engines and
    // derivatives, "values" for a standalone function's frame).
    number("schema_version", 2);
    str("kind", kind);
  }
  std::string finish() {
    w.EndObject();
    return w.str();
  }
  void trace(const ExecutionTrace* t) {
    w.Key("interpreter_events");
    if (!t) {
      w.Null();
      return;
    }
    w.StartArray();
    for (const auto& entry : t->events) {
      w.StartObject();
      str("context", entry.first.first);
      str("event", entry.first.second);
      w.Key("count");
      w.Uint64(entry.second);
      w.EndObject();
    }
    w.EndArray();
    flag("strict_violation", t->violation);
  }
  void program(const ir::StanLirProgram& p, const std::string& id, bool reverse,
               int depth) {
    const ir::Module& m = *p.module;
    number("values", m.n_vals);
    number("instructions", m.num_ops());
    w.Key("kernel_calls");
    w.StartArray();
    for (size_t i = 0; i < m.sites.size(); ++i) {
      const ir::KernelSite& c = m.sites[i];
      w.StartObject();
      str("site", id + "/call/" + std::to_string(i));
      str("operation", opcode_name(c.opcode));
      number("variant", c.variant);
      number("input_adjoint_mask", c.adjoint_mask);
      number("output_elements", c.out_len);
      str("value_engine", "kernel_call");
      const Kernel* registered = find_kernel(c.opcode);
      const bool same = registered && registered->backward == c.backward;
      str("derivative", !reverse ? "not_used"
                        : same   ? registered->derivative_mechanism
                                 : "unclassified");
      payload(c, id + "/call/" + std::to_string(i), reverse, depth + 1);
      w.EndObject();
    }
    w.EndArray();
  }
  void callback(const SitePayload& p, const std::string& id, bool reverse,
                int depth) {
    w.Key("callback");
    w.StartObject();
    str("name", *p.callback_name);
    str("value_engine", p.callback_program ? "stanlir" : "mir_interpreter");
    str("refusal", *p.callback_refusal);
    str("derivative", !reverse ? "not_used" : "solver_dependent");
    flag("fresh_interpreter_per_call", !p.callback_program);
    if (p.callback_program)
      program(*p.callback_program, id + "/callback", reverse, depth);
    w.EndObject();
  }
  // A StanLIR program: its engine, its derivative and its kernel calls.
  void stanlir(const ir::StanLirProgram& p, const std::string& id, bool reverse,
               int depth) {
    const bool gradient =
        p.ad.fwd_fn != ir::kNone || p.ad.fwdbwd_fn != ir::kNone;
    str("value_engine", "stanlir");
    str("derivative", !reverse   ? "not_used"
                      : gradient ? "stanlir_reverse"
                                 : "none");
    program(p, id, reverse, depth);
  }
  void payload(const ir::KernelSite& site, const std::string& id, bool reverse,
               int depth) {
    const SitePayload p = inspect_site_payload(site, depth);
    switch (p.kind) {
      case SitePayload::Kind::None:
      case SitePayload::Kind::RuntimeIntDensity:
        return;
      case SitePayload::Kind::DepthLimit:
        str("children_status", "depth_limit");
        return;
      case SitePayload::Kind::ReduceSum:
        w.Key("children");
        w.StartArray();
        for (size_t i = 0; i < p.children.size(); ++i) {
          w.StartObject();
          str("site", id + "/child/" + std::to_string(i));
          if (p.children[i].program)
            stanlir(*p.children[i].program, id + "/child/" + std::to_string(i),
                    reverse, depth + 1);
          w.EndObject();
        }
        w.EndArray();
        return;
      case SitePayload::Kind::ParFor:
        w.Key("children");
        w.StartArray();
        if (!p.children.empty() && p.children[0].program) {
          w.StartObject();
          str("site", id + "/child/0");
          stanlir(*p.children[0].program, id + "/child/0", reverse, depth + 1);
          w.EndObject();
        }
        w.EndArray();
        return;
      case SitePayload::Kind::SolverCallback:
        if (p.direct_rk) {
          flag("direct_rk_payload", p.direct_rk->present);
          flag("direct_rk_enabled", p.direct_rk->enabled);
          str("direct_rk_refusal", *p.direct_rk->why);
          str("solver_derivative_selection",
              reverse ? "type_shape_and_mode_dependent" : "not_used");
        }
        callback(p, id, reverse, depth);
        return;
    }
  }
  // A whole-model program, or null when the model has none.
  void model(const ModelProgram& mp, const std::string& id, bool reverse) {
    if (!mp.program) {
      w.Null();
      return;
    }
    w.StartObject();
    str("site", id);
    stanlir(*mp.program, id, reverse, 0);
    w.EndObject();
  }
};
}  // namespace

uint16_t wrapped_density_opcode(const ir::KernelSite& site) {
  if (site.opcode != OP_RUNTIME_INT_DENSITY || !site.udata) return 0;
  return static_cast<const RuntimeIntDensity*>(site.udata.get())->opcode();
}

SitePayload inspect_site_payload(const ir::KernelSite& site, int depth) {
  SitePayload out;
  if (!site.udata) return out;
  if (depth > kMaxSiteChildDepth) {
    out.kind = SitePayload::Kind::DepthLimit;
    return out;
  }
  const void* data = site.udata.get();
  if (site.opcode == OP_PAR_FOR) {
    const auto& spec = *static_cast<const ParForSpec*>(data);
    out.kind = SitePayload::Kind::ParFor;
    out.lo = spec.lo;
    out.hi = spec.hi;
    out.chunks = spec.chunks;
    out.children.push_back({spec.program.get(), &spec.bindings});
    return out;
  }
  if (site.opcode == OP_REDUCE_SUM) {
    const auto& spec = *static_cast<const ReduceSumSpec*>(data);
    out.kind = SitePayload::Kind::ReduceSum;
    out.children.reserve(spec.children.size());
    for (const auto& child : spec.children)
      out.children.push_back({child.program.get(), &child.windows});
    return out;
  }
  if (site.opcode == OP_RUNTIME_INT_DENSITY) {
    const auto& call = *static_cast<const RuntimeIntDensity*>(data);
    out.kind = SitePayload::Kind::RuntimeIntDensity;
    out.inner_opcode = call.opcode();
    out.density_name = &call.name;
    out.propto = call.propto;
    out.density_args.reserve(call.arguments.size());
    for (const auto& a : call.arguments)
      out.density_args.push_back(
          {a.integer, a.scalar, a.data_only, a.offset, a.len});
    if (call.planned()) {
      out.planned = true;
      out.variant = call.variant;
      out.idata = &call.idata;
      out.slots = &call.slots;
    }
    return out;
  }
  if (const RetainedCallback* cb = solver_callback(site.opcode, data)) {
    out.kind = SitePayload::Kind::SolverCallback;
    out.callback_name = &solver_callback_name(site.opcode, data);
    out.callback_program = cb->prog.get();
    out.callback_refusal = &cb->prog_why;
    if (site.opcode == OP_ODE) {
      const auto& ode = *static_cast<const OdeSpec*>(data);
      out.direct_rk = SitePayload::DirectPath{
          bool(ode.direct_rk), ode.direct_rk_enabled, &ode.direct_rk_why};
    } else if (site.opcode == OP_QUADRATURE) {
      const auto& quad = *static_cast<const QuadratureSpec*>(data);
      out.direct_adj = SitePayload::DirectPath{
          bool(quad.direct_adj), quad.direct_adj_enabled, &quad.direct_adj_why};
    }
  }
  return out;
}

ExecutionTraceScope::ExecutionTraceScope(ExecutionTrace& trace)
    : previous_(current_scope), trace_(trace) {
  current_scope = this;
}
ExecutionTraceScope::~ExecutionTraceScope() { current_scope = previous_; }
void ExecutionTrace::check() const {
  if (violation)
    throw std::runtime_error(
        "strict execution diagnostic: MIR interpreter use observed");
}
bool execution_trace_active() { return current_scope != nullptr; }
void record_interpreter_event(const std::string& phase, const char* event) {
  bool forbidden = false;
  for (auto* scope = current_scope; scope; scope = scope->previous_) {
    auto& trace = scope->trace_;
    ++trace.events[{phase, event}];
    trace.violation |= trace.forbid_mir;
    forbidden |= trace.forbid_mir;
  }
  if (forbidden)
    throw std::runtime_error(
        "strict execution diagnostic: MIR interpreter use observed");
}
std::string execution_trace_report(const ExecutionTrace& trace) {
  Report r;
  r.start("execution_trace");
  r.trace(&trace);
  return r.finish();
}
std::string execution_report(const CompiledModel& model,
                             const ExecutionTrace* trace) {
  Report r;
  r.start("execution_manifest");
  r.str("stage", "compiled_model");
  r.str("host_probe", "not_run");
  r.str("evidence", "selected_structure_not_execution_counts");
  r.trace(trace);
  r.w.Key("log_prob");
  r.model(model.program, "log_prob", true);
  r.w.Key("write_array");
  if (!model.write_array)
    r.w.Null();
  else {
    const auto& wa = *model.write_array;
    r.w.StartObject();
    r.str("value_engine", wa.truncated ? "unavailable" : "stanlir");
    r.str("status", wa.truncated ? "refused" : "lowered");
    r.str("refusal", wa.truncated.value_or(""));
    r.w.Key("program");
    if (wa.truncated)
      r.w.Null();
    else
      r.model(wa.program, "write_array", false);
    r.w.EndObject();
  }
  r.w.Key("transform_inits");
  if (!model.transform_inits)
    r.w.Null();
  else {
    r.w.StartObject();
    r.str("value_engine",
          model.transform_inits->interp ? "mir_interpreter" : "unavailable");
    r.str("refusal", model.transform_inits->truncated.value_or(""));
    r.w.EndObject();
  }
  r.w.Key("reported_fallbacks");
  r.w.StartArray();
  for (const auto& reason : model.interpreter_fallbacks)
    r.w.String(reason.c_str());
  r.w.EndArray();
  return r.finish();
}
void report_execution_host(const char* host, const CompiledModel& cm,
                           bool compiled, const char* neither) {
  if (!cm.execution_report) return;
  const char* value_engine = compiled ? "stanlir" : neither;
  Report r;
  r.start("execution_host_selection");
  r.str("host", host);
  r.str("phase", "write_array");
  r.str("value_engine", value_engine);
  r.str("probe_status", "not_required");
  r.str("reason", "");
  emit_diagnostic(r.finish());
}
void report_execution_function(const std::string& name, bool compiled,
                               const std::string& refusal, int64_t values) {
  Report r;
  r.start("execution_function_selection");
  r.str("function", name);
  r.str("phase", "standalone_function");
  r.str("value_engine", compiled ? "stanlir" : "mir_interpreter");
  r.str("refusal", refusal);
  r.number("values", values);
  emit_diagnostic(r.finish());
}
bool execution_reporting_enabled() {
  const char* flag = debug_env("STANLI_EXECUTION_REPORT");
  return flag && *flag && *flag != '0';
}
}  // namespace stanli
