#include <stanli/execution_report.hpp>
#include <stanli/algebra.hpp>
#include <stanli/callback.hpp>
#include <stanli/compile.hpp>
#include <stanli/dae.hpp>
#include <stanli/density_registry.hpp>
#include <stanli/mir_interp.hpp>
#include <stanli/ode.hpp>
#include <stanli/ode_adjoint.hpp>
#include <stanli/optable.hpp>
#include <stanli/parfor_loop.hpp>
#include <stanli/quadrature.hpp>
#include <stanli/reduce_sum.hpp>
#include <stanli/message_sink.hpp>
#include <stanli/rng_draw.hpp>
#include "../runtime/src/rapidjson.hpp"
#include "env_helpers.hpp"
#include "oplist.hpp"

#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <thread>

namespace {
int failures = 0;
void check(bool ok, const char* msg) {
  if (!ok) {
    ++failures;
    std::printf("FAIL %s\n", msg);
  }
}
std::string slurp(const char* name) {
  std::ifstream f(name);
  std::ostringstream s;
  s << f.rdbuf();
  return s.str();
}
stanli_rapidjson::Document parse(const std::string& text) {
  stanli_rapidjson::Document d;
  d.Parse(text.c_str());
  if (d.HasParseError()) throw std::runtime_error("invalid report JSON");
  return d;
}
bool has(const std::string& text, const char* pattern) {
  return text.find(pattern) != std::string::npos;
}
// A program of two parameters that calls a nested-tape kernel
// (OP_HYPERGEOMETRIC_1F0). Without `registered_backward` the site keeps the
// registered forward but not its backward.
stanli::ModelProgram softmax_program(bool registered_backward) {
  using namespace stanli;
  ensure_kernels_registered();
  auto m = std::make_shared<ir::Module>();
  ir::Builder b(*m);
  const uint32_t fn = b.begin_function(ir::FunctionRole::LogProb);
  const ir::ValueId x = b.param(ir::Type::vec(2), true, true);
  ir::KernelSite site;
  if (!ir::bind_kernel_site(OP_HYPERGEOMETRIC_1F0, 0, {2, 2}, 2, {}, nullptr,
                            &site))
    std::abort();
  // Metadata belongs to the registered function; a different retained
  // function pointer must not borrow its classification.
  if (!registered_backward) site.backward = nullptr;
  const std::vector<ir::ValueId> y =
      b.call_kernel(b.add_site(std::move(site)), {x, x}, {ir::Type::vec(2)});
  b.set_results(y);
  auto p = ir::make_program(m, fn, true, false);
  p->kind = ir::ProgramKind::Function;
  p->ins = {ir::LiveIn{"params", 2, true, true}};
  p->outs = {ir::LiveOut{"softmax", 2, false}};
  ModelProgram mp;
  mp.add_slot(2);
  mp.add_slot(2);
  mp.program = std::move(p);
  return mp;
}
void check_site_payload_helpers() {
  using namespace stanli;

  // Null udata returns Kind::None even past the depth limit.
  ir::KernelSite empty;
  empty.opcode = OP_ODE;
  check(inspect_site_payload(empty, kMaxSiteChildDepth + 1).kind ==
            SitePayload::Kind::None,
        "null udata returns Kind::None even past depth limit");
  check(wrapped_density_opcode(empty) == 0,
        "wrapped_density_opcode is 0 for non-density sites");
  check(solver_callback_name(OP_ODE, nullptr).empty(),
        "solver_callback_name is empty for null udata");
  check(solver_callback_name(OP_PAR_FOR, &empty).empty(),
        "solver_callback_name is empty for non-solver opcodes");

  // Unknown opcode with non-null udata returns Kind::None within depth limit.
  ir::KernelSite unknown;
  unknown.opcode = OP_HYPERGEOMETRIC_1F0;
  unknown.udata = std::make_shared<int>(42);
  check(inspect_site_payload(unknown, 0).kind == SitePayload::Kind::None,
        "unknown opcode payload returns Kind::None");
  check(inspect_site_payload(unknown, kMaxSiteChildDepth + 1).kind ==
            SitePayload::Kind::DepthLimit,
        "depth past kMaxSiteChildDepth returns DepthLimit");

  auto child_prog = softmax_program(true).program;

  // OP_PAR_FOR
  {
    auto spec = std::make_shared<ParForSpec>();
    spec->program = child_prog;
    spec->lo = 2;
    spec->hi = 9;
    spec->chunks = 4;
    spec->bindings.push_back(ChildWindow{1, 3, 5, 2, true, true, 1});
    ir::KernelSite site;
    site.opcode = OP_PAR_FOR;
    site.udata = spec;
    const SitePayload p = inspect_site_payload(site, kMaxSiteChildDepth);
    check(p.kind == SitePayload::Kind::ParFor, "OP_PAR_FOR kind at limit");
    check(p.lo == 2 && p.hi == 9 && p.chunks == 4, "OP_PAR_FOR bounds");
    check(p.children.size() == 1 && p.children[0].program == child_prog.get(),
          "OP_PAR_FOR child program");
    check(p.children[0].windows && p.children[0].windows->size() == 1 &&
              (*p.children[0].windows)[0].input == 1 &&
              (*p.children[0].windows)[0].span == 1,
          "OP_PAR_FOR child windows");
    check(inspect_site_payload(site, kMaxSiteChildDepth + 1).kind ==
              SitePayload::Kind::DepthLimit,
          "OP_PAR_FOR respects depth limit");
  }

  // OP_REDUCE_SUM
  {
    auto spec = std::make_shared<ReduceSumSpec>();
    ReduceSumSpec::Child c0;
    c0.program = child_prog;
    c0.windows.push_back(ChildWindow{0, 0, 2, 0, true, false, 0});
    ReduceSumSpec::Child c1;
    spec->children = {c0, c1};
    ir::KernelSite site;
    site.opcode = OP_REDUCE_SUM;
    site.udata = spec;
    const SitePayload p = inspect_site_payload(site, 0);
    check(p.kind == SitePayload::Kind::ReduceSum, "OP_REDUCE_SUM kind");
    check(p.children.size() == 2 &&
              p.children[0].program == child_prog.get() &&
              p.children[1].program == nullptr,
          "OP_REDUCE_SUM children");
    check(p.children[0].windows && p.children[0].windows->size() == 1 &&
              (*p.children[0].windows)[0].len == 2,
          "OP_REDUCE_SUM child windows");
  }

  // OP_RUNTIME_INT_DENSITY (unplanned, null spec, and planned)
  {
    auto call = std::make_shared<RuntimeIntDensity>();
    call->name = "poisson_lpmf";
    call->propto = true;
    RuntimeIntDensity::Argument a0;
    a0.integer = true;
    a0.scalar = true;
    a0.data_only = false;
    a0.offset = 0;
    a0.len = 1;
    RuntimeIntDensity::Argument a1;
    a1.integer = false;
    a1.scalar = true;
    a1.data_only = true;
    a1.offset = 1;
    a1.len = 1;
    call->arguments = {a0, a1};

    ir::KernelSite site;
    site.opcode = OP_RUNTIME_INT_DENSITY;
    site.udata = call;
    check(wrapped_density_opcode(site) == 0,
          "null DensitySpec yields wrapped_density_opcode 0");
    SitePayload p = inspect_site_payload(site, 0);
    check(p.kind == SitePayload::Kind::RuntimeIntDensity &&
              p.inner_opcode == 0 && !p.planned && p.propto &&
              p.density_name && *p.density_name == "poisson_lpmf" &&
              p.density_args.size() == 2 && p.density_args[0].integer &&
              !p.density_args[1].integer && p.density_args[1].data_only,
          "unplanned OP_RUNTIME_INT_DENSITY payload");

    DensitySpec dspec{};
    dspec.opcode = OP_ALL_INTEGER_DENSITY;
    Kernel dummy_kernel{};
    call->spec = &dspec;
    call->kernel = &dummy_kernel;
    call->variant = 7;
    call->idata = {10, 20};
    call->slots = {{0, 0}, {1, 0}};
    p = inspect_site_payload(site, 0);
    check(wrapped_density_opcode(site) == OP_ALL_INTEGER_DENSITY &&
              p.inner_opcode == wrapped_density_opcode(site) && p.planned &&
              p.variant == 7 && p.idata && p.idata->size() == 2 && p.slots &&
              p.slots->size() == 2,
          "planned OP_RUNTIME_INT_DENSITY payload matches wrapped opcode");

    // Verify execution_report handles OP_RUNTIME_INT_DENSITY cleanly without
    // adding unexpected child/callback/status fields.
    auto m = std::make_shared<ir::Module>();
    ir::Builder b(*m);
    const uint32_t fn = b.begin_function(ir::FunctionRole::LogProb);
    const ir::ValueId x = b.param(ir::Type::scalar(), true, true);
    ir::KernelSite rsite;
    rsite.opcode = OP_RUNTIME_INT_DENSITY;
    rsite.out_len = 1;
    rsite.udata = call;
    b.set_results(b.call_kernel(b.add_site(std::move(rsite)), {x},
                                {ir::Type::scalar()}));
    CompiledModel synthetic;
    synthetic.program.add_slot(1);
    synthetic.program.add_slot(1);
    synthetic.program.program = ir::make_program(m, fn, true, false);
    auto doc = parse(execution_report(synthetic));
    auto& kc = doc["log_prob"]["kernel_calls"][0];
    check(std::string(kc["operation"].GetString()) ==
              "OP_RUNTIME_INT_DENSITY" &&
              !kc.HasMember("children") && !kc.HasMember("callback") &&
              !kc.HasMember("children_status"),
          "execution_report preserves schema for OP_RUNTIME_INT_DENSITY");
  }

  // All 5 solver callback opcodes
  {
    auto ode = std::make_shared<OdeSpec>();
    ode->rhs_name = "ode_rhs";
    ode->prog = child_prog;
    ode->direct_rk = child_prog;
    ode->direct_rk_enabled = true;
    ode->direct_rk_why = "";
    ir::KernelSite s_ode;
    s_ode.opcode = OP_ODE;
    s_ode.udata = ode;
    const SitePayload p_ode = inspect_site_payload(s_ode, 0);
    check(p_ode.kind == SitePayload::Kind::SolverCallback &&
              solver_callback_name(OP_ODE, ode.get()) == "ode_rhs" &&
              *p_ode.callback_name == "ode_rhs" &&
              p_ode.callback_program == child_prog.get() && p_ode.direct_rk &&
              p_ode.direct_rk->present && p_ode.direct_rk->enabled &&
              !p_ode.direct_adj,
          "OP_ODE solver callback payload");

    auto adj = std::make_shared<OdeAdjointSpec>();
    adj->rhs_name = "adj_rhs";
    adj->prog_why = "refused";
    ir::KernelSite s_adj;
    s_adj.opcode = OP_ODE_ADJOINT;
    s_adj.udata = adj;
    const SitePayload p_adj = inspect_site_payload(s_adj, 0);
    check(p_adj.kind == SitePayload::Kind::SolverCallback &&
              solver_callback_name(OP_ODE_ADJOINT, adj.get()) == "adj_rhs" &&
              *p_adj.callback_name == "adj_rhs" &&
              p_adj.callback_program == nullptr &&
              *p_adj.callback_refusal == "refused" && !p_adj.direct_rk &&
              !p_adj.direct_adj,
          "OP_ODE_ADJOINT solver callback payload");

    auto dae = std::make_shared<DaeSpec>();
    dae->residual_name = "dae_res";
    ir::KernelSite s_dae;
    s_dae.opcode = OP_DAE;
    s_dae.udata = dae;
    const SitePayload p_dae = inspect_site_payload(s_dae, 0);
    check(p_dae.kind == SitePayload::Kind::SolverCallback &&
              solver_callback_name(OP_DAE, dae.get()) == "dae_res" &&
              *p_dae.callback_name == "dae_res" && !p_dae.direct_rk &&
              !p_dae.direct_adj,
          "OP_DAE solver callback payload");

    auto alg = std::make_shared<AlgebraSpec>();
    alg->system_name = "alg_sys";
    ir::KernelSite s_alg;
    s_alg.opcode = OP_ALGEBRA_SOLVER;
    s_alg.udata = alg;
    const SitePayload p_alg = inspect_site_payload(s_alg, 0);
    check(p_alg.kind == SitePayload::Kind::SolverCallback &&
              solver_callback_name(OP_ALGEBRA_SOLVER, alg.get()) == "alg_sys" &&
              *p_alg.callback_name == "alg_sys" && !p_alg.direct_rk &&
              !p_alg.direct_adj,
          "OP_ALGEBRA_SOLVER solver callback payload");

    auto quad = std::make_shared<QuadratureSpec>();
    quad->callback_name = "quad_fn";
    quad->direct_adj = nullptr;
    quad->direct_adj_enabled = false;
    quad->direct_adj_why = "not direct";
    ir::KernelSite s_quad;
    s_quad.opcode = OP_QUADRATURE;
    s_quad.udata = quad;
    const SitePayload p_quad = inspect_site_payload(s_quad, 0);
    check(p_quad.kind == SitePayload::Kind::SolverCallback &&
              solver_callback_name(OP_QUADRATURE, quad.get()) == "quad_fn" &&
              *p_quad.callback_name == "quad_fn" && !p_quad.direct_rk &&
              p_quad.direct_adj && !p_quad.direct_adj->present &&
              !p_quad.direct_adj->enabled &&
              *p_quad.direct_adj->why == "not direct",
          "OP_QUADRATURE solver callback payload");
  }

  // Deeply nested cycle triggers children_status: "depth_limit" in JSON.
  {
    auto m = std::make_shared<ir::Module>();
    ir::Builder b(*m);
    const uint32_t fn = b.begin_function(ir::FunctionRole::LogProb);
    const ir::ValueId x = b.param(ir::Type::scalar(), true, true);
    auto spec = std::make_shared<ParForSpec>();
    ir::KernelSite site;
    site.opcode = OP_PAR_FOR;
    site.out_len = 1;
    site.udata = spec;
    b.set_results(b.call_kernel(b.add_site(std::move(site)), {x},
                                {ir::Type::scalar()}));
    auto cyclic = ir::make_program(m, fn, true, false);
    spec->program = cyclic;
    CompiledModel synthetic;
    synthetic.program.add_slot(1);
    synthetic.program.add_slot(1);
    synthetic.program.program = cyclic;
    const std::string json = execution_report(synthetic);
    parse(json);
    check(has(json, "\"children_status\":\"depth_limit\""),
          "execution_report guards cyclic child programs at depth limit");
    // Break shared_ptr cycle to avoid leaking.
    spec->program.reset();
  }
}

}  // namespace

int main() {
  using namespace stanli;
  const std::map<std::string, const mir::FunDef*> funs;
  ExecutionTrace outer, inner;
  outer.forbid_mir = true;
  {
    ExecutionTraceScope a(outer);
    {
      ExecutionTraceScope b(inner);
      try {
        MirInterp in(funs, "quoted\"context\n");
      } catch (const std::runtime_error&) {
      }  // speculative refusal must not hide it
    }
    check(outer.violation && !inner.violation,
          "nested scopes retain strict violation");
    bool refused = false;
    try {
      outer.check();
    } catch (const std::runtime_error&) {
      refused = true;
    }
    check(refused, "sticky strict check after a swallowed exception");
    std::thread worker([&] { MirInterp in(funs, "other_thread"); });
    worker.join();
    check(outer.events.size() == 1, "thread-local trace isolation");
  }
  MirInterp unobserved(funs, "outside_scope");
  check(outer.events.size() == 1 && inner.events.size() == 1,
        "scope restoration");
  auto escaped = parse(execution_trace_report(outer));
  check(std::string(escaped["interpreter_events"][0]["context"].GetString()) ==
            "quoted\"context\n",
        "JSON escapes diagnostic contexts");

  // A StanLIR program still invokes a kernel, whose own derivative
  // mechanism the report names. The write_array copy runs forward only, so
  // nothing consumes a derivative there.
  const auto synthetic_report = [](bool registered_backward) {
    CompiledModel synthetic;
    synthetic.program = softmax_program(registered_backward);
    synthetic.write_array = CompiledModel::WriteArray{};
    synthetic.write_array->program = synthetic.program;
    return execution_report(synthetic);
  };
  auto report = parse(synthetic_report(true));
  auto& selected = report["log_prob"];
  check(std::string(selected["value_engine"].GetString()) == "stanlir",
        "StanLIR program engine");
  check(std::string(selected["derivative"].GetString()) == "stanlir_reverse",
        "StanLIR program classification");
  check(std::string(selected["kernel_calls"][0]["derivative"].GetString()) ==
            "closed form",
        "StanLIR reverse does not hide the child's mechanism");
  auto& wa = report["write_array"]["program"];
  check(std::string(wa["derivative"].GetString()) == "not_used",
        "GQ derivative is unused");
  check(std::string(wa["kernel_calls"][0]["derivative"].GetString()) ==
            "not_used",
        "GQ kernel call derivative is unused");
  auto replaced = parse(synthetic_report(false));
  check(
      std::string(
          replaced["log_prob"]["kernel_calls"][0]["derivative"].GetString()) ==
          "unclassified",
      "retained CALL replacement is not misclassified");

  const std::string source = slurp("tests/fixtures/execution_legacy_ode.mir");
  const auto data = DataMap::from_json("{}");
  ExecutionTrace trace;
  CompiledModel model;
  {
    ExecutionTraceScope scope(trace);
    model = compile_model(source, data);
  }
  // Both right-hand sides size a local at run time; they lower to StanLIR,
  // once per extent, and nothing falls back to the interpreter.
  check(model.interpreter_fallbacks.empty(),
        "run-time sized callback locals lower to StanLIR");
  auto manifest = execution_report(model, &trace);
  parse(manifest);
  check(has(manifest, "graph_rhs") && has(manifest, "region_rhs"),
        "manifest reaches nested callback sites");
  check(!trace.events.empty(), "preparation interpreter observations captured");
  {
    auto rng_model =
        compile_model(slurp("tests/fixtures/execution_rng.mir"), data);
    // A local sized by a parameter's branch lowers once per extent; the
    // section never enters the MIR interpreter.
    check(rng_model.write_array.has_value(),
          "dynamic-storage RNG fixture compiles its write_array");
    check(rng_model.transform_inits && rng_model.transform_inits->interp,
          "initialization fixture retains interpreter");
    if (!rng_model.write_array || !rng_model.transform_inits ||
        !rng_model.transform_inits->interp)
      return 1;
    auto rng_report = parse(execution_report(rng_model));
    check(rng_report["write_array"].HasMember("program"),
          "the compiled write_array program is reported");
    ExecutionTrace entries;
    DataMap::Entry rate;
    rate.r = {2.0};
    std::map<std::string, DataMap::Entry> params{{"rate", rate}};
    {
      ExecutionTraceScope scope(entries);
      rng_model.transform_inits->interp->eval(params);
    }
    check(entries.events.count({"transform_inits", "construction"}) == 1,
          "constrained initialization is observable");
    Executor wa(std::move(rng_model.write_array->program));
    ExecutionTrace compiled;
    compiled.forbid_mir = true;
    WaRng rng(1234);
    {
      ExecutionTraceScope scope(compiled);
      for (double q : {0.7, -0.4}) {
        wa.params_data()[0] = q;
        wa.run_forward_only(EvalState{&rng});
      }
      compiled.check();
    }
    check(compiled.events.empty(),
          "write_array runs without entering the MIR interpreter");
  }
  // One registry entry supplies every hypergeometric_1F0 call without a
  // model-level MIR fallback, with an empty loop and with a full one.
  for (bool empty : {true, false}) {
    auto inputs =
        DataMap::from_json(slurp("tests/fixtures/hypergeometric_1f0.json"));
    if (empty) {
      inputs.set_int("N", 0);
      inputs.set_real_array("offsets", {});
    }
    auto cm =
        compile_model(slurp("tests/fixtures/hypergeometric_1f0.mir"), inputs);
    const auto selected = execution_report(cm);
    check(has(selected, "OP_HYPERGEOMETRIC_1F0"),
          "hypergeometric shared kernel is visible");
    check(has(selected, "\"value_engine\":\"stanlir\""),
          "hypergeometric StanLIR program selection");
    check(has(selected, "closed form"),
          "hypergeometric kernel derivative mechanism is reported");
    check(cm.interpreter_fallbacks.empty() && cm.write_array,
          "hypergeometric model and outputs are compiled");
    Executor executor(std::move(cm.program));
    ExecutionTrace evaluation;
    evaluation.forbid_mir = true;
    {
      ExecutionTraceScope scope(evaluation);
      for (double a : {-0.2, 0.3}) {
        executor.params_data()[0] = a;
        executor.params_data()[1] = 0.1;
        double gradient[2];
        (void)executor.gradient(gradient);
      }
      evaluation.check();
    }
    check(evaluation.events.empty(),
          "hypergeometric changing branches do not enter MIR");
  }
  test_setenv("STANLI_NO_INTERPRETER", "1", 1);
  bool rejected = false;
  try {
    compile_model(source, data);
  } catch (const CompileError&) {
    rejected = true;
  }
  test_unsetenv("STANLI_NO_INTERPRETER");
  check(!rejected,
        "STANLI_NO_INTERPRETER=1 compiles a model whose callbacks lower");
  CompileOptions strict;
  strict.allow_interpreter = false;
  rejected = false;
  try {
    compile_model(source, data, 1, strict);
  } catch (const CompileError&) {
    rejected = true;
  }
  check(!rejected,
        "allow_interpreter=false compiles a model whose callbacks lower");
  test_setenv("STANLI_NO_INTERPRETER", "0", 1);
  rejected = false;
  try {
    compile_model(source, data);
  } catch (const CompileError&) {
    rejected = true;
  }
  test_unsetenv("STANLI_NO_INTERPRETER");
  check(!rejected, "STANLI_NO_INTERPRETER=0 leaves the interpreter allowed");

  // Diagnostics must not alter either selected program or gradient bytes.
  std::vector<std::string> diagnostics;
  set_diagnostic_sink(
      [&](const char* p, size_t n) { diagnostics.emplace_back(p, n); });
  CompileOptions reporting;
  reporting.execution_report = true;
  auto observed = compile_model(source, data, 1, reporting);
  check(!diagnostics.empty() && observed.execution_report,
        "the execution_report option emits a manifest");
  diagnostics.clear();
  test_setenv("STANLI_EXECUTION_REPORT", "1", 1);
  compile_model(source, data);
  test_unsetenv("STANLI_EXECUTION_REPORT");
  set_diagnostic_sink(nullptr);
  if (debug_switches_available())
    check(!diagnostics.empty(), "environment opt-in emits a manifest");
  check(execution_report(observed) == execution_report(model),
        "diagnostics preserve structure");
  Executor a(std::move(model.program)), b(std::move(observed.program));
  for (double q : {-0.2, 0.3}) {
    a.params_data()[0] = b.params_data()[0] = q;
    double da = 0, db = 0;
    const double va = a.gradient(&da), vb = b.gradient(&db);
    check(std::memcmp(&va, &vb, sizeof(double)) == 0 &&
              std::memcmp(&da, &db, sizeof(double)) == 0,
          "tracing preserves values and gradients across changing branches");
  }
  check_site_payload_helpers();
  if (!failures) std::puts("test_execution_report OK");
  return failures ? 1 : 0;
}
