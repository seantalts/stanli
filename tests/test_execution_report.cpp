#include <stanli/execution_report.hpp>
#include <stanli/compile.hpp>
#include <stanli/island.hpp>
#include <stanli/mir_interp.hpp>
#include <stanli/optable.hpp>
#include <stanli/message_sink.hpp>
#include <stanli/wa_interp.hpp>
#include "../runtime/src/rapidjson.hpp"
#include "env_helpers.hpp"
#include "graph_helpers.hpp"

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
rapidjson::Document parse(const std::string& text) {
  rapidjson::Document d;
  d.Parse(text.c_str());
  if (d.HasParseError()) throw std::runtime_error("invalid report JSON");
  return d;
}
bool has(const std::string& text, const char* pattern) {
  return text.find(pattern) != std::string::npos;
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
        MirInterp<double> in(funs, "quoted\"context\n");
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
    std::thread worker([&] { MirInterp<double> in(funs, "other_thread"); });
    worker.join();
    check(outer.events.size() == 1, "thread-local trace isolation");
  }
  MirInterp<double> unobserved(funs, "outside_scope");
  check(outer.events.size() == 1 && inner.events.size() == 1,
        "scope restoration");
  auto escaped = parse(execution_trace_report(outer));
  check(std::string(escaped["interpreter_events"][0]["context"].GetString()) ==
            "quoted\"context\n",
        "JSON escapes diagnostic contexts");

  // A StanLIR region still invokes a taped kernel, whose own derivative
  // mechanism the report names. A value-only copy has no backward consumer.
  const auto softmax_region = [](bool registered_backward) {
    return testutil::make_island({2}, [&](ir::Builder& b,
                                          const std::vector<ir::ValueId>& x) {
      ir::KernelSite site;
      if (!ir::bind_kernel_site(OP_LOG_SOFTMAX, 0, {2}, 2, {}, nullptr, &site))
        std::abort();
      // Metadata belongs to the registered function; a different
      // retained function pointer must not borrow its classification.
      if (!registered_backward) site.backward = nullptr;
      return b.call_kernel(b.add_site(std::move(site)), {x[0]},
                           {ir::Type::vec(2)});
    });
  };
  const auto synthetic_report = [](std::shared_ptr<SlrIsland> region) {
    CompiledModel synthetic;
    int slot = synthetic.graph.add_slot(2, true);
    synthetic.graph.add_op(OP_ISLAND, {slot}, slot);
    synthetic.graph.ops.back().udata = region.get();
    synthetic.graph.udata_pool.push_back(region);
    synthetic.write_array = CompiledModel::WriteArray{};
    synthetic.write_array->graph = synthetic.graph;
    return execution_report(synthetic);
  };
  auto report = parse(synthetic_report(softmax_region(true)));
  auto& selected = report["log_prob"]["operations"][0]["region"];
  check(std::string(selected["value_engine"].GetString()) == "stanlir",
        "StanLIR region engine");
  check(std::string(selected["derivative"].GetString()) == "stanlir_reverse",
        "StanLIR region classification");
  check(std::string(selected["kernel_calls"][0]["derivative"].GetString()) ==
            "nested_tape",
        "StanLIR reverse does not hide taped child");
  auto& wa = report["write_array"]["graph"]["operations"][0]["region"];
  check(std::string(wa["derivative"].GetString()) == "not_used",
        "GQ derivative is unused");
  auto replaced = parse(synthetic_report(softmax_region(false)));
  check(std::string(replaced["log_prob"]["operations"][0]["region"]
                            ["kernel_calls"][0]["derivative"]
                                .GetString()) == "unclassified",
        "retained CALL replacement is not misclassified");

  const std::string source = slurp("tests/fixtures/execution_legacy_ode.mir");
  const auto data = DataMap::from_json("{}");
  ExecutionTrace trace;
  CompiledModel model;
  {
    ExecutionTraceScope scope(trace);
    model = compile_model(source, data);
  }
  std::string reasons;
  for (const auto& reason : model.interpreter_fallbacks) reasons += reason;
  check(has(reasons, "graph_rhs"), "legacy graph RHS fallback is reported");
  check(has(reasons, "region_rhs"), "legacy program RHS fallback is reported");
  auto manifest = execution_report(model, &trace);
  parse(manifest);
  check(has(manifest, "graph_rhs") && has(manifest, "region_rhs"),
        "manifest reaches nested callback sites");
  check(!trace.events.empty(), "preparation interpreter observations captured");
  {
    auto rng_model =
        compile_model(slurp("tests/fixtures/execution_rng.mir"), data);
    check(rng_model.write_array && rng_model.write_array->interp,
          "dynamic-storage RNG fixture retains interpreter");
    check(rng_model.transform_inits && rng_model.transform_inits->interp,
          "initialization fixture retains interpreter");
    if (!rng_model.write_array || !rng_model.write_array->interp ||
        !rng_model.transform_inits || !rng_model.transform_inits->interp)
      return 1;
    ExecutionTrace entries;
    DataMap::Entry rate;
    rate.r = {2.0};
    std::map<std::string, DataMap::Entry> params{{"rate", rate}};
    WaRng rng(1234);
    {
      ExecutionTraceScope scope(entries);
      rng_model.transform_inits->interp->eval(params);
      rng_model.write_array->interp->eval(params, rng);
    }
    check(entries.events.count({"transform_inits", "construction"}) == 1,
          "constrained initialization is observable");
    check(entries.events.count({"write_array", "construction"}) == 1,
          "interpreted RNG execution is observable");
    auto rng_report = parse(execution_report(rng_model));
    check(!rng_report["write_array"].HasMember("graph"),
          "unselected partial GQ graph is not reported as executing");
  }
  // One registry entry supplies ordinary graph calls, retained-loop calls,
  // and register CALL instructions without a model-level MIR fallback.
  for (int mode : {0, 1, 2, 3, 4}) {
    if ((mode == 1 || mode == 2 || mode == 4) && !debug_switches_available())
      continue;
    auto inputs =
        DataMap::from_json(slurp("tests/fixtures/hypergeometric_1f0.json"));
    if (mode == 0) {
      inputs.set_int("N", 0);
      inputs.set_real_array("offsets", {});
    }
    if (mode == 1) test_setenv("STANLI_STRUCTURED_LOOPS", "0", 1);
    if (mode == 2) test_setenv("STANLI_BOUNDED_SPECIALIZATION", "0", 1);
    if (mode == 2 || mode == 4) test_setenv("STANLI_REGION_MAP", "0", 1);
    auto cm =
        compile_model(slurp("tests/fixtures/hypergeometric_1f0.mir"), inputs);
    if (mode == 1) test_unsetenv("STANLI_STRUCTURED_LOOPS");
    if (mode == 2) test_unsetenv("STANLI_BOUNDED_SPECIALIZATION");
    if (mode == 2 || mode == 4) test_unsetenv("STANLI_REGION_MAP");
    const auto selected = execution_report(cm);
    check(has(selected, "OP_HYPERGEOMETRIC_1F0"),
          "hypergeometric shared kernel is visible");
    check(has(selected, "structured_loop") == (mode == 2 || mode == 4),
          "hypergeometric retained-loop selection");
    check(has(selected, "OP_REGION_MAP") == (mode == 1 || mode == 3),
          "hypergeometric region map selection");
    if (mode == 1)
      check(has(selected, "\"value_engine\":\"stanlir\""),
            "hypergeometric runtime StanLIR region selection");
    check(has(selected, "nested_tape"),
          "hypergeometric upstream derivative tape is reported");
    check(cm.interpreter_fallbacks.empty() && cm.write_array &&
              !cm.write_array->interp,
          "hypergeometric model and outputs are compiled");
    Executor executor(std::move(cm.graph));
    cm.bind(executor);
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
  } catch (const CompileError& e) {
    rejected = has(e.what(), "graph_rhs") && has(e.what(), "region_rhs");
  }
  test_unsetenv("STANLI_NO_INTERPRETER");
  check(rejected,
        "legacy callback notes participate in existing refusal policy");
  CompileOptions strict;
  strict.allow_interpreter = false;
  rejected = false;
  try {
    compile_model(source, data, 1, strict);
  } catch (const CompileError& e) {
    rejected = has(e.what(), "graph_rhs");
  }
  check(rejected, "allow_interpreter=false refuses interpreter fallbacks");
  test_setenv("STANLI_NO_INTERPRETER", "0", 1);
  rejected = false;
  try {
    compile_model(source, data);
  } catch (const CompileError&) {
    rejected = true;
  }
  test_unsetenv("STANLI_NO_INTERPRETER");
  check(!rejected, "STANLI_NO_INTERPRETER=0 leaves the interpreter allowed");

  // Diagnostics must not alter either selected graph or gradient bytes.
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
  Executor a(std::move(model.graph)), b(std::move(observed.graph));
  model.bind(a);
  observed.bind(b);
  for (double q : {-0.2, 0.3}) {
    a.params_data()[0] = b.params_data()[0] = q;
    double da = 0, db = 0;
    const double va = a.gradient(&da), vb = b.gradient(&db);
    check(std::memcmp(&va, &vb, sizeof(double)) == 0 &&
              std::memcmp(&da, &db, sizeof(double)) == 0,
          "tracing preserves values and gradients across changing branches");
  }
  if (!failures) std::puts("test_execution_report OK");
  return failures ? 1 : 0;
}
