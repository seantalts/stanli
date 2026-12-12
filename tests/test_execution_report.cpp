#include <stanli/execution_report.hpp>
#include <stanli/compile.hpp>
#include <stanli/mir_interp.hpp>
#include <stanli/optable.hpp>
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

  // A StanLIR program still invokes a taped kernel, whose own derivative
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
            "nested_tape",
        "StanLIR reverse does not hide taped child");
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
    check(has(selected, "nested_tape"),
          "hypergeometric upstream derivative tape is reported");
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
  if (!failures) std::puts("test_execution_report OK");
  return failures ? 1 : 0;
}
