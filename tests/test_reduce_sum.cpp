// reduce_sum's serial lowering.
//
// Stan Math without STAN_THREADS makes exactly one call over the whole slice
// and returns zero for an empty one (prim/functor/reduce_sum.hpp), so stanli
// lowers reduce_sum to that same single call. That is not an approximation to
// be reconciled later: it agrees with default CmdStan term for term. This
// test pins the three things a successful compile would not catch.
//
// 1. The rewritten call is BITWISE the same terms written without
//    reduce_sum. A tolerance here would hide a real change of partition.
// 2. propto rides on the functor's spelling. `partial_sum_lupdf` and
//    `partial_sum_lpdf` name one definition, and only the `_lupdf` form may
//    drop normal's normalizing constant -- the reference for that is the
//    generated rsfunctor's propto__ argument in CmdStan. Getting it
//    backwards still compiles, still samples, and is silently the wrong
//    density. Check (1) covers this because reduce_sum_equiv.stan spells
//    each term's normalization out, so the two models can only agree if
//    both spellings lowered the way CmdStan reads them.
// 3. An empty slice never lowers its callee. The fixture's callee rejects,
//    so a lowering that reached it leaves the callee's reject message in
//    the StanLIR program.
#include "expect.hpp"
#include "lowering_digest.hpp"
#include "oplist.hpp"

#include <stanli/compile.hpp>
#include <stanli/message_sink.hpp>
#include <stanli/optable.hpp>
#include <stanli/reduce_sum.hpp>
#include <stanli/stanlir.hpp>
#include <stanli/stanlir_builder.hpp>
#include <stanli/stanlir_core.hpp>
#include <stanli/stanlir_jit_runner.hpp>
#include <stanli/stanlir_kernels.hpp>

#include <stanli/stanlir.hpp>
#include <stanli/nuts.hpp>
#include <thread>
#include <atomic>
#include <functional>

#include <cmath>
#include <algorithm>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

// The same deterministic walk stanli_check uses, so a failure here can be
// reproduced from the command line against the same fixture.
double eval_point(int64_t i) {
  return 0.1 + 0.05 * (double)(i % 7) - 0.15 * (double)(i % 3);
}

struct Run {
  double lp = 0;
  std::vector<double> grad;
};

Run evaluate(stanli::CompiledModel& cm) {
  using namespace stanli;
  Executor ex(std::move(cm.program));
  const int64_t n = ex.n_params();
  Run run;
  run.grad.assign((size_t)n, 0.0);
  for (int64_t i = 0; i < n; ++i) ex.params_data()[i] = eval_point(i);
  run.lp = ex.gradient(run.grad.data());
  return run;
}

// The reduce_sum calls that run as an OP_REDUCE_SUM kernel over chunk
// programs.
int retained(const stanli::CompiledModel& cm) {
  return int(cm.reduce_sum_chunks.size());
}

// Messages that contain `text`, in the program's module and in the child
// programs of its reduce_sum calls. A Reject keeps its text in
// Module::messages (the template's chunks joined), so a lowered reject
// statement shows up here.
int count_messages(const stanli::ir::StanLirProgram& p,
                   const std::string& text) {
  if (!p.module) return 0;
  int n = 0;
  for (const std::string& m : p.module->messages)
    if (m.find(text) != std::string::npos) ++n;
  for (const stanli::ir::KernelSite& site : p.module->sites) {
    if (site.opcode != stanli::OP_REDUCE_SUM || !site.udata) continue;
    const auto& spec =
        *static_cast<const stanli::ReduceSumSpec*>(site.udata.get());
    for (const auto& child : spec.children)
      if (child.program) n += count_messages(*child.program, text);
  }
  return n;
}
int count_messages(const stanli::ModelProgram& mp, const std::string& text) {
  return mp.program ? count_messages(*mp.program, text) : 0;
}

void argument_evaluation(bool parallel = false) {
  using namespace stanli;
  const std::string mir = slurp("tests/fixtures/reduce_sum_arguments.mir");
  for (int in_td : {0, 1})
    for (int n : {0, 2})
      for (int grain : {0, 1})
        for (int refuse : {0, 1}) {
          const std::string tag = "arguments td=" + std::to_string(in_td) +
                                  " n=" + std::to_string(n) +
                                  " grain=" + std::to_string(grain) +
                                  " refuse=" + std::to_string(refuse);
          DataMap data =
              DataMap::from_json("{\"N\":" + std::to_string(n) +
                                 ",\"y\":" + (n == 0 ? "[]" : "[0.5,-0.2]") +
                                 ",\"grainsize\":" + std::to_string(grain) +
                                 ",\"refuse\":" + std::to_string(refuse) +
                                 ",\"in_td\":" + std::to_string(in_td) + "}");
          std::vector<std::string> lines;
          std::string error;
          bool evaluating = false;
          bool domain_error = false;
          set_message_sink([&](const char* text, size_t len) {
            lines.emplace_back(text, len);
          });
          try {
            CompileOptions options;
            options.reduce_sum_threads = parallel ? 4 : 1;
            options.reduce_sum_min_chunk_ns = 0;
            CompiledModel cm = compile_model(mir, data, 1, options);
            if (!in_td)
              expect_true(tag + " no effects while lowering", lines.empty());
            Executor ex(std::move(cm.program));
            ex.params_data()[0] = 0.25;
            double grad;
            evaluating = true;
            expect_true(tag + " finite lp", std::isfinite(ex.gradient(&grad)));
            if (!in_td) {
              const auto first = lines;
              lines.clear();
              ex.gradient(&grad);
              expect_true(tag + " effects once per evaluation", lines == first);
            }
          } catch (const std::domain_error& e) {
            domain_error = true;
            error = e.what();
          } catch (const std::exception& e) {
            error = e.what();
          }
          set_message_sink(nullptr);
          expect_true(tag + " rejection",
                      !error.empty() == (grain == 0 || refuse));
          if (!error.empty()) {
            expect_true(tag + " error: " + error,
                        error.find(refuse ? "shared argument rejected"
                                          : "grainsize") != std::string::npos);
            expect_true(tag + " correct execution phase", evaluating == !in_td);
            if (!in_td)
              expect_true(tag + " runtime domain_error", domain_error);
          }
          // C++ leaves argument order unspecified; require both evaluations
          // exactly once before entering the partial-sum body or validating.
          expect_true(tag + " grain evaluated once",
                      std::count(lines.begin(), lines.end(),
                                 "grain=" + std::to_string(grain)) == 1);
          expect_true(
              tag + " shared evaluated once",
              std::count(lines.begin(), lines.end(), "shared=0.25") == 1);
          const bool body_runs = n > 0 && grain > 0 && !refuse;
          expect_true(tag + " partial body only when required",
                      lines.size() == (body_runs ? 3u : 2u));
          if (body_runs && !lines.empty())
            expect_true(tag + " whole-slice bounds",
                        lines.back() == "partial bounds=1:2");
        }
}

void shapes_and_overloads(bool parallel = false) {
  using namespace stanli;
  CompileOptions options;
  options.reduce_sum_threads = parallel ? 4 : 1;
  options.reduce_sum_min_chunk_ns = 0;
  CompiledModel cm = compile_model(
      slurp("tests/fixtures/reduce_sum_shapes.mir"), DataMap{}, 1, options);
  if (parallel && thread_safe_build())
    expect_true("nested outer reduction retained", retained(cm) == 2);
  Executor ex(std::move(cm.program));
  expect_true("shape fixture parameter count", ex.n_params() == 4);
  if (ex.n_params() != 4) return;
  for (double scale : {-0.5, 0.0, 1.3}) {
    double total = 0;
    for (int i = 0; i < 4; ++i) {
      ex.params_data()[i] = scale * (i + 1);
      if (i < 3) total += ex.params_data()[i];
    }
    const double b = ex.params_data()[3];
    double grad[4];
    const double lp = ex.gradient(grad);
    // The independent polynomial oracle is 3*b*sum(z) + 6*b. The tiny
    // absolute tolerance allows the different addition groupings only.
    expect_true("nested/overloaded lp",
                std::abs(lp - b * (3 * total + 6)) < 1e-12);
    for (int i = 0; i < 3; ++i)
      expect_true("active sliced gradient", std::abs(grad[i] - 3 * b) < 1e-12);
    expect_true("shared gradient", std::abs(grad[3] - (3 * total + 6)) < 1e-12);
  }
}

void native_review_regressions() {
  using namespace stanli;
  if (!thread_safe_build()) return;
  CompileOptions options;
  options.reduce_sum_threads = 4;
  options.reduce_sum_min_chunk_ns = 0;
  ReduceExecutionContext team(4);
  const auto discrete = slurp("tests/fixtures/reduce_sum_native_discrete.mir");
  auto data = DataMap::from_json("{\"N\":7,\"y\":[0,1,2,3,4,5,6]}");
  auto cm = compile_model(discrete, data, 1, options);
  expect_true("integer density two retained sites", retained(cm) == 2);
  Executor ex(std::move(cm.program));
  ex.set_reduce_context(&team);
  for (double b : {-1.3, 0., .8}) {
    std::vector<std::string> messages;
    set_message_sink(
        [&](const char* p, size_t n) { messages.emplace_back(p, n); });
    ex.params_data()[0] = b;
    double grad;
    const double lp = ex.gradient(&grad);
    set_message_sink(nullptr);
    expect_true("accepted callback argument effects once",
                messages == std::vector<std::string>{"shared argument"});
    double normalizer = 0;
    for (int y = 0; y < 7; ++y) normalizer += std::lgamma(y + 1);
    const double expected =
        -.5 * b * b + 2 * (21 * b - 7 * std::exp(b)) - normalizer;
    expect_true("integer normalized/propto oracle lp",
                std::abs(lp - expected) < 1e-11);
    expect_true("integer normalized/propto oracle gradient",
                std::abs(grad - (-b + 2 * (21 - 7 * std::exp(b)))) < 1e-11);
  }
  const auto bounded = slurp("tests/fixtures/reduce_sum_native_bounded.mir");
  auto bc = compile_model(bounded, data, 1, options);
  expect_true("bounded specialization retains threading option",
              retained(bc) == 1);
  Executor be(std::move(bc.program));
  be.set_reduce_context(&team);
  be.params_data()[0] = .2;
  double grad;
  expect_true(
      "bounded reduction oracle lp",
      std::abs(be.gradient(&grad) - (-.5 * 1.4 * 1.4 + 21 * .2)) < 1e-12);
  expect_true("bounded reduction oracle grad",
              std::abs(grad - (-49 * .2 + 21)) < 1e-12);
  // A forced chunk budget refusal must remain visible to callers.
  options.reduce_sum_max_chunks = 1;
  auto refused = compile_model(bounded, data, 1, options);
  expect_true("budget refusal is reported",
              !refused.reduce_sum_fallbacks.empty());
  expect_true("budget refusal is serial", retained(refused) == 0);
}

void native_lifecycle() {
  using namespace stanli;
  if (!thread_safe_build()) return;
  ReduceExecutionContext team(4);
  struct Jobs {
    std::atomic<int> completed{0};
  } jobs;
  bool threw = false;
  try {
    team.run(13, &jobs, [](void* state, size_t i) {
      ++static_cast<Jobs*>(state)->completed;
      if (i == 2 || i == 9) throw std::domain_error(std::to_string(i));
    });
  } catch (const std::domain_error& e) {
    threw = std::string(e.what()) == "2";
  }
  expect_true("team drains and selects first error",
              threw && jobs.completed == 13);
  threw = false;
  try {
    team.run(1, &team, [](void* state, size_t) {
      static_cast<ReduceExecutionContext*>(state)->run(0, nullptr, nullptr);
    });
  } catch (const std::logic_error&) {
    threw = true;
  }
  expect_true("team rejects reentry", threw);
  team.run(0, nullptr, nullptr);
  DataMap data;
  data.set_int("N", 257);
  data.set_int("P", 3);
  data.set_int("active_slice", 0);
  data.set_int("kind", 1);
  data.set_int("chunk", 0);
  data.set_int("start", 1);
  data.set_int("end", 257);
  data.set_real_array("x", std::vector<double>(257, .1));
  data.set_real_array("y", std::vector<double>(257, .3));
  CompileOptions options;
  options.reduce_sum_threads = 4;
  options.reduce_sum_min_chunk_ns = 0;
  auto cm = compile_model(slurp("tests/fixtures/reduce_sum_parallel_probe.mir"),
                          data, 1, options);
  Executor ex(std::move(cm.program));
  ex.set_reduce_context(&team);
  double grad[3];
  std::fill_n(ex.params_data(), 3, .1);
  const double good = ex.gradient(grad);
  ex.params_data()[1] = -1000;
  threw = false;
  try {
    ex.gradient(grad);
  } catch (const std::domain_error&) {
    threw = true;
  }
  expect_true("worker domain error reaches caller", threw);
  threw = false;
  try {
    ex.reverse(grad, 1);
  } catch (const std::logic_error&) {
    threw = true;
  }
  expect_true("failed forward cannot reverse", threw);
  ex.params_data()[1] = .1;
  expect_true("worker recovery", ex.gradient(grad) == good);
  Executor clone(ex);
  ReduceExecutionContext other(2);
  clone.set_reduce_context(&other);
  std::atomic<bool> same{true};
  auto stress = [&](Executor& executor) {
    double gradient[3];
    for (int i = 0; i < 500; ++i)
      if (executor.gradient(gradient) != good) same = false;
  };
  std::thread a([&] { stress(ex); }), b([&] { stress(clone); });
  a.join();
  b.join();
  expect_true("concurrent chains retain private state", same);
  NutsConfig config;
  config.warmup = 10;
  config.samples = 10;
  config.max_depth = 3;
  auto sequential = run_nuts_chains({&ex, &clone}, config, 1);
  auto parallel = run_nuts_chains({&ex, &clone}, config, 2);
  for (size_t i = 0; i < 2; ++i) {
    expect_true("threaded NUTS succeeds",
                sequential[i].error.empty() && parallel[i].error.empty());
    expect_true("threaded NUTS repeatability",
                sequential[i].draws == parallel[i].draws);
    expect_true("threaded NUTS draw count", parallel[i].draws.size() == 10);
  }
}

void native_corners() {
  using namespace stanli;
  if (!thread_safe_build()) return;
  const auto mir = slurp("tests/fixtures/reduce_sum_native.mir");
  CompileOptions options;
  options.reduce_sum_threads = 4;
  options.reduce_sum_min_chunk_ns = 0;
  ReduceExecutionContext team(4);
  for (int fixed : {0, 1})
    for (int dynamic : {0, 1})
      for (int grain : {1, 4, 20}) {
        auto data = DataMap::from_json(
            "{\"N\":13,\"grain\":" + std::to_string(grain) +
            ",\"fixed_partition\":" + std::to_string(fixed) +
            ",\"dynamic_index\":" + std::to_string(dynamic) + "}");
        auto cm = compile_model(mir, data, 1, options);
        auto ref = compile_model(mir, data);
        // A chunk program indexes with runtime values too, so only a
        // grainsize that selects one chunk keeps the serial call.
        const bool kept = grain < 13;
        expect_true("corners retain/refuse", retained(cm) == int(kept));
        if (!kept) {
          expect_true("refusal reason is reported",
                      !cm.reduce_sum_fallbacks.empty());
          expect_true("refusal preserves the program",
                      lowering_digest::program_hash(cm.program) ==
                          lowering_digest::program_hash(ref.program));
        }
        Executor ex(std::move(cm.program)), reference(std::move(ref.program));
        ex.set_reduce_context(&team);
        std::vector<double> got(ex.n_params()), want(ex.n_params());
        for (double scale : {-0.7, 0.0, .3}) {
          double zsum = 0, bsum = 0, coefficient = 0;
          for (int i = 0; i < ex.n_params(); ++i) {
            const double value = scale + .02 * i;
            ex.params_data()[i] = reference.params_data()[i] = value;
            if (i < 13)
              zsum += value;
            else {
              bsum += value;
              coefficient += (i < 19 ? 3 : 2) * value;
            }
          }
          const double actual = ex.gradient(got.data());
          const double expected = reference.gradient(want.data());
          expect_true(
              "nonlinear parent lp",
              std::abs(actual - expected) < 1e-10 * (1 + std::abs(expected)));
          for (size_t i = 0; i < got.size(); ++i)
            expect_true(
                "nonlinear parent grad",
                std::abs(got[i] - want[i]) < 1e-10 * (1 + std::abs(want[i])));
          if (!dynamic) {
            const double r = zsum * coefficient;
            expect_true("polynomial oracle lp",
                        std::abs(actual - (-.5 * r * r + zsum + bsum)) <
                            1e-10 * (1 + r * r));
            for (size_t i = 0; i < got.size(); ++i) {
              const double oracle =
                  1 - r * (i < 13 ? coefficient : zsum * (i < 19 ? 3 : 2));
              expect_true(
                  "polynomial oracle grad",
                  std::abs(got[i] - oracle) < 1e-10 * (1 + std::abs(oracle)));
            }
          }
          const auto first = got;
          for (int repeat = 0; repeat < 10; ++repeat)
            expect_true("partition repeatability",
                        ex.gradient(got.data()) == actual && got == first);
        }
      }
  // Existing normalized/propto spellings and transformed-data behavior.
  auto data = DataMap::from_json_file("tests/fixtures/reduce_sum.json");
  auto cm =
      compile_model(slurp("tests/fixtures/reduce_sum.mir"), data, 1, options);
  expect_true("propto retained calls", retained(cm) > 0);
  auto serial = compile_model(slurp("tests/fixtures/reduce_sum.mir"), data);
  const auto got = evaluate(cm), want = evaluate(serial);
  expect_true("parallel propto lp",
              std::abs(got.lp - want.lp) < 1e-10 * (1 + std::abs(want.lp)));
  for (size_t i = 0; i < got.grad.size(); ++i)
    expect_true("parallel propto gradient",
                std::abs(got.grad[i] - want.grad[i]) <
                    1e-10 * (1 + std::abs(want.grad[i])));
}

void native_parallel() {
  using namespace stanli;
  if (!thread_safe_build()) return;
  const auto mir = slurp("tests/fixtures/reduce_sum_parallel_probe.mir");
  for (int n : {0, 1, 7, 257})
    for (int active : {0, 1})
      for (int kind : {0, 1}) {
        std::ostringstream json;
        json << "{\"N\":" << n << ",\"P\":4,\"active_slice\":" << active
             << ",\"kind\":" << kind
             << ",\"chunk\":0,\"start\":1,\"end\":" << n;
        for (auto name : {"x", "y"}) {
          json << ",\"" << name << "\":[";
          for (int i = 0; i < n; ++i) json << (i ? "," : "") << eval_point(i);
          json << "]";
        }
        json << "}";
        auto data = DataMap::from_json(json.str());
        CompileOptions options;
        options.reduce_sum_threads = 4;
        options.reduce_sum_min_chunk_ns = 0;
        auto cm = compile_model(mir, data, 1, options);
        expect_true("native retained opcode n=" + std::to_string(n),
                    retained(cm) == (n > 1 ? 1 : 0));
        auto serial = compile_model(mir, data);
        Executor reference(std::move(serial.program));
        Executor ex(std::move(cm.program));
        ReduceExecutionContext team(4);
        ex.set_reduce_context(&team);
        Executor clone(ex);
        ReduceExecutionContext clone_team(2);
        clone.set_reduce_context(&clone_team);
        std::vector<double> expected(ex.n_params()), got(ex.n_params());
        for (int point = 0; point < 4; ++point) {
          for (int i = 0; i < ex.n_params(); ++i)
            ex.params_data()[i] = reference.params_data()[i] =
                clone.params_data()[i] = eval_point(i + point) + .03 * point;
          const double lp = reference.gradient(expected.data());
          for (auto* candidate : {&ex, &clone}) {
            const double actual = candidate->gradient(got.data());
            expect_true("native lp",
                        std::abs(actual - lp) < 1e-10 * (1 + std::abs(lp)));
            for (size_t i = 0; i < got.size(); ++i)
              expect_true("native gradient " + std::to_string(i),
                          std::abs(got[i] - expected[i]) <
                              1e-10 * (1 + std::abs(expected[i])));
            expect_true("native value-only",
                        candidate->forward_value_only() == actual);
            bool refused = false;
            try {
              candidate->reverse(got.data(), 1);
            } catch (const std::logic_error&) {
              refused = true;
            }
            expect_true("value-only invalidates reverse", refused);
            candidate->forward();
            candidate->reverse(got.data(), -0.37);
            for (size_t i = 0; i < got.size(); ++i)
              expect_true("native seeded reverse",
                          std::abs(got[i] + .37 * expected[i]) <
                              1e-10 * (1 + std::abs(expected[i])));
            refused = false;
            try {
              candidate->reverse(got.data(), 1);
            } catch (const std::logic_error&) {
              refused = true;
            }
            expect_true("reverse consumes forward", refused);
            candidate->forward();
            candidate->reverse(got.data(), 0.0);
            expect_true("zero seed clears every gradient",
                        std::all_of(got.begin(), got.end(),
                                    [](double value) { return value == 0.0; }));
          }
        }
      }
}

std::string region_map_data(int chunk, int lo, int hi, int n = 256) {
  std::ostringstream json;
  json << "{\"N\":" << n << ",\"chunk\":" << chunk << ",\"lo\":" << lo
       << ",\"hi\":" << hi << ",\"y\":[";
  for (int i = 0; i < n; ++i)
    json << (i ? "," : "") << std::sin(0.31 * i) - 0.4 + 0.01 * i;
  json << "],\"x\":[";
  for (int i = 0; i < n; ++i)
    json << (i ? "," : "") << -2.0 + 4.0 * i / (n - 1.0);
  json << "]}";
  return json.str();
}

Run evaluate_region_map(stanli::Executor& ex, int point) {
  Run run;
  run.grad.assign((size_t)ex.n_params(), 0.0);
  ex.params_data()[0] = 0.8 - 0.1 * point;
  ex.params_data()[1] = -0.3 + 0.2 * point;
  run.lp = ex.gradient(run.grad.data());
  return run;
}

void native_region_map() {
  using namespace stanli;
  if (!thread_safe_build()) return;
  const auto mir = slurp("tests/fixtures/reduce_sum_region_map.mir");
  const auto whole = DataMap::from_json(region_map_data(0, 1, 256));
  CompileOptions options;
  options.reduce_sum_min_chunk_ns = 0;
  options.reduce_sum_threads = 4;
  auto cm = compile_model(mir, whole, 1, options);
  expect_true("region-map body retains one reduction", retained(cm) == 1);
  std::string reasons;
  for (const auto& reason : cm.reduce_sum_fallbacks) reasons += " " + reason;
  expect_true("region-map body has no fallback:" + reasons,
              cm.reduce_sum_fallbacks.empty());
  // The partition depends on the slice and grainsize, not on the thread
  // count: 256 elements at grainsize 1 fill the 32-chunk cap.
  expect_true("thirty-two children",
              cm.reduce_sum_chunks == std::vector<int64_t>{32});

  auto serial = compile_model(mir, whole);
  Executor reference(std::move(serial.program));
  Executor plain(std::move(cm.program));
  Executor attached(plain), clone(plain);
  ReduceExecutionContext team(4), small(2), clone_team(3);
  attached.set_reduce_context(&team);
  clone.set_reduce_context(&clone_team);
  for (int point = 0; point < 3; ++point) {
    const Run want = evaluate_region_map(reference, point);
    const Run base = evaluate_region_map(plain, point);
    expect_true("region-map lp matches the whole slice",
                std::abs(base.lp - want.lp) < 1e-10 * (1 + std::abs(want.lp)));
    for (size_t i = 0; i < base.grad.size(); ++i)
      expect_true("region-map gradient matches the whole slice",
                  std::abs(base.grad[i] - want.grad[i]) <
                      1e-10 * (1 + std::abs(want.grad[i])));
    for (auto* candidate : {&attached, &clone}) {
      const Run got = evaluate_region_map(*candidate, point);
      expect_true("team attached is bitwise equal to no team",
                  got.lp == base.lp && got.grad == base.grad);
    }
    attached.set_reduce_context(&small);
    const Run fewer = evaluate_region_map(attached, point);
    attached.set_reduce_context(&team);
    expect_true("team size does not change the result",
                fewer.lp == base.lp && fewer.grad == base.grad);
  }

  Executor first(plain), second(plain);
  ReduceExecutionContext first_team(4), second_team(2);
  first.set_reduce_context(&first_team);
  second.set_reduce_context(&second_team);
  std::vector<Run> expected;
  for (int point = 0; point < 3; ++point)
    expected.push_back(evaluate_region_map(plain, point));
  std::atomic<bool> chains_agree{true};
  const auto chain = [&](Executor& executor) {
    for (int repeat = 0; repeat < 100; ++repeat)
      for (int point = 0; point < 3; ++point) {
        const Run got = evaluate_region_map(executor, point);
        if (got.lp != expected[point].lp || got.grad != expected[point].grad)
          chains_agree = false;
      }
  };
  std::thread chain_a(chain, std::ref(first)), chain_b(chain, std::ref(second));
  chain_a.join();
  chain_b.join();
  expect_true("concurrent clones share data and agree bitwise", chains_agree);

  options.reduce_sum_max_chunks = 2;
  auto halves = compile_model(mir, whole, 1, options);
  expect_true("two-chunk region-map reduction", retained(halves) == 1);
  Executor split(std::move(halves.program));
  ReduceExecutionContext pair(2);
  split.set_reduce_context(&pair);
  auto lower =
      compile_model(mir, DataMap::from_json(region_map_data(1, 1, 128)));
  auto upper =
      compile_model(mir, DataMap::from_json(region_map_data(1, 129, 256)));
  Executor lower_ex(std::move(lower.program)),
      upper_ex(std::move(upper.program));
  for (int point = 0; point < 3; ++point) {
    const Run got = evaluate_region_map(split, point);
    const Run a = evaluate_region_map(lower_ex, point);
    const Run b = evaluate_region_map(upper_ex, point);
    expect_true("child values are the serial chunk calls",
                got.lp == a.lp + b.lp);
    for (size_t i = 0; i < got.grad.size(); ++i)
      expect_true("child gradients are the serial chunk calls",
                  got.grad[i] == a.grad[i] + b.grad[i]);
  }
}

// A callback that fills a local array element by element writes only
// storage that belongs to its own child program, so children can run
// concurrently.
void native_local_store() {
  using namespace stanli;
  if (!thread_safe_build()) return;
  const auto mir = slurp("tests/fixtures/reduce_sum_local_store.mir");
  const auto data =
      DataMap::from_json_file("tests/fixtures/reduce_sum_local_store.json");
  CompileOptions options;
  options.reduce_sum_min_chunk_ns = 0;
  options.reduce_sum_threads = 4;
  auto cm = compile_model(mir, data, 1, options);
  std::string reasons;
  for (const auto& reason : cm.reduce_sum_fallbacks) reasons += " " + reason;
  expect_true("local-store callback retains one reduction:" + reasons,
              retained(cm) == 1 && cm.reduce_sum_fallbacks.empty());
  auto serial = compile_model(mir, data);
  Executor reference(std::move(serial.program));
  Executor plain(std::move(cm.program));
  Executor first(plain), second(plain);
  ReduceExecutionContext first_team(4), second_team(4);
  first.set_reduce_context(&first_team);
  second.set_reduce_context(&second_team);
  const auto evaluate_at = [](Executor& ex, int point) {
    Run run;
    run.grad.assign((size_t)ex.n_params(), 0.0);
    for (int64_t i = 0; i < ex.n_params(); ++i)
      ex.params_data()[i] = 0.5 * std::sin(double(i + 7 * point));
    run.lp = ex.gradient(run.grad.data());
    return run;
  };
  std::vector<Run> expected;
  for (int point = 0; point < 3; ++point) {
    const Run want = evaluate_at(reference, point);
    const Run got = evaluate_at(first, point);
    expect_true("local-store lp matches the whole slice",
                std::abs(got.lp - want.lp) < 1e-10 * (1 + std::abs(want.lp)));
    for (size_t i = 0; i < got.grad.size(); ++i)
      expect_true("local-store gradient matches the whole slice",
                  std::abs(got.grad[i] - want.grad[i]) <
                      1e-10 * (1 + std::abs(want.grad[i])));
    expected.push_back(got);
  }
  std::atomic<bool> chains_agree{true};
  const auto chain = [&](Executor& executor) {
    for (int repeat = 0; repeat < 50; ++repeat)
      for (int point = 0; point < 3; ++point) {
        const Run got = evaluate_at(executor, point);
        if (got.lp != expected[point].lp || got.grad != expected[point].grad)
          chains_agree = false;
      }
  };
  std::thread chain_a(chain, std::ref(first)), chain_b(chain, std::ref(second));
  chain_a.join();
  chain_b.join();
  expect_true("repeated and concurrent local-store evaluations agree bitwise",
              chains_agree);
}

void serial_notice() {
  using namespace stanli;
  if (!thread_safe_build()) return;
  const auto mir = slurp("tests/fixtures/reduce_sum_region_map.mir");
  CompileOptions options;
  auto quiet = compile_model(
      mir, DataMap::from_json(region_map_data(0, 1, 256)), 1, options);
  expect_true("a slice with little work gets no notice",
              quiet.reduce_sum_notice.empty());
  auto noted = compile_model(
      mir, DataMap::from_json(region_map_data(0, 1, 100000, 100000)), 1,
      options);
  expect_true(
      "a serial reduce_sum that could thread says so",
      noted.reduce_sum_notice.find("100000 elements") != std::string::npos);
  options.reduce_sum_threads = 4;
  auto threaded = compile_model(
      mir, DataMap::from_json(region_map_data(0, 1, 100000, 100000)), 1,
      options);
  expect_true("a threaded compile has no serial notice",
              threaded.reduce_sum_notice.empty());
  options.reduce_sum_threads = 1;
  auto direct = compile_model(
      mir, DataMap::from_json(region_map_data(1, 1, 256)), 1, options);
  expect_true("no notice without a reduce_sum",
              direct.reduce_sum_notice.empty());
}

int retained_children(const stanli::CompiledModel& cm) {
  return cm.reduce_sum_chunks.empty() ? 0 : int(cm.reduce_sum_chunks[0]);
}

void work_cutoff() {
  using namespace stanli;
  if (!thread_safe_build()) return;
  const auto mir = slurp("tests/fixtures/reduce_sum_region_map.mir");
  CompileOptions options;
  options.reduce_sum_threads = 4;
  const auto compile = [&](int n) {
    return compile_model(mir, DataMap::from_json(region_map_data(0, 1, n, n)),
                         1, options);
  };
  // The thread count never changes the partition, so draws stay the same
  // across threads_per_chain.
  for (int n : {256, 8000, 100000}) {
    std::vector<int> counts;
    for (int t : {1, 2, 4, 8}) {
      options.reduce_sum_threads = t;
      counts.push_back(retained_children(compile(n)));
    }
    expect_true("chunk count does not depend on the thread count",
                std::adjacent_find(counts.begin(), counts.end(),
                                   std::not_equal_to<int>()) == counts.end());
  }
  options.reduce_sum_threads = 4;
  auto tiny = compile(256);
  expect_true("little work stays serial", retained_children(tiny) == 0);
  expect_true("the refusal names the work estimate",
              !tiny.reduce_sum_fallbacks.empty() &&
                  tiny.reduce_sum_fallbacks[0].find("estimated work") !=
                      std::string::npos);
  auto some = compile(8000);
  const int some_chunks = retained_children(some);
  expect_true("moderate work uses a few chunks",
              some_chunks >= 2 && some_chunks <= 8);
  // 100000 elements need at least ceil(100000 / 4096) = 25 chunks; the work
  // estimate allows a few more.
  auto plenty = compile(100000);
  const int many = retained_children(plenty);
  expect_true("plenty of work uses many bounded chunks",
              many >= 25 && many <= 32);
  options.reduce_sum_min_chunk_ns = 0;
  expect_true("no minimum gives the full 32-chunk partition",
              retained_children(compile(256)) == 32);
}

void region_map_domain_error() {
  using namespace stanli;
  if (!thread_safe_build()) return;
  const auto mir = slurp("tests/fixtures/reduce_sum_region_map_domain.mir");
  const auto data = DataMap::from_json(region_map_data(0, 1, 256));
  CompileOptions options;
  options.reduce_sum_min_chunk_ns = 0;
  options.reduce_sum_threads = 4;
  auto cm = compile_model(mir, data, 1, options);
  auto serial = compile_model(mir, data);
  expect_true("domain fixture retains the reduction",
              retained(cm) == 1 && cm.reduce_sum_fallbacks.empty());
  Executor reference(std::move(serial.program));
  Executor ex(std::move(cm.program));
  ReduceExecutionContext team(4);
  ex.set_reduce_context(&team);
  Executor plain(ex);
  const auto set_point = [](Executor& e, double scale) {
    e.params_data()[0] = 0.8;
    e.params_data()[1] = -0.3;
    e.params_data()[2] = scale;
  };
  const auto message = [](Executor& e) {
    std::vector<double> grad(3);
    try {
      e.gradient(grad.data());
    } catch (const std::domain_error& error) {
      return std::string(error.what());
    }
    return std::string();
  };
  set_point(reference, 100.0);
  set_point(ex, 100.0);
  set_point(plain, 100.0);
  std::vector<double> want(3), got(3);
  const double good = reference.gradient(want.data());
  expect_true(
      "retained lp before the error",
      std::abs(ex.gradient(got.data()) - good) < 1e-10 * (1 + std::abs(good)));
  for (double scale : {1.7, 2.3}) {
    set_point(reference, scale);
    set_point(ex, scale);
    set_point(plain, scale);
    const std::string expected = message(reference);
    expect_true("whole-slice call rejects", !expected.empty());
    expect_true("worker error is the first in chunk order",
                message(ex) == expected);
    expect_true("no team gives the same error", message(plain) == expected);
  }
  set_point(ex, 100.0);
  set_point(plain, 100.0);
  expect_true("gradient recovers after a worker error",
              ex.gradient(got.data()) == plain.gradient(want.data()));
  expect_true("recovered gradient is finite", std::isfinite(got[0]));
}

std::string inplace_data(int n, int direct) {
  std::ostringstream json;
  json << "{\"N\":" << n << ",\"N_1\":5,\"direct\":" << direct;
  const auto vec = [&](const char* name, double shift) {
    json << ",\"" << name << "\":[";
    for (int i = 0; i < n; ++i)
      json << (i ? "," : "") << std::cos(shift + 1.1 * i);
    json << "]";
  };
  vec("Y", 0.2);
  vec("Z_1_1", 0.0);
  vec("Z_1_2", 0.3);
  json << ",\"J_1\":[";
  for (int i = 0; i < n; ++i) json << (i ? "," : "") << (i * 7) % 5 + 1;
  json << "]}";
  return json.str();
}

// A partial sum that writes its own local vectors in place threads, and
// matches both the serial call and the program without reduce_sum.
void native_inplace_stores() {
  using namespace stanli;
  if (!thread_safe_build()) return;
  const auto mir = slurp("tests/fixtures/reduce_sum_inplace.mir");
  const auto data = DataMap::from_json(inplace_data(257, 0));
  CompileOptions options;
  options.reduce_sum_threads = 4;
  options.reduce_sum_min_chunk_ns = 0;
  auto cm = compile_model(mir, data, 1, options);
  std::string reasons;
  for (const auto& reason : cm.reduce_sum_fallbacks) reasons += " " + reason;
  expect_true("in-place partial sum threads:" + reasons, retained(cm) == 1);
  auto serial = compile_model(mir, data);
  auto direct =
      compile_model(mir, DataMap::from_json(inplace_data(257, 1)), 1, options);
  Executor threaded(std::move(cm.program)), one(std::move(serial.program)),
      plain(std::move(direct.program));
  ReduceExecutionContext team(4);
  threaded.set_reduce_context(&team);
  const int64_t n = threaded.n_params();
  std::vector<double> got(n), want(n), base(n);
  for (int point = 0; point < 3; ++point) {
    for (int64_t i = 0; i < n; ++i)
      threaded.params_data()[i] = one.params_data()[i] =
          plain.params_data()[i] = eval_point(i + point) + 0.03 * point;
    const double lp = threaded.gradient(got.data());
    const double lp1 = one.gradient(want.data());
    const double lp0 = plain.gradient(base.data());
    expect_true("in-place lp matches serial",
                std::abs(lp - lp1) < 1e-10 * (1 + std::abs(lp1)));
    expect_true("in-place lp matches direct",
                std::abs(lp - lp0) < 1e-10 * (1 + std::abs(lp0)));
    for (int64_t i = 0; i < n; ++i) {
      expect_true("in-place gradient matches serial " + std::to_string(i),
                  std::abs(got[i] - want[i]) < 1e-10 * (1 + std::abs(want[i])));
      expect_true("in-place gradient matches direct " + std::to_string(i),
                  std::abs(got[i] - base[i]) < 1e-10 * (1 + std::abs(base[i])));
    }
  }
}

}  // namespace

// brms threading() programs add each term of the partial sum into a local
// and return it. Both accumulating forms must give the value and gradient
// of the terms added to target directly, within 1e-13 relative.
void accumulated_terms() {
  using namespace stanli;
  const auto mir = slurp("tests/fixtures/reduce_sum_accumulator.mir");
  const int n = 64;
  const auto compile = [&](int mode) {
    std::ostringstream json;
    json << "{\"N\":" << n << ",\"mode\":" << mode << ",\"y\":[";
    for (int i = 0; i < n; ++i) json << (i ? "," : "") << (i * 7 % 5) / 2;
    json << "],\"x\":[";
    for (int i = 0; i < n; ++i)
      json << (i ? "," : "") << -1.0 + 2.0 * i / (n - 1.0);
    json << "]}";
    return compile_model(mir, DataMap::from_json(json.str()));
  };
  auto direct = compile(2);
  const Run want = evaluate(direct);
  for (int mode : {0, 1}) {
    const std::string name = mode == 0 ? "reduce_sum" : "local accumulator";
    auto accumulated = compile(mode);
    const Run got = evaluate(accumulated);
    const double lp_scale = std::max(1.0, std::abs(want.lp));
    expect_true(name + " lp matches direct lp",
                std::abs(got.lp - want.lp) <= 1e-13 * lp_scale);
    bool grad_ok = got.grad.size() == want.grad.size();
    for (size_t i = 0; grad_ok && i < want.grad.size(); ++i) {
      const double g_scale = std::max(1.0, std::abs(want.grad[i]));
      if (std::abs(got.grad[i] - want.grad[i]) > 1e-13 * g_scale)
        grad_ok = false;
    }
    expect_true(name + " gradient matches direct gradient", grad_ok);
  }
}

// Four StanLIR children that each read the whole parameter vector, so the
// kernel adds their gradients for every element. With 4608 elements and a
// team of four, it adds them in parallel element tiles (more than two tiles
// of 2048). The tiles must not change the result: a team of one gives the
// same bits. The values are multiples of 1/64, so every sum is exact.
void native_parallel_gradient_tiles() {
  using namespace stanli;
  if (!thread_safe_build()) return;
  constexpr int64_t kLen = 4608;
  constexpr size_t kChildren = 4;

  auto spec = std::make_shared<ReduceSumSpec>();
  for (size_t c = 0; c < kChildren; ++c) {
    // The partial sum dot(x, scale), with scale = c + 1 in every element.
    OpList child;
    const int s_x = child.add_slot(kLen, true);
    const int s_scale = child.add_slot(kLen, false);
    const int s_dot = child.add_slot(1, false);
    child.add_op(OP_DOT, {s_x, s_scale}, s_dot);
    std::vector<std::vector<double>> data(child.slots.size());
    data[(size_t)s_scale].assign((size_t)kLen, double(c + 1));
    ReduceSumSpec::Child ch;
    ch.program = lower_oplist(child, data).program;
    ch.windows.push_back({0, 0, kLen, 0, true});
    spec->children.push_back(std::move(ch));
  }

  OpList g;
  const int s_param = g.add_slot(kLen, true);
  const int s_out = g.add_slot(1, false);
  g.add_op(OP_REDUCE_SUM, {s_param}, s_out);
  g.ops.back().udata = spec.get();
  g.udata_pool.push_back(spec);
  g.result_slot = s_out;

  OpListRunner ex1(g), ex2(g), ex4(g);
  ReduceExecutionContext team1(1), team2(2), team4(4);
  ex1.executor().set_reduce_context(&team1);
  ex2.executor().set_reduce_context(&team2);
  ex4.executor().set_reduce_context(&team4);

  std::vector<double> g1(kLen), g2(kLen), g4(kLen);
  for (int trial = 0; trial < 2; ++trial) {
    double expected_lp = 0.0;
    for (int64_t j = 0; j < kLen; ++j) {
      const double v = (trial + 1) * static_cast<double>(j - 500) / 64.0;
      ex1.params_data()[j] = v;
      ex2.params_data()[j] = v;
      ex4.params_data()[j] = v;
      expected_lp += 10.0 * v;
    }
    const double lp1 = ex1.gradient(g1.data());
    const double lp2 = ex2.gradient(g2.data());
    const double lp4 = ex4.gradient(g4.data());
    expect_true("gradient tiles lp matches analytic",
                std::abs(lp4 - expected_lp) < 1e-9);
    expect_true("gradient tiles lp threads=2,4 bitwise == threads=1",
                lp2 == lp1 && lp4 == lp1);
    bool exact = true;
    for (int64_t j = 0; j < kLen; ++j)
      exact = exact && (g2[(size_t)j] == g1[(size_t)j]) &&
              (g4[(size_t)j] == g1[(size_t)j]) &&
              (std::abs(g4[(size_t)j] - 10.0) < 1e-12);
    expect_true("gradient tiles grad threads=2,4 bitwise == threads=1", exact);
  }
}

// As above, with gradients whose sum rounds. Child c scales by scale[c],
// and each element's gradient must be exactly the scales added in chunk
// order from zero. For these scales the reversed order gives another
// double, so a merge that changed the order would fail. Threads 1, 2 and 4
// (element tiles on a team) must give those bits, and the same lp.
void native_parallel_rounding_order() {
  using namespace stanli;
  if (!thread_safe_build()) return;
  constexpr int64_t kLen = 4608;
  constexpr size_t kChildren = 6;

  const double scale[] = {1.0, 3e-17, 7e-17, 1.1e-16, 5e-17, 9e-17};
  static_assert(sizeof(scale) / sizeof(scale[0]) == kChildren);
  double in_order = 0.0, reversed = 0.0;
  for (size_t c = 0; c < kChildren; ++c) in_order += scale[c];
  for (size_t c = kChildren; c-- > 0;) reversed += scale[c];
  expect_true("rounding order: the scales detect a reversed sum",
              in_order != reversed);

  auto spec = std::make_shared<ReduceSumSpec>();
  for (size_t c = 0; c < kChildren; ++c) {
    OpList child;
    const int s_x = child.add_slot(kLen, true);
    const int s_scale = child.add_slot(kLen, false);
    const int s_dot = child.add_slot(1, false);
    child.add_op(OP_DOT, {s_x, s_scale}, s_dot);
    std::vector<std::vector<double>> data(child.slots.size());
    data[(size_t)s_scale].assign((size_t)kLen, scale[c]);
    ReduceSumSpec::Child ch;
    ch.program = lower_oplist(child, data).program;
    ch.windows.push_back({0, 0, kLen, 0, true});
    spec->children.push_back(std::move(ch));
  }
  OpList g;
  const int s_param = g.add_slot(kLen, true);
  const int s_out = g.add_slot(1, false);
  g.add_op(OP_REDUCE_SUM, {s_param}, s_out);
  g.ops.back().udata = spec.get();
  g.udata_pool.push_back(spec);
  g.result_slot = s_out;

  double lp1 = 0.0;
  const int threads[] = {1, 2, 4};
  for (const int t : threads) {
    OpListRunner ex(g);
    ReduceExecutionContext team(t);
    ex.executor().set_reduce_context(&team);
    for (int64_t j = 0; j < kLen; ++j)
      ex.params_data()[j] = std::sin(0.37 * double(j)) * 3.1;
    std::vector<double> grad(kLen);
    const double lp = ex.gradient(grad.data());
    if (t == 1) lp1 = lp;
    const std::string tag = "rounding order: threads=" + std::to_string(t);
    expect_true(tag + " lp bitwise == threads=1", lp == lp1);
    bool exact = true;
    for (double v : grad) exact = exact && v == in_order;
    expect_true(tag + " grad is the chunk-order sum, bitwise", exact);
  }
}

void solver_work_estimate_floors() {
  using namespace stanli;
  using namespace stanli::ir;
  auto eval_elems = [](uint16_t opcode) {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId x = b.param(Type::vec(3), true, true);
    KernelSite ks;
    ks.opcode = opcode;
    ks.n_in = 1;
    ks.in_len[0] = 3;
    ks.out_len = 3;
    const uint32_t sid = b.add_site(ks);
    const ValueId y = b.call_kernel(sid, {x}, {Type::vec(3)})[0];
    b.set_results({b.extract(y, {b.constant_i32(0)})});
    return estimate_work(m, &fn, 1).kernel_elements;
  };
  expect_true("OP_ADD keeps small element count", eval_elems(OP_ADD) < 100.0);
  expect_true("OP_ODE floor >= 125000 elems", eval_elems(OP_ODE) >= 125000.0);
  expect_true("OP_ODE_ADJOINT floor >= 125000 elems",
              eval_elems(OP_ODE_ADJOINT) >= 125000.0);
  expect_true("OP_DAE floor >= 125000 elems", eval_elems(OP_DAE) >= 125000.0);
  expect_true("OP_LAPLACE_MARGINAL floor >= 125000 elems",
              eval_elems(OP_LAPLACE_MARGINAL) >= 125000.0);
  expect_true("OP_ALGEBRA_SOLVER floor >= 62500 elems",
              eval_elems(OP_ALGEBRA_SOLVER) >= 62500.0);
  expect_true("OP_QUADRATURE floor >= 50000 elems",
              eval_elems(OP_QUADRATURE) >= 50000.0);
  expect_true("OP_WIENER_LPDF floor >= 3125 elems",
              eval_elems(OP_WIENER_LPDF) >= 3125.0);

  // Nested huge-trip loops over OP_ODE must saturate cleanly without overflow
  // to Inf or UB during work estimation.
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId x = b.param(Type::vec(3), true, true);
    KernelSite ks;
    ks.opcode = OP_ODE;
    ks.n_in = 1;
    ks.in_len[0] = 3;
    ks.out_len = 3;
    const uint32_t sid = b.add_site(ks);
    const ValueId lo = b.constant_i32(1);
    const ValueId hi = b.constant_i32(1000000000);
    const ValueId acc0 = b.constant(0.0);
    const ValueId out = b.for_loop(
        lo, hi, {acc0}, [&](ValueId, const std::vector<ValueId>& a1) {
          return b.for_loop(
              lo, hi, {a1[0]}, [&](ValueId, const std::vector<ValueId>& a2) {
                const ValueId y = b.call_kernel(sid, {x}, {Type::vec(3)})[0];
                return std::vector<ValueId>{b.binary(
                    BinaryOp::Add, a2[0], b.extract(y, {b.constant_i32(0)}))};
              });
        })[0];
    b.set_results({out});
    const WorkEstimate w = estimate_work(m, &fn, 1);
    expect_true(
        "nested huge-trip OP_ODE kernel_elements stays finite",
        std::isfinite(w.kernel_elements) && w.kernel_elements >= 125000.0);
  }
}

void shared_program_concurrent_4t() {
  using namespace stanli;
  if (!thread_safe_build()) return;
  constexpr int64_t kChunkLen = 4;
  constexpr size_t kChildren = 16;
  constexpr int64_t kTotal = kChunkLen * static_cast<int64_t>(kChildren);

  OpList child_op;
  const int s_x = child_op.add_slot(kChunkLen, true);
  const int s_s = child_op.add_slot(kChunkLen, true);
  const int s_out = child_op.add_slot(1, false);
  child_op.add_op(OP_DOT, {s_x, s_s}, s_out);
  std::vector<std::vector<double>> cdata(child_op.slots.size());
  std::shared_ptr<const ir::StanLirProgram> shared_prog =
      lower_oplist(child_op, cdata).program;

  auto spec = std::make_shared<ReduceSumSpec>();
  for (size_t c = 0; c < kChildren; ++c) {
    ReduceSumSpec::Child ch;
    ch.program = shared_prog;
    ch.windows.push_back(
        {0, static_cast<int64_t>(c) * kChunkLen, kChunkLen, 0, true});
    ch.windows.push_back({1, 0, kChunkLen, kChunkLen, true});
    spec->children.push_back(std::move(ch));
  }

  OpList g;
  const int p_x = g.add_slot(kTotal, true);
  const int p_s = g.add_slot(kChunkLen, true);
  const int p_out = g.add_slot(1, false);
  g.add_op(OP_REDUCE_SUM, {p_x, p_s}, p_out);
  g.ops.back().udata = spec.get();
  g.udata_pool.push_back(spec);
  g.result_slot = p_out;

  OpListRunner ex1(g), ex4a(g), ex4b(g);
  ReduceExecutionContext t1(1), t4a(4), t4b(4);
  ex1.executor().set_reduce_context(&t1);
  ex4a.executor().set_reduce_context(&t4a);
  ex4b.executor().set_reduce_context(&t4b);

  auto set_pt = [&](OpListRunner& r) {
    for (int64_t i = 0; i < kTotal; ++i)
      r.params_data()[i] = 0.1 * static_cast<double>(i - 30);
    for (int64_t j = 0; j < kChunkLen; ++j)
      r.params_data()[kTotal + j] = 0.5 + 0.25 * static_cast<double>(j);
  };
  set_pt(ex1);
  set_pt(ex4a);
  set_pt(ex4b);

  std::vector<double> g1(static_cast<size_t>(kTotal + kChunkLen));
  const double lp1 = ex1.gradient(g1.data());
  std::atomic<bool> ok{true};
  auto worker = [&](OpListRunner& r) {
    std::vector<double> gr(static_cast<size_t>(kTotal + kChunkLen));
    for (int rep = 0; rep < 30; ++rep) {
      const double lp = r.gradient(gr.data());
      if (lp != lp1 || gr != g1) ok = false;
    }
  };
  std::thread ta(worker, std::ref(ex4a)), tb(worker, std::ref(ex4b));
  ta.join();
  tb.join();
  expect_true("shared child program 4T concurrent bitwise == 1T", ok.load());
}

int main() {
  using namespace stanli;

  solver_work_estimate_floors();
  shared_program_concurrent_4t();
  native_parallel_gradient_tiles();
  native_parallel_rounding_order();

  accumulated_terms();
  native_review_regressions();
  native_lifecycle();
  native_corners();
  native_parallel();
  native_region_map();
  native_local_store();
  native_inplace_stores();
  serial_notice();
  work_cutoff();
  region_map_domain_error();
  argument_evaluation();
  shapes_and_overloads();
  argument_evaluation(true);
  shapes_and_overloads(true);

  DataMap data = DataMap::from_json_file("tests/fixtures/reduce_sum.json");
  CompiledModel cm =
      compile_model(slurp("tests/fixtures/reduce_sum.mir"), data);

  // Ask the program before the executor takes it. The empty slice's callee
  // rejects, so reaching it at all is the bug this catches.
  expect_true(
      "an empty slice never lowers its partial-sum function",
      count_messages(cm.program,
                     "reduce_sum lowered an empty slice's callee") == 0);

  const Run got = evaluate(cm);

  DataMap equiv_data =
      DataMap::from_json_file("tests/fixtures/reduce_sum_equiv.json");
  CompiledModel equiv_cm =
      compile_model(slurp("tests/fixtures/reduce_sum_equiv.mir"), equiv_data);
  const Run want = evaluate(equiv_cm);

  expect_true("lp is finite", std::isfinite(got.lp));
  expect_true("reduce_sum lp is bitwise the hand-written lp",
              got.lp == want.lp);
  expect_true("same parameter count", got.grad.size() == want.grad.size());
  if (got.grad.size() == want.grad.size())
    for (size_t i = 0; i < got.grad.size(); ++i)
      expect_true("reduce_sum gradient[" + std::to_string(i) +
                      "] is bitwise the hand-written gradient",
                  got.grad[i] == want.grad[i]);

  // The equality above is the propto check only if the two spellings would
  // actually disagree at this point. They differ by normal's normalizing
  // constant over the five observations, at the sigma this point implies,
  // so pin that it is not zero and the check cannot pass vacuously.
  const double log_sqrt_2pi = 0.5 * std::log(8.0 * std::atan(1.0));
  const double sigma = std::exp(eval_point(1));  // parameters: mu, sigma, b
  const double normalizer = 5.0 * (log_sqrt_2pi + std::log(sigma));
  expect_true("the two propto spellings differ by a nonzero constant",
              std::fabs(normalizer) > 1.0);

  // P3-B/C: 4-thread ReduceSumSpec::DynWindow with variable chunk lengths,
  //         mixed static shared + dynamic window args, deterministic chunk
  //         merge, and central finite-difference gradient oracle.
  {
    using namespace stanli::ir;
    const int chunk_lens[4] = {1, 3, 2, 2};
    const int chunk_offs[4] = {0, 1, 4, 6};
    auto spec = std::make_shared<ReduceSumSpec>();
    for (int ch = 0; ch < 4; ++ch) {
      const int clen = chunk_lens[ch];
      Module cm;
      Builder cb(cm);
      const uint32_t cfn = cb.begin_function(FunctionRole::Callback);
      const ValueId cx = cb.param(Type::vec(clen), true, true);
      const ValueId cscale = cb.param(Type::scalar(), true, true);
      ValueId acc = cb.constant(0.0);
      for (int i = 0; i < clen; ++i) {
        const ValueId xi = cb.extract(cx, {cb.constant_i32(i)});
        const ValueId term =
            cb.binary(BinaryOp::Add, cb.binary(BinaryOp::Mul, xi, xi),
                      cb.binary(BinaryOp::Mul, cscale, xi));
        acc = cb.binary(BinaryOp::Add, acc, term);
      }
      cb.set_results(std::vector<ValueId>{acc});
      lower_to_core(cm);
      auto prog = std::make_shared<StanLirProgram>();
      prog->module = std::make_shared<Module>(std::move(cm));
      prog->ad =
          build_reverse_ad(*const_cast<Module*>(prog->module.get()), cfn);
      prog->kind = ProgramKind::Callback;
      prog->ins = {LiveIn{"x", clen, true, true},
                   LiveIn{"scale", 1, true, true}};
      prog->outs = {LiveOut{"y", 1, false}};

      ReduceSumSpec::Child child;
      child.program = prog;
      ReduceSumSpec::DynWindow dw;
      dw.input = 0;
      dw.dyn_slot = 0;
      dw.offset = chunk_offs[ch];
      dw.len = clen;
      dw.active = true;
      child.dyn_windows.push_back(dw);
      ReduceSumSpec::Window sw;
      sw.input = 1;
      sw.offset = 0;
      sw.at = clen;
      sw.len = 1;
      sw.active = true;
      child.windows.push_back(sw);
      spec->children.push_back(std::move(child));
    }

    Module pm;
    Builder pb(pm);
    const uint32_t pfn = pb.begin_function(FunctionRole::LogProb);
    const ValueId px = pb.param(Type::vec(8), true, true);
    const ValueId pscale = pb.param(Type::scalar(), true, true);
    KernelSite rs;
    const bool bound =
        bind_kernel_site(stanli::OP_REDUCE_SUM, 0, {8, 1}, 1, {}, spec, &rs);
    expect_true("DynWindow bind OP_REDUCE_SUM", bound);
    if (bound) {
      rs.adjoint_mask = 3u;
      const uint32_t sid = pb.add_site(rs);
      pb.target_add(pb.call_kernel(sid, {px, pscale}, {Type::scalar()})[0]);
      const AdResult pad = build_reverse_ad(pm, pfn);
      InterpRunner runner(pm, pad, pfn);
      ReduceExecutionContext ctx(stanli::thread_safe_build() ? 4 : 1);
      runner.set_reduce_context(&ctx);
      double xv[9] = {1.0, 2.0, -1.0, 0.5, 3.0, -2.0, 0.25, 4.0, 1.75};
      double gv[9] = {};
      const double lp = runner.gradient(xv, 1.0, gv);
      const double eps = 1e-6;
      for (int i = 0; i < 9; ++i) {
        double xp[9], xm[9];
        std::memcpy(xp, xv, sizeof(xv));
        std::memcpy(xm, xv, sizeof(xv));
        xp[i] += eps;
        xm[i] -= eps;
        const double fd =
            (runner.forward_double(xp) - runner.forward_double(xm)) /
            (2.0 * eps);
        expect_true("DynWindow mixed+var FD grad",
                    std::fabs(gv[i] - fd) < 1e-7);
      }
      double want_lp = 0.0;
      for (int i = 0; i < 8; ++i) want_lp += xv[i] * xv[i] + xv[8] * xv[i];
      expect_true("DynWindow 4-thread mixed+var lp exact",
                  std::fabs(lp - want_lp) < 1e-12);
    }
  }

  // Wave 4A-5 edge case: heterogeneous packed >6-operand (8 operands)
  // reduce_sum with concurrent worker rejections followed by clean recovery
  // on the same reused runner (under 4 threads / TSan).
  {
    using namespace stanli::ir;
    auto spec = std::make_shared<ReduceSumSpec>();
    const int n_chunks = 6;
    const int chunk_lens[n_chunks] = {2, 1, 3, 2, 1, 3};
    const int chunk_offs[n_chunks] = {0, 2, 3, 6, 8, 9};
    for (int ch = 0; ch < n_chunks; ++ch) {
      const int clen = chunk_lens[ch];
      Module cm;
      Builder cb(cm);
      const uint32_t cfn = cb.begin_function(FunctionRole::Callback);
      // 8 distinct operands: 1 sliced vector + 7 shared scalars (> 6 operands!)
      const ValueId cx = cb.param(Type::vec(clen), true, true);
      std::vector<ValueId> ps;
      for (int k = 0; k < 7; ++k)
        ps.push_back(cb.param(Type::scalar(), true, true));
      // Trigger concurrent worker rejection when p[6] > 50.0 on odd chunks.
      if (ch % 2 == 1) {
        cb.if_else(
            cb.cmp(CmpOp::Gt, ps[6], cb.constant(50.0)),
            [&]() {
              cb.reject("rs_hetero_worker_boom");
              return std::vector<ValueId>{};
            },
            [&]() { return std::vector<ValueId>{}; });
      }
      ValueId coeff = cb.constant(0.0);
      for (int k = 0; k < 7; ++k)
        coeff = cb.binary(
            BinaryOp::Add, coeff,
            cb.binary(BinaryOp::Mul, cb.constant(0.1 * (k + 1)), ps[k]));
      ValueId acc = cb.constant(0.0);
      for (int i = 0; i < clen; ++i) {
        const ValueId xi = cb.extract(cx, {cb.constant_i32(i)});
        const ValueId term =
            cb.binary(BinaryOp::Add, cb.binary(BinaryOp::Mul, xi, xi),
                      cb.binary(BinaryOp::Mul, coeff, xi));
        acc = cb.binary(BinaryOp::Add, acc, term);
      }
      cb.set_results(std::vector<ValueId>{acc});
      lower_to_core(cm);
      auto prog = std::make_shared<StanLirProgram>();
      prog->module = std::make_shared<Module>(std::move(cm));
      prog->ad =
          build_reverse_ad(*const_cast<Module*>(prog->module.get()), cfn);
      prog->kind = ProgramKind::Callback;
      prog->ins.push_back(LiveIn{"x", clen, true, true});
      for (int k = 0; k < 7; ++k)
        prog->ins.push_back(LiveIn{"p" + std::to_string(k), 1, true, true});
      prog->outs = {LiveOut{"y", 1, false}};

      ReduceSumSpec::Child child;
      child.program = prog;
      ReduceSumSpec::DynWindow dw;
      dw.input = 0;
      dw.dyn_slot = 0;
      dw.offset = chunk_offs[ch];
      dw.len = clen;
      dw.active = true;
      child.dyn_windows.push_back(dw);
      for (int k = 0; k < 7; ++k) {
        ReduceSumSpec::Window sw;
        sw.input = 1;
        sw.offset = k;
        sw.at = clen + k;
        sw.len = 1;
        sw.active = true;
        child.windows.push_back(sw);
      }
      spec->children.push_back(std::move(child));
    }

    Module pm;
    Builder pb(pm);
    const uint32_t pfn = pb.begin_function(FunctionRole::LogProb);
    const ValueId px = pb.param(Type::vec(12), true, true);
    const ValueId pshared = pb.param(Type::vec(7), true, true);
    KernelSite rs;
    const bool bound =
        bind_kernel_site(stanli::OP_REDUCE_SUM, 0, {12, 7}, 1, {}, spec, &rs);
    expect_true("hetero 8-op bind OP_REDUCE_SUM", bound);
    if (bound) {
      rs.adjoint_mask = 3u;
      const uint32_t sid = pb.add_site(rs);
      pb.target_add(pb.call_kernel(sid, {px, pshared}, {Type::scalar()})[0]);
      const AdResult pad = build_reverse_ad(pm, pfn);
      InterpRunner runner(pm, pad, pfn);
      ReduceExecutionContext ctx(stanli::thread_safe_build() ? 4 : 1);
      runner.set_reduce_context(&ctx);

      const double x_ok[19] = {0.5,  -0.4, 0.8, 1.1,  -0.7, 0.3, 0.9,
                               -0.2, 0.6,  1.2, -0.5, 0.4,  0.1, -0.2,
                               0.3,  -0.4, 0.5, -0.6, 0.7};
      double x_bad[19];
      std::memcpy(x_bad, x_ok, sizeof(x_ok));
      x_bad[18] = 100.0;  // triggers concurrent rejections on chunks 1, 3, 5

      double g_bad[19] = {};
      bool threw = false;
      std::string err_msg;
      try {
        (void)runner.gradient(x_bad, 1.0, g_bad);
      } catch (const std::domain_error& e) {
        threw = true;
        err_msg = e.what();
      }
      expect_true(
          "hetero 8-op concurrent worker rejection throws (" + err_msg + ")",
          threw && err_msg.find("rs_hetero_worker_boom") != std::string::npos);

      // Reused runner recovers cleanly with exact value and FD gradient.
      double g_ok[19] = {};
      const double lp_ok = runner.gradient(x_ok, 1.0, g_ok);
      double coeff = 0.0;
      for (int k = 0; k < 7; ++k) coeff += 0.1 * (k + 1) * x_ok[12 + k];
      double want_lp = 0.0;
      for (int i = 0; i < 12; ++i)
        want_lp += x_ok[i] * x_ok[i] + coeff * x_ok[i];
      expect_true("hetero 8-op recovery lp exact",
                  std::fabs(lp_ok - want_lp) < 1e-11);
      const double eps = 1e-6;
      for (int i = 0; i < 19; ++i) {
        double xp[19], xm[19];
        std::memcpy(xp, x_ok, sizeof(x_ok));
        std::memcpy(xm, x_ok, sizeof(x_ok));
        xp[i] += eps;
        xm[i] -= eps;
        const double fd =
            (runner.forward_double(xp) - runner.forward_double(xm)) /
            (2.0 * eps);
        expect_true("hetero 8-op recovery FD grad[" + std::to_string(i) + "]",
                    std::fabs(g_ok[i] - fd) < 1e-7);
      }
    }
  }

  return finish("test_reduce_sum");
}
