#ifndef STANLI_TESTS_MODEL_TEST_HPP
#define STANLI_TESTS_MODEL_TEST_HPP

// Shared E2E StanLIR test harness for compile-once, interpreter/forced-JIT
// evaluation, counter-delta native execution proof, central finite differences,
// and bitwise/tolerance checks.
#include "expect.hpp"

#include <stanli/compile.hpp>
#include <stanli/data.hpp>
#include <stanli/stanc_result.hpp>
#include <stanli/stanlir.hpp>
#include <stanli/stanlir_jit_runner.hpp>
#include <stanli/stanlir_model_runner.hpp>

#include <cstdint>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace stanli::test {

struct ModelEval {
  double lp = 0.0;
  std::vector<double> grad;
};

inline CompiledModel compile_model_source(const std::string& name,
                                          const std::string& src,
                                          const std::string& data_json = "{}",
                                          const CompileOptions& opts = {}) {
  const StancResult r = embedded_stanc_compile(
      src.c_str(), (name + ".stan").c_str(), nullptr, 0, 0);
  if (!r.mir) {
    std::fprintf(stderr, "%s: stanc3: %s\n", name.c_str(), r.error.c_str());
    throw std::runtime_error("stanc3: " + r.error);
  }
  return compile_model(*r.mir, DataMap::from_json(data_json), 1u, opts);
}

ModelEval eval_model_interp(const ir::StanLirProgram& prog,
                            const std::vector<double>& params,
                            ReduceExecutionContext* team = nullptr);

std::shared_ptr<const ir::JitRunner> compile_model_jit(
    const ir::StanLirProgram& prog, const std::string& label);

// Evaluates under forced JIT and asserts that jit->jit_runs() incremented
// (counter delta > 0) during this evaluation, including before an expected
// exception is thrown.
ModelEval eval_model_jit(const ir::StanLirProgram& prog,
                         const std::vector<double>& params,
                         const std::string& label, bool expect_throw = false,
                         ReduceExecutionContext* team = nullptr,
                         bool* ran_jit = nullptr);

// Same as eval_model_jit but reuses a pre-compiled JitRunner while still
// verifying the per-call jit_runs() counter delta.
ModelEval eval_model_with_jit(const ir::StanLirProgram& prog,
                              const std::shared_ptr<const ir::JitRunner>& jit,
                              const std::vector<double>& params,
                              const std::string& label,
                              bool expect_throw = false,
                              ReduceExecutionContext* team = nullptr,
                              bool* ran_jit = nullptr);

std::vector<double> model_central_fd(const ir::StanLirProgram& prog,
                                     const std::vector<double>& params,
                                     double eps = 1e-6);

bool check_model_close(const std::string& label, double got, double want,
                       double rel_tol);

bool check_model_bits(const std::string& label, double got, double want);

}  // namespace stanli::test

#endif
