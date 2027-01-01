#include "model_test.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace stanli::test {

ModelEval eval_model_interp(const ir::StanLirProgram& prog,
                            const std::vector<double>& params,
                            ReduceExecutionContext* team) {
  ir::InterpRunner runner(*prog.module, prog.ad, prog.plain_fn);
  if (team) runner.set_reduce_context(team);
  ModelEval out;
  out.grad.assign(params.size(), 0.0);
  out.lp = runner.gradient(params.data(), 1.0, out.grad.data());
  return out;
}

std::shared_ptr<const ir::JitRunner> compile_model_jit(
    const ir::StanLirProgram& prog, const std::string& label) {
  ir::JitPolicy policy;
  policy.mode = ir::JitMode::Force;
  policy.count_runs = true;
  ir::JitEntries e;
  e.fwd = prog.ad.fwdbwd_fn != ir::kNone ? prog.ad.fwdbwd_fn : prog.ad.fwd_fn;
  e.bwd = prog.ad.fwdbwd_fn != ir::kNone ? ir::kNone : prog.ad.bwd_fn;
  e.write_array = prog.plain_fn;
  auto jit = ir::JitRunner::compile(*prog.module, e, policy, label);
  if (!jit || !jit->compiled())
    throw std::runtime_error("JIT compile failed for " + label);
  return jit;
}

ModelEval eval_model_with_jit(const ir::StanLirProgram& prog,
                              const std::shared_ptr<const ir::JitRunner>& jit,
                              const std::vector<double>& params,
                              const std::string& label, bool expect_throw,
                              ReduceExecutionContext* team, bool* ran_jit) {
  ir::InterpRunner runner(*prog.module, prog.ad, prog.plain_fn);
  if (team) runner.set_reduce_context(team);
  expect_true(label + " JIT compiled", jit && jit->compiled());
  runner.set_jit(jit);
  const uint64_t before = jit ? jit->jit_runs() : 0;
  ModelEval out;
  out.grad.assign(params.size(), 0.0);
  try {
    out.lp = runner.gradient(params.data(), 1.0, out.grad.data());
  } catch (const std::exception&) {
    const bool executed = jit && (jit->jit_runs() > before);
    if (ran_jit) *ran_jit = executed;
    if (!expect_throw) throw;
    expect_true(label + " JIT ran native entry before throwing", executed);
    throw;
  }
  const bool executed = jit && (jit->jit_runs() > before);
  if (ran_jit) *ran_jit = executed;
  expect_true(label + " JIT ran native entry", executed);
  return out;
}

ModelEval eval_model_jit(const ir::StanLirProgram& prog,
                         const std::vector<double>& params,
                         const std::string& label, bool expect_throw,
                         ReduceExecutionContext* team, bool* ran_jit) {
  auto jit = compile_model_jit(prog, label);
  return eval_model_with_jit(prog, jit, params, label, expect_throw, team,
                             ran_jit);
}

std::vector<double> model_central_fd(const ir::StanLirProgram& prog,
                                     const std::vector<double>& params,
                                     double eps) {
  ir::InterpRunner runner(*prog.module, prog.ad, prog.plain_fn);
  std::vector<double> g(params.size(), 0.0);
  std::vector<double> p = params;
  for (size_t i = 0; i < params.size(); ++i) {
    p[i] = params[i] + eps;
    const double hi = runner.forward_double(p.data());
    p[i] = params[i] - eps;
    const double lo = runner.forward_double(p.data());
    p[i] = params[i];
    g[i] = (hi - lo) / (2.0 * eps);
  }
  return g;
}

bool check_model_close(const std::string& label, double got, double want,
                       double rel_tol) {
  const double scale = std::max(1.0, std::fabs(want));
  const double diff = std::fabs(got - want);
  if (!(diff <= rel_tol * scale)) {
    std::fprintf(stderr, "FAIL %s: got=%.17g want=%.17g diff=%.3e tol=%.3e\n",
                 label.c_str(), got, want, diff, rel_tol * scale);
    ++failures;
    return false;
  }
  return true;
}

bool check_model_bits(const std::string& label, double got, double want) {
  if (std::isnan(got) && std::isnan(want)) return true;
  uint64_t gb = 0, wb = 0;
  std::memcpy(&gb, &got, sizeof(double));
  std::memcpy(&wb, &want, sizeof(double));
  if (gb != wb) {
    std::fprintf(stderr,
                 "FAIL %s bits: got=%.17g (0x%016llx) want=%.17g (0x%016llx)\n",
                 label.c_str(), got, (unsigned long long)gb, want,
                 (unsigned long long)wb);
    ++failures;
    return false;
  }
  return true;
}

}  // namespace stanli::test
