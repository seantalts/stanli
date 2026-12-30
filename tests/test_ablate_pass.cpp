// Unit tests for stanli::AblatePass parsing, pass gating, and gradient
// parity on unique_rows, inline_stdlib, block_loops, and remat_tape.
#include "expect.hpp"

#include <stanli/ablate_pass.hpp>
#include <stanli/compile.hpp>
#include <stanli/data.hpp>
#include <stanli/poison_scratch.hpp>
#include <stanli/stanc_result.hpp>
#include <stanli/stanlir.hpp>
#include <stanli/stanlir_model_runner.hpp>
#include <stanli/stanlir_ops.hpp>
#include <stanli/stanlir_unique_row.hpp>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

std::string compile_mir(const char* name, const char* src) {
  const stanli::StancResult r =
      stanli::embedded_stanc_compile(src, name, nullptr, 0, 0);
  if (!r.mir) {
    std::fprintf(stderr, "%s: stanc3: %s\n", name, r.error.c_str());
    throw std::runtime_error(std::string(name) + " failed stanc3 compilation");
  }
  return *r.mir;
}

void check_gradient_close(const char* label, const stanli::CompiledModel& base,
                          const stanli::CompiledModel& ablated,
                          double tol = 1e-12) {
  stanli::Executor e0(base.program), e1(ablated.program);
  const int64_t n = e0.n_params();
  if (e1.n_params() != n) {
    ++failures;
    std::printf("FAIL %s: n_params %lld != %lld\n", label,
                (long long)e1.n_params(), (long long)n);
    return;
  }
  std::vector<double> q((size_t)n), g0((size_t)n), g1((size_t)n);
  for (int64_t i = 0; i < n; ++i) {
    q[(size_t)i] = 0.1 * (double)((i % 5) - 2);
    e0.params_data()[i] = q[(size_t)i];
    e1.params_data()[i] = q[(size_t)i];
  }
  const double lp0 = e0.gradient(g0.data());
  const double lp1 = e1.gradient(g1.data());
  if (!std::isfinite(lp0) || !std::isfinite(lp1) ||
      std::abs(lp0 - lp1) > tol * (1.0 + std::abs(lp0))) {
    ++failures;
    std::printf("FAIL %s: lp %.17g vs %.17g\n", label, lp0, lp1);
  }
  for (int64_t i = 0; i < n; ++i) {
    if (!std::isfinite(g0[(size_t)i]) || !std::isfinite(g1[(size_t)i]) ||
        std::abs(g0[(size_t)i] - g1[(size_t)i]) >
            tol * (1.0 + std::abs(g0[(size_t)i]))) {
      ++failures;
      std::printf("FAIL %s: grad[%lld] %.17g vs %.17g\n", label, (long long)i,
                  g0[(size_t)i], g1[(size_t)i]);
    }
  }
}

int count_block_loops(const stanli::CompiledModel& cm) {
  int count = 0;
  const auto& m = *cm.program.program->module;
  for (uint32_t i = 0; i < m.num_ops(); ++i) {
    const auto op = m.op(stanli::ir::OpId{i});
    if (op.kind == stanli::ir::OpKind::For &&
        (op.law & (stanli::ir::kForBlock | stanli::ir::kForChunkReduce)) != 0)
      ++count;
  }
  return count;
}

int count_op_kind(const stanli::CompiledModel& cm, stanli::ir::OpKind kind) {
  int count = 0;
  const auto& m = *cm.program.program->module;
  for (uint32_t i = 0; i < m.num_ops(); ++i) {
    if (m.op(stanli::ir::OpId{i}).kind == kind) ++count;
  }
  return count;
}

void test_parser() {
  using namespace stanli;
  const auto names = ablate_pass_names();
  if (names.size() != 20) {
    ++failures;
    std::printf("FAIL expected 20 ablate pass names, got %zu\n", names.size());
  }
  uint32_t mask = 0;
  std::string err;
  expect_true("parse single", parse_ablate_passes("unique_rows", &mask, &err) &&
                                  ablate_enabled(mask, AblatePass::UniqueRows));
  expect_true("parse csv merges",
              parse_ablate_passes(" hoist_inv_div , hoist_unary_gather ", &mask,
                                  &err) &&
                  ablate_enabled(mask, AblatePass::UniqueRows) &&
                  ablate_enabled(mask, AblatePass::HoistInvDiv) &&
                  ablate_enabled(mask, AblatePass::HoistUnaryGather));
  expect_true("parse all names", [&] {
    uint32_t all = 0;
    for (auto n : names) {
      if (!parse_ablate_passes(n, &all, &err)) return false;
    }
    return all == ((1u << 20) - 1u);
  }());
  uint32_t bad = 0;
  expect_true("reject empty", !parse_ablate_passes("   ", &bad, &err));
  expect_true("reject empty token",
              !parse_ablate_passes("sroa,,unique_rows", &bad, &err));
  expect_true("reject unknown", !parse_ablate_passes("bogus_pass", &bad, &err));
}

struct ScopedEnvVar {
  const char* name;
  bool had = false;
  std::string old_value;

  explicit ScopedEnvVar(const char* n) : name(n) {
    if (const char* v = std::getenv(name)) {
      had = true;
      old_value = v;
    }
  }
  ~ScopedEnvVar() {
    if (had)
      stanli::set_ablate_env_var(name, old_value.c_str());
    else
      clear();
  }
  void set(const char* v) const { stanli::set_ablate_env_var(name, v); }
  void clear() const {
#ifdef _WIN32
    _putenv_s(name, "");
#else
    ::unsetenv(name);
#endif
  }
};

void test_env_ablate_pass() {
  using namespace stanli;
  ScopedEnvVar guard("STANLI_ABLATE_PASS");
  guard.clear();
  expect_true("env unset returns 0", ablate_passes_from_env() == 0u);

  guard.set("");
  expect_true("env empty returns 0", ablate_passes_from_env() == 0u);

  guard.set("unique_rows, hoist_inv_div");
  const uint32_t mask = ablate_passes_from_env();
  expect_true("env valid sets unique_rows",
              ablate_enabled(mask, AblatePass::UniqueRows));
  expect_true("env valid sets hoist_inv_div",
              ablate_enabled(mask, AblatePass::HoistInvDiv));
  expect_true("env valid leaves sroa off",
              !ablate_enabled(mask, AblatePass::Sroa));

  guard.set("bogus_pass");
  bool threw = false;
  std::string msg;
  try {
    (void)ablate_passes_from_env();
  } catch (const std::invalid_argument& e) {
    threw = true;
    msg = e.what();
  }
  expect_true("env invalid throws invalid_argument",
              threw && msg.find("STANLI_ABLATE_PASS") != std::string::npos);
}

void test_ablate_unique_rows() {
  const char* stan = R"(
data {
  int<lower=1> N;
  int<lower=1> K;
  matrix[N, K] X;
  array[N] int<lower=0, upper=1> y;
}
parameters {
  vector[K] beta;
}
model {
  y ~ bernoulli_logit_glm(X, 0.0, beta);
}
)";
  const std::string data_json = R"({
  "N": 16,
  "K": 2,
  "X": [[1, 0], [1, 0], [1, 0], [1, 0], [1, 0], [1, 0], [1, 0], [1, 0],
        [0, 1], [0, 1], [0, 1], [0, 1], [0, 1], [0, 1], [0, 1], [0, 1]],
  "y": [1, 0, 1, 1, 0, 1, 0, 1, 0, 0, 1, 0, 1, 0, 0, 1]
})";
  const std::string mir = compile_mir("ablate_unique_rows.stan", stan);
  const auto data = stanli::DataMap::from_json(data_json);

  stanli::ir::UniqueRowStats st_base, st_abl;
  stanli::CompileOptions opt_base, opt_abl;
  opt_base.unique_row_stats = &st_base;
  opt_abl.unique_row_stats = &st_abl;
  opt_abl.ablate_passes = static_cast<uint32_t>(stanli::AblatePass::UniqueRows);

  const auto cm_base = stanli::compile_model(mir, data, 1, opt_base);
  const auto cm_abl = stanli::compile_model(mir, data, 1, opt_abl);
  expect_true("unique_rows base collapsed > 0", st_base.terms_collapsed > 0);
  expect_true("unique_rows ablated collapsed == 0",
              st_abl.terms_collapsed == 0);
  check_gradient_close("unique_rows", cm_base, cm_abl);
}

void test_ablate_inline_stdlib_block_loops_and_remat() {
  const char* stan = R"(
data {
  int<lower=1> N;
  vector[N] y;
}
parameters {
  real mu;
  real<lower=0> sigma;
}
model {
  for (n in 1:N) {
    target += normal_lpdf(y[n] | mu, sigma);
  }
}
)";
  std::ostringstream js;
  js << R"({"N": 128, "y": [)";
  for (int i = 0; i < 128; ++i) {
    if (i) js << ", ";
    js << (0.05 * (i - 64));
  }
  js << "]}";
  const std::string mir = compile_mir("ablate_normal_loop.stan", stan);
  const auto data = stanli::DataMap::from_json(js.str());

  const auto cm_base = stanli::compile_model(mir, data, 1);
  expect_true("block_loops base has > 0 block loops",
              count_block_loops(cm_base) > 0);

  stanli::CompileOptions opt_blk;
  opt_blk.ablate_passes = static_cast<uint32_t>(stanli::AblatePass::BlockLoops);
  const auto cm_blk = stanli::compile_model(mir, data, 1, opt_blk);
  expect_true("block_loops ablated has 0 block loops",
              count_block_loops(cm_blk) == 0);
  check_gradient_close("block_loops", cm_base, cm_blk);

  stanli::CompileOptions opt_std;
  opt_std.ablate_passes =
      static_cast<uint32_t>(stanli::AblatePass::InlineStdlib);
  const auto cm_std = stanli::compile_model(mir, data, 1, opt_std);
  const bool std_changed =
      count_op_kind(cm_std, stanli::ir::OpKind::CallKernel) !=
          count_op_kind(cm_base, stanli::ir::OpKind::CallKernel) ||
      count_op_kind(cm_std, stanli::ir::OpKind::For) !=
          count_op_kind(cm_base, stanli::ir::OpKind::For) ||
      cm_std.program.program->module->num_ops() !=
          cm_base.program.program->module->num_ops();
  expect_true("inline_stdlib ablation changes IR", std_changed);
  check_gradient_close("inline_stdlib", cm_base, cm_std);

  // Rematerialization triggers on a tape-repeated loop containing a branch
  // whose condition is a rematerializable data read (if_remat_ drops
  // TapePushBit) and pure ALU intermediates consumed by nonlinear ops.
  const char* remat_stan = R"(
data {
  int<lower=1> N;
  vector[N] y;
  array[N] int<lower=0, upper=1> flag;
}
parameters {
  real a;
  real b;
}
model {
  real s = a;
  int i = 1;
  while (i <= N) {
    real t = s * b + y[i];
    real u = t * t + 0.25;
    if (flag[i] == 1) {
      s = log(u) + sin(t);
    } else {
      s = 0.5 * exp(0.1 * t) + cos(u);
    }
    if (s > 1e9) break;
    i += 1;
  }
  target += normal_lpdf(s | 0.0, 2.0);
}
)";
  std::ostringstream rjs;
  rjs << "{\"N\": 64, \"y\": [";
  for (int i = 0; i < 64; ++i) {
    if (i) rjs << ", ";
    rjs << (0.02 * (i - 32));
  }
  rjs << "], \"flag\": [";
  for (int i = 0; i < 64; ++i) {
    if (i) rjs << ", ";
    rjs << ((i % 3 == 0) ? 1 : 0);
  }
  rjs << "]}";
  const auto remat_data = stanli::DataMap::from_json(rjs.str());
  const std::string remat_mir =
      compile_mir("ablate_remat_loop.stan", remat_stan);
  const auto cm_rbase = stanli::compile_model(remat_mir, remat_data, 1);
  stanli::CompileOptions opt_remat;
  opt_remat.ablate_passes =
      static_cast<uint32_t>(stanli::AblatePass::RematTape);
  const auto cm_remat =
      stanli::compile_model(remat_mir, remat_data, 1, opt_remat);
  const int bit_base = count_op_kind(cm_rbase, stanli::ir::OpKind::TapePushBit);
  const int bit_remat =
      count_op_kind(cm_remat, stanli::ir::OpKind::TapePushBit);
  const int tape_base =
      count_op_kind(cm_rbase, stanli::ir::OpKind::TapePushF64);
  const int tape_remat =
      count_op_kind(cm_remat, stanli::ir::OpKind::TapePushF64);
  expect_true("remat_tape ablation changes tape ops",
              bit_remat != bit_base || tape_remat != tape_base ||
                  cm_remat.program.program->module->num_ops() !=
                      cm_rbase.program.program->module->num_ops());
  check_gradient_close("remat_tape", cm_rbase, cm_remat);
}

}  // namespace

int main() {
#ifdef STANLI_HAVE_POISON_SCRATCH
  if (const char* ps = std::getenv("STANLI_POISON_SCRATCH")) {
    if (std::string(ps) == "1") {
      expect_true("poison_scratch_enabled when STANLI_POISON_SCRATCH=1",
                  stanli::poison_scratch_enabled());
    }
  }
#endif
  test_parser();
  test_env_ablate_pass();
  test_ablate_unique_rows();
  test_ablate_inline_stdlib_block_loops_and_remat();
  return finish("test_ablate_pass");
}
