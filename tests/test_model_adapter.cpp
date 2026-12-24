// PureExecutorModel's double log_prob_value, value_and_grad, and log_prob_grad
// against the bare Executor::gradient they wrap: same value, same adjoints,
// bitwise, plus the rejected-point path and internal-error propagation.
#include "models.hpp"

#include "../runtime/src/pure_executor_model.hpp"
#include <stanli/compile.hpp>
#include <stanli/stanlir_jit_runner.hpp>

#include <stan/callbacks/logger.hpp>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#if !defined(_WIN32) && !defined(__EMSCRIPTEN__)
#include <sys/wait.h>
#include <unistd.h>
#endif

static int failures = 0;
static void expect(const std::string& what, bool ok) {
  if (!ok) {
    ++failures;
    std::printf("FAIL %s\n", what.c_str());
  }
}
static void expect_eq(const std::string& what, double got, double want) {
  if (got != want) {
    ++failures;
    std::printf("FAIL %-20s got %.17g want %.17g\n", what.c_str(), got, want);
  }
}
static bool bit_eq(double a, double b) {
  uint64_t ab = 0, bb = 0;
  std::memcpy(&ab, &a, sizeof(ab));
  std::memcpy(&bb, &b, sizeof(bb));
  return ab == bb;
}
static void expect_bit_eq(const std::string& what, double got, double want) {
  if (!bit_eq(got, want)) {
    uint64_t gb = 0, wb = 0;
    std::memcpy(&gb, &got, sizeof(gb));
    std::memcpy(&wb, &want, sizeof(wb));
    ++failures;
    std::printf("FAIL %-20s got %.17g (0x%016llx) want %.17g (0x%016llx)\n",
                what.c_str(), got, static_cast<unsigned long long>(gb), want,
                static_cast<unsigned long long>(wb));
  }
}
static std::string slurp(const std::string& p) {
  std::ifstream f(p);
  std::ostringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

int main() {
  using namespace stanli;

  // A rejected point is -inf. An internal invariant failing is a bug, and
  // it reaches the caller instead of passing as a rejection.
  {
    OpList g;
    const int x = g.add_slot(1, true);
    const int lp = g.add_slot(1, false);
    g.add_op(OP_CATEGORICAL, {x}, lp);  // malformed: one input
    g.result_slot = lp;
    OpListRunner ex(std::move(g));
    PureExecutorModel model(ex.executor());
    Eigen::VectorXd q(1);
    q(0) = 0.5;
    bool escaped = false;
    try {
      (void)model.log_prob_value(q);
    } catch (const std::logic_error&) {
      escaped = true;
    }
    expect("internal error escapes log_prob_value", escaped);
    Eigen::VectorXd grad;
    double f = 0;
    escaped = false;
    try {
      model.value_and_grad(q, f, grad);
    } catch (const std::logic_error&) {
      escaped = true;
    }
    expect("internal error escapes value_and_grad", escaped);
    stan::callbacks::logger logger;
    escaped = false;
    try {
      model.log_prob_grad(q, f, grad, logger);
    } catch (const std::logic_error&) {
      escaped = true;
    }
    expect("internal error escapes log_prob_grad", escaped);
  }

  {
    auto m = testmodels::eight_schools();
    OpListRunner ex(std::move(m.graph));
    testmodels::fill_eight_schools_data(m, ex);
    const int NP = 10;
    PureExecutorModel model(ex.executor());

    const double qs[3][NP] = {
        {4.0, 1.0, 0.1, -0.2, 0.3, -0.4, 0.5, -0.6, 0.7, -0.8},
        {0.0, -1.5, 1.2, 0.8, -1.1, 0.05, -0.3, 0.9, -1.4, 0.2},
        {-2.5, 0.3, -0.7, 1.5, 0.6, -0.9, 1.1, 0.4, -0.2, -1.3}};

    for (int c = 0; c < 3; ++c) {
      ex.param_ptr(m.mu)[0] = qs[c][0];
      ex.param_ptr(m.log_tau)[0] = qs[c][1];
      for (int i = 0; i < 8; ++i) ex.param_ptr(m.theta_tilde)[i] = qs[c][2 + i];
      double grad_bare[NP];
      const double lp_bare = ex.gradient(grad_bare);

      Eigen::VectorXd q(NP);
      for (int i = 0; i < NP; ++i) q(i) = qs[c][i];
      double f = 0.0;
      Eigen::VectorXd g;
      model.value_and_grad(q, f, g);

      const std::string tag = "case" + std::to_string(c);
      expect_eq(tag + " vg lp", f, lp_bare);
      for (int i = 0; i < NP; ++i)
        expect_eq(tag + " vg g" + std::to_string(i), g(i), grad_bare[i]);

      stan::callbacks::logger logger;
      model.log_prob_grad(q, f, g, logger);
      expect_eq(tag + " direct lp", f, lp_bare);
      for (int i = 0; i < NP; ++i)
        expect_eq(tag + " direct g" + std::to_string(i), g(i), grad_bare[i]);
      const double lp_val = model.log_prob_value(q);
      expect_eq(tag + " direct value", lp_val, lp_bare);
    }
  }

  {
    const std::string mir = slurp("tests/fixtures/rejectprint.mir");
    DataMap d = DataMap::from_json("{\"N\": 200, \"lim\": 2.5}");
    CompiledModel cm = compile_model(mir, d);
    Executor ex(std::move(cm.program));
    PureExecutorModel model(ex);
    const int64_t n = ex.n_params();

    Eigen::VectorXd q(n);
    for (int64_t i = 0; i < n; ++i) q(i) = 0.1;
    double f = 0.0;
    Eigen::VectorXd g;
    model.value_and_grad(q, f, g);
    expect("rejected point is -inf", std::isinf(f) && f < 0);
    for (int64_t i = 0; i < n; ++i)
      expect_eq("rejected g" + std::to_string(i), g(i), 0.0);

    stan::callbacks::logger logger;
    model.log_prob_grad(q, f, g, logger);
    expect("rejected direct lp is -inf", std::isinf(f) && f < 0);
    for (int64_t i = 0; i < n; ++i)
      expect_eq("rejected direct g" + std::to_string(i), g(i), 0.0);
    const double lp_val = model.log_prob_value(q);
    expect("rejected direct value is -inf", std::isinf(lp_val) && lp_val < 0);
  }

  // Reuse one pre-sized gradient vector across valid, rejected, and valid
  // proposals. The rejected proposal must be -inf with every component zero,
  // and the valid proposal after it must match a fresh executor bit for bit.
  {
    const std::string mir = slurp("tests/fixtures/island_guard_chain.mir");
    const std::string data = slurp("tests/fixtures/island_guard_chain.json");
    CompiledModel cm = compile_model(mir, DataMap::from_json(data));
    Executor ex(std::move(cm.program));
    PureExecutorModel model(ex);
    const int64_t n = ex.n_params();
    expect("reuse: two parameters", n == 2);

    const double points[3][2] = {{-1.5, 2.0}, {0.0, -1.0}, {3.0, 1.5}};
    auto fresh = [&](const double* p, double& f, Eigen::VectorXd& g) {
      CompiledModel cm2 = compile_model(mir, DataMap::from_json(data));
      Executor ex2(std::move(cm2.program));
      PureExecutorModel model2(ex2);
      Eigen::VectorXd q(n);
      for (int64_t i = 0; i < n; ++i) q(i) = p[i];
      stan::callbacks::logger logger;
      model2.log_prob_grad(q, f, g, logger);
    };

    Eigen::VectorXd grad(n);
    const double* storage = grad.data();
    stan::callbacks::logger logger;
    for (int k = 0; k < 3; ++k) {
      const std::string tag = "reuse point" + std::to_string(k);
      Eigen::VectorXd q(n);
      for (int64_t i = 0; i < n; ++i) q(i) = points[k][i];
      double f = 0;
      model.log_prob_grad(q, f, grad, logger);
      expect(tag + " kept the vector's storage",
             grad.data() == storage && grad.size() == n);
      if (k == 1) {
        expect(tag + " rejected is -inf", std::isinf(f) && f < 0);
        for (int64_t i = 0; i < n; ++i)
          expect_eq(tag + " g" + std::to_string(i), grad(i), 0.0);
        continue;
      }
      double f_fresh = 0;
      Eigen::VectorXd g_fresh;
      fresh(points[k], f_fresh, g_fresh);
      expect(tag + " is finite", std::isfinite(f));
      expect_eq(tag + " lp", f, f_fresh);
      for (int64_t i = 0; i < n; ++i) {
        expect(tag + " g" + std::to_string(i) + " nonzero", grad(i) != 0.0);
        expect_eq(tag + " g" + std::to_string(i), grad(i), g_fresh(i));
      }
    }
  }

  // Exercise the steady-state native FastGradFn path: engagement after JIT
  // compiles, bitwise parity for log_prob_grad and neg_log_prob_grad (including
  // signed zero on rejection), single-eval rejection counting, error logging,
  // reverse() gate clearing, lazy output readback, reduce-context invalidation,
  // and POSIX fork recovery.
  {
    const std::string mir = slurp("tests/fixtures/island_guard_chain.mir");
    const std::string data = slurp("tests/fixtures/island_guard_chain.json");
    ir::set_jit_compile_default(ir::JitCompile::Inline);
    CompiledModel cm = compile_model(mir, DataMap::from_json(data));
    Executor ex(std::move(cm.program));
    PureExecutorModel model(ex);
    const int64_t n = ex.n_params();
    expect("fastgrad: two parameters", n == 2);

    struct CaptureLogger : stan::callbacks::logger {
      int errors = 0;
      void error(const std::string&) override { ++errors; }
    };

    Eigen::VectorXd q_ok(n), q_bad(n), q_ok2(n);
    q_ok << -1.5, 2.0;
    q_bad << 0.0, -1.0;
    q_ok2 << 3.0, 1.5;

    // Baseline values before JIT compiles (or with interpreter).
    double f_ref = 0.0, f_ref2 = 0.0;
    Eigen::VectorXd g_ref(n), g_ref2(n);
    CaptureLogger ref_log;
    model.log_prob_grad(q_ok, f_ref, g_ref, ref_log);
    model.log_prob_grad(q_ok2, f_ref2, g_ref2, ref_log);

    // Warm until JIT compiles and binds fast_grad (Auto compiles at run 16).
    double f = 0.0;
    Eigen::VectorXd g(n);
    CaptureLogger log;
    for (int i = 0; i < 20; ++i) model.log_prob_grad(q_ok, f, g, log);
    if (ir::jit_available()) {
      expect("fastgrad: engaged after native JIT compile",
             static_cast<bool>(ex.fast_grad()));
    }

    // Valid call on fast path matches reference bit-for-bit.
    const int64_t before_valid = ex.n_grad_evals();
    model.log_prob_grad(q_ok, f, g, log);
    expect("fastgrad: valid eval counted once",
           ex.n_grad_evals() == before_valid + 1);
    expect_bit_eq("fastgrad: lp", f, f_ref);
    for (int64_t i = 0; i < n; ++i)
      expect_bit_eq("fastgrad: g" + std::to_string(i), g(i), g_ref(i));

    // Negated path matches negated reference bit-for-bit.
    double nf = 0.0;
    Eigen::VectorXd ng(n);
    model.neg_log_prob_grad(q_ok, nf, ng, log);
    expect_bit_eq("fastgrad: neg lp", nf, -f_ref);
    for (int64_t i = 0; i < n; ++i)
      expect_bit_eq("fastgrad: neg g" + std::to_string(i), ng(i), -g_ref(i));

    // reverse() must fail because fast grad leaves reverse_ready_ false.
    bool rev_threw = false;
    try {
      double tmp[2] = {};
      ex.reverse(tmp, 1.0);
    } catch (const std::logic_error&) {
      rev_threw = true;
    }
    expect("fastgrad: reverse requires fresh forward", rev_threw);

    // Lazy output readback after fast grad reflects q_ok2 (not q_ok), and
    // ex.params_data() stays coherent so a bare ex.forward() matches.
    model.log_prob_grad(q_ok2, f, g, log);
    expect_bit_eq("fastgrad: ok2 lp", f, f_ref2);
    for (int64_t i = 0; i < n; ++i)
      expect_bit_eq("fastgrad: params q_ok2[" + std::to_string(i) + "]",
                    ex.params_data()[i], q_ok2(i));
    if (ex.model().slot_lens.size() > 1 && ex.model().slot_lens[1] > 0) {
      const double* out_fast = ex.value_ptr(1);
      const int64_t out_len = ex.model().slot_lens[1];
      std::vector<double> fast_vals(out_fast, out_fast + out_len);
      (void)ex.forward();
      const double* out_fwd = ex.value_ptr(1);
      for (int64_t i = 0; i < out_len; ++i)
        expect_bit_eq("fastgrad: out" + std::to_string(i), fast_vals[i],
                      out_fwd[i]);
    }

    // Re-engage fast path after forward(), then test rejection: must NOT
    // re-evaluate the model (n_grad_evals increments by exactly 1), must log,
    // leave params_data() coherent with q_bad, and neg_log_prob_grad must
    // preserve +inf and -0.0.
    model.log_prob_grad(q_ok, f, g, log);
    const int64_t before_rej = ex.n_grad_evals();
    CaptureLogger rej_log;
    model.neg_log_prob_grad(q_bad, nf, ng, rej_log);
    expect("fastgrad: reject counted once",
           ex.n_grad_evals() == before_rej + 1);
    expect("fastgrad: reject logged", rej_log.errors > 0);
    for (int64_t i = 0; i < n; ++i)
      expect_bit_eq("fastgrad: params q_bad[" + std::to_string(i) + "]",
                    ex.params_data()[i], q_bad(i));
    expect("fastgrad: reject neg lp is +inf", std::isinf(nf) && nf > 0);
    for (int64_t i = 0; i < n; ++i) {
      expect("fastgrad: reject neg g is -0.0",
             ng(i) == 0.0 && std::signbit(ng(i)));
    }

    // Recovery on valid point immediately after rejection matches bitwise.
    model.log_prob_grad(q_ok2, f, g, log);
    expect_bit_eq("fastgrad: post-reject lp", f, f_ref2);
    for (int64_t i = 0; i < n; ++i)
      expect_bit_eq("fastgrad: post-reject g" + std::to_string(i), g(i),
                    g_ref2(i));

    // set_reduce_context() change invalidates fast_grad().
    auto* dummy_ctx = reinterpret_cast<ReduceExecutionContext*>(uintptr_t{1});
    ex.set_reduce_context(dummy_ctx);
    expect("fastgrad: cleared on reduce context change", !ex.fast_grad());
    ex.set_reduce_context(nullptr);
    model.log_prob_grad(q_ok, f, g, log);
    expect_bit_eq("fastgrad: post-reduce lp", f, f_ref);

#if !defined(_WIN32) && !defined(__EMSCRIPTEN__)
    if (ex.fast_grad()) {
      const pid_t pid = fork();
      expect("fastgrad: fork succeeded", pid >= 0);
      if (pid == 0) {
        double cf = 0.0;
        Eigen::VectorXd cg(n);
        CaptureLogger clog;
        model.neg_log_prob_grad(q_ok, cf, cg, clog);
        bool ok = bit_eq(cf, -f_ref);
        for (int64_t i = 0; i < n; ++i) ok = ok && bit_eq(cg(i), -g_ref(i));
        _exit(ok ? 0 : 1);
      } else if (pid > 0) {
        int status = 0;
        waitpid(pid, &status, 0);
        expect("fastgrad: child recovered after fork",
               WIFEXITED(status) && WEXITSTATUS(status) == 0);
      }

      // Reproduce fork recovery through forward() + reverse() before calling
      // gradient() / log_prob_grad() on the previously cached FastGradFn ctx.
      const pid_t pid2 = fork();
      expect("fastgrad: fork2 succeeded", pid2 >= 0);
      if (pid2 == 0) {
        Eigen::Map<Eigen::VectorXd>(ex.params_data(), n) = q_ok;
        const double fwd_lp = ex.forward();
        Eigen::VectorXd rg(n), cg(n), cg2(n);
        ex.reverse(rg.data(), 1.0);
        bool ok = bit_eq(fwd_lp, f_ref);
        for (int64_t i = 0; i < n; ++i) ok = ok && bit_eq(rg(i), g_ref(i));
        double cf = 0.0;
        CaptureLogger clog;
        model.log_prob_grad(q_ok2, cf, cg, clog);
        ok = ok && bit_eq(cf, f_ref2);
        for (int64_t i = 0; i < n; ++i) ok = ok && bit_eq(cg(i), g_ref2(i));
        Eigen::Map<Eigen::VectorXd>(ex.params_data(), n) = q_ok;
        const double gf = ex.gradient(cg2.data());
        ok = ok && bit_eq(gf, f_ref);
        for (int64_t i = 0; i < n; ++i) ok = ok && bit_eq(cg2(i), g_ref(i));
        _exit(ok ? 0 : 1);
      } else if (pid2 > 0) {
        int status = 0;
        waitpid(pid2, &status, 0);
        expect("fastgrad: child recovered after fork + forward/reverse",
               WIFEXITED(status) && WEXITSTATUS(status) == 0);
      }
    }
#endif
  }

  // Rejection policy: only std::domain_error rejects a proposed point; every
  // other exception (FatalError, out_of_range, invalid_argument, length_error,
  // runtime_error, logic_error, bad_alloc) ends the run.
  {
    const std::domain_error dom("dom");
    const std::invalid_argument inv("inv");
    const std::out_of_range oor("oor");
    const std::length_error len("len");
    const std::runtime_error rt("rt");
    const std::logic_error logic("logic");
    const std::bad_alloc ba;
    const FatalError fe("fatal");
    expect("rejection: domain_error rejects",
           rejects_point(dom) && !ends_run(dom));
    expect("rejection: invalid_argument ends run",
           !rejects_point(inv) && ends_run(inv));
    expect("rejection: out_of_range ends run",
           !rejects_point(oor) && ends_run(oor));
    expect("rejection: length_error ends run",
           !rejects_point(len) && ends_run(len));
    expect("rejection: runtime_error ends run",
           !rejects_point(rt) && ends_run(rt));
    expect("rejection: logic_error ends run",
           !rejects_point(logic) && ends_run(logic));
    expect("rejection: bad_alloc ends run", !rejects_point(ba) && ends_run(ba));
    expect("rejection: FatalError ends run",
           !rejects_point(fe) && ends_run(fe));
  }

  if (failures == 0) std::printf("test_model_adapter OK\n");
  return failures == 0 ? 0 : 1;
}
