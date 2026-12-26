// Track U6b Phase 1: compile-time integer upper-bound tracking, bounded
// runtime-sized container declarations, bounded 1D/2D slices, runtime-checked
// indexing/assignment, shape queries, masked elementwise ops, and bounded
// reductions across both InterpRunner and JitRunner (with STANLI_VERIFY_IR=1
// and STANLI_POISON_SCRATCH=1).
#include "expect.hpp"

#include <stanli/compile.hpp>
#include <stanli/data.hpp>
#include <stanli/stanc_result.hpp>
#include <stanli/stanlir.hpp>
#include <stanli/stanlir_jit_runner.hpp>
#include <stanli/stanlir_model_runner.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using namespace stanli;

namespace {

int g_cases = 0;

struct Eval {
  double lp = 0.0;
  std::vector<double> grad;
};

CompiledModel compile_source(const std::string& name, const std::string& src,
                             const std::string& data_json = "{}") {
  const StancResult r = embedded_stanc_compile(
      src.c_str(), (name + ".stan").c_str(), nullptr, 0, 0);
  if (!r.mir) {
    std::fprintf(stderr, "%s: stanc3: %s\n", name.c_str(), r.error.c_str());
    throw std::runtime_error(name + " failed stanc3 compilation");
  }
  return compile_model(*r.mir, DataMap::from_json(data_json));
}

Eval eval_interp(const ir::StanLirProgram& prog,
                 const std::vector<double>& params) {
  ir::InterpRunner runner(*prog.module, prog.ad, prog.plain_fn);
  Eval out;
  out.grad.assign(params.size(), 0.0);
  out.lp = runner.gradient(params.data(), 1.0, out.grad.data());
  return out;
}

Eval eval_jit(const ir::StanLirProgram& prog, const std::vector<double>& params,
              const std::string& label, bool expect_throw = false) {
  ir::InterpRunner runner(*prog.module, prog.ad, prog.plain_fn);
  ir::JitPolicy policy;
  policy.mode = ir::JitMode::Force;
  policy.count_runs = true;
  ir::JitEntries e;
  e.fwd = prog.ad.fwdbwd_fn != ir::kNone ? prog.ad.fwdbwd_fn : prog.ad.fwd_fn;
  e.bwd = prog.ad.fwdbwd_fn != ir::kNone ? ir::kNone : prog.ad.bwd_fn;
  e.write_array = prog.plain_fn;
  auto jit = ir::JitRunner::compile(*prog.module, e, policy, label);
  expect_true(label + " JIT compiled", jit && jit->compiled());
  runner.set_jit(jit);
  Eval out;
  out.grad.assign(params.size(), 0.0);
  try {
    out.lp = runner.gradient(params.data(), 1.0, out.grad.data());
  } catch (const std::exception&) {
    if (!expect_throw) throw;
    expect_true(label + " JIT ran before throwing", jit->jit_runs() > 0);
    throw;
  }
  expect_true(label + " JIT ran native entry", jit->jit_runs() > 0);
  return out;
}

std::vector<double> central_fd(const ir::StanLirProgram& prog,
                               const std::vector<double>& params,
                               double eps = 1e-6) {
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

void check_close(const std::string& label, double got, double want,
                 double rel_tol = 1e-11) {
  const double scale = std::max(1.0, std::fabs(want));
  const double diff = std::fabs(got - want);
  if (!(diff <= rel_tol * scale)) {
    std::fprintf(stderr, "FAIL %s: got=%.17g want=%.17g diff=%.3e tol=%.3e\n",
                 label.c_str(), got, want, diff, rel_tol * scale);
    ++failures;
  }
}

void check_eval(const std::string& label, const std::string& src,
                const std::string& data_json, const std::vector<double>& params,
                const std::function<void(const Eval&)>& check_fn,
                bool check_fd = true) {
  const CompiledModel cm = compile_source(label, src, data_json);
  const Eval interp = eval_interp(*cm.program.program, params);
  check_fn(interp);
  ++g_cases;
  if (check_fd && !params.empty()) {
    const std::vector<double> fd = central_fd(*cm.program.program, params);
    for (size_t i = 0; i < params.size(); ++i) {
      check_close(label + " fd grad[" + std::to_string(i) + "]", interp.grad[i],
                  fd[i], 1e-5);
    }
  }
  if (ir::jit_available()) {
    const Eval jit = eval_jit(*cm.program.program, params, label);
    check_close(label + " jit==interp lp", jit.lp, interp.lp, 1e-12);
    for (size_t i = 0; i < params.size(); ++i)
      check_close(label + " jit==interp grad[" + std::to_string(i) + "]",
                  jit.grad[i], interp.grad[i], 1e-12);
    ++g_cases;
  }
}

void check_throws(const std::string& label, const std::string& src,
                  const std::string& data_json,
                  const std::vector<double>& params) {
  const CompiledModel cm = compile_source(label, src, data_json);
  bool interp_threw = false;
  try {
    (void)eval_interp(*cm.program.program, params);
  } catch (const std::exception&) {
    interp_threw = true;
  }
  expect_true(label + " interp throws", interp_threw);
  ++g_cases;
  if (ir::jit_available()) {
    bool jit_threw = false;
    try {
      (void)eval_jit(*cm.program.program, params, label, /*expect_throw=*/true);
    } catch (const std::exception&) {
      jit_threw = true;
    }
    expect_true(label + " jit throws", jit_threw);
    ++g_cases;
  }
}

void test_bounded_decls_and_bounds() {
  // Bounds from min(), max(), if (k <= N), while (k < N), for (i in 1:N),
  // and conservative union across branches.
  const std::string src = R"(
    data { int raw_k; }
    parameters { vector[5] x; real flag; }
    model {
      int k = max(0, min(raw_k, 5));
      vector[k] tmp;
      row_vector[k] rtmp;
      array[k] real atmp;
      array[k] int itmp;
      for (i in 1:k) {
        tmp[i] = x[i] * 2.0;
        rtmp[i] = x[i] + 0.5;
        atmp[i] = x[i] - 0.25;
        itmp[i] = i;
      }
      int m = (flag > 0) ? 2 : 4;
      matrix[m, m] M;
      for (j in 1:m)
        for (i in 1:m)
          M[i, j] = x[i] + 0.1 * j;
      // Verify shape queries return runtime active dims, not max capacities.
      real sh = rows(tmp) + cols(rtmp) + size(atmp) + num_elements(itmp)
              + rows(M) + cols(M) + num_elements(M);
      target += sum(tmp) + sum(rtmp) + sum(atmp) + sum(itmp) + sum(M) + sh;
    }
  )";
  std::vector<double> p{0.2, 0.5, 0.9, 1.3, -0.4, 1.0};
  auto expected = [&](int k, int m) {
    double acc = 0.0;
    for (int i = 0; i < k; ++i) {
      acc += p[i] * 2.0 + (p[i] + 0.5) + (p[i] - 0.25) + (i + 1);
    }
    for (int j = 1; j <= m; ++j)
      for (int i = 1; i <= m; ++i) acc += p[i - 1] + 0.1 * j;
    acc += 4 * k + 2 * m + m * m;
    return acc;
  };
  check_eval("bounded_decls_k0", src, R"({"raw_k": -3})", p,
             [&](const Eval& e) {
               check_close("bounded_decls_k0 lp", e.lp, expected(0, 2));
             });
  check_eval("bounded_decls_k1", src, R"({"raw_k": 1})", p, [&](const Eval& e) {
    check_close("bounded_decls_k1 lp", e.lp, expected(1, 2));
  });
  check_eval("bounded_decls_k3", src, R"({"raw_k": 3})", p, [&](const Eval& e) {
    check_close("bounded_decls_k3 lp", e.lp, expected(3, 2));
  });
  std::vector<double> p_m4 = p;
  p_m4.back() = -1.0;
  check_eval("bounded_decls_k5_m4", src, R"({"raw_k": 9})", p_m4,
             [&](const Eval& e) {
               check_close("bounded_decls_k5_m4 lp", e.lp, expected(5, 4));
             });

  // Parameter-controlled k in if (k >= 0 && k <= 4) and while (t < 4).
  const std::string guard_src = R"(
    parameters { vector[4] v; real flag; }
    model {
      int k = (flag > 0) ? 3 : 1;
      if (k >= 0 && k <= 4) {
        vector[k] sub;
        for (i in 1:k) sub[i] = v[i] * v[i];
        target += sum(sub) + rows(sub);
      }
      int t = 1;
      real acc = 0.0;
      while (t < 4) {
        vector[t] w;
        for (j in 1:t) w[j] = v[j];
        acc += sum(w);
        t += 1;
      }
      target += acc;
    }
  )";
  check_eval("bounded_if_while_pos", guard_src, "{}", {0.3, 0.7, 1.1, 1.5, 1.0},
             [](const Eval& e) {
               double want = (0.09 + 0.49 + 1.21) + 3.0;
               want += 0.3 + (0.3 + 0.7) + (0.3 + 0.7 + 1.1);
               check_close("bounded_if_while_pos lp", e.lp, want);
             });
  check_eval("bounded_if_while_neg", guard_src, "{}",
             {0.3, 0.7, 1.1, 1.5, -1.0}, [](const Eval& e) {
               double want = 0.09 + 1.0;
               want += 0.3 + (0.3 + 0.7) + (0.3 + 0.7 + 1.1);
               check_close("bounded_if_while_neg lp", e.lp, want);
             });
}

void test_bounded_nan_padding_and_ops() {
  // Fill unused padding lanes with NaN; verify bounded slices, elementwise ops
  // (incl. log/inv_Phi which would throw on 0!), and reductions never leak NaN
  // or trigger domain checks on inactive padding lanes.
  const std::string src = R"(
    parameters { vector[5] x; matrix[4, 4] M; real flag; }
    model {
      int k = (flag > 0) ? 3 : 1;
      // Poison inactive tail lanes with NaN in local copies.
      vector[5] xp = x;
      matrix[4, 4] Mp = M;
      for (i in (k + 1):5) xp[i] = not_a_number();
      for (j in 1:4)
        for (i in 1:4)
          if (i > k || j > k) Mp[i, j] = not_a_number();

      vector[k] vk = xp[1:k];
      vector[k] vl = log(vk);
      vector[k] vi = inv_Phi(vk);
      vector[k] vs = vl + vi;
      matrix[k, k] Mk = Mp[1:k, 1:k];
      matrix[k, k] Ml = log(Mk);
      target += sum(vs) + mean(vk) + sd(vk) + variance(vk)
              + min(vk) + max(vk) + prod(vk) + log_sum_exp(vk)
              + dot_product(vk, vl) + dot_self(vk) + squared_distance(vk, vl)
              + sum(Ml) + rows(Mk) + cols(Mk);
    }
  )";
  // Values strictly in (0, 1) so log and inv_Phi succeed on active lanes.
  std::vector<double> p{0.2, 0.4, 0.6, 0.8, 0.9};
  for (int k = 1; k <= 16; ++k) p.push_back(0.05 * k);
  p.push_back(1.0);  // k = 3
  check_eval("bounded_nan_pad_k3", src, "{}", p, [](const Eval& e) {
    expect_true("bounded_nan_pad_k3 finite lp", std::isfinite(e.lp));
    for (size_t i = 0; i < e.grad.size(); ++i)
      expect_true("bounded_nan_pad_k3 finite grad", std::isfinite(e.grad[i]));
    // Poisoned tail entries x[4], x[5] must have exact 0 gradient.
    check_close("bounded_nan_pad_k3 grad x[4]", e.grad[3], 0.0, 1e-12);
    check_close("bounded_nan_pad_k3 grad x[5]", e.grad[4], 0.0, 1e-12);
  });
  p.back() = -1.0;  // k = 1 (singleton sd/variance == 0, still checks no NaN!)
  check_eval("bounded_nan_pad_k1", src, "{}", p, [](const Eval& e) {
    expect_true("bounded_nan_pad_k1 finite lp", std::isfinite(e.lp));
    for (size_t i = 0; i < e.grad.size(); ++i)
      expect_true("bounded_nan_pad_k1 finite grad", std::isfinite(e.grad[i]));
    check_close("bounded_nan_pad_k1 grad x[2]", e.grad[1], 0.0, 1e-12);
  });
}

void test_bounded_runtime_errors() {
  // Indexing tmp[k + 1] where k < max_cap MUST throw out_of_range!
  const std::string oob_idx_src = R"(
    data { int raw_k; }
    parameters { vector[5] x; }
    model {
      int k = max(0, min(raw_k, 5));
      vector[k] tmp;
      for (i in 1:k) tmp[i] = x[i];
      target += tmp[k + 1];
    }
  )";
  check_throws("bounded_oob_read", oob_idx_src, R"({"raw_k": 2})",
               {1, 2, 3, 4, 5});

  const std::string oob_write_src = R"(
    data { int raw_k; }
    parameters { vector[5] x; }
    model {
      int k = max(0, min(raw_k, 5));
      vector[k] tmp;
      tmp[k + 1] = x[1];
      target += sum(tmp);
    }
  )";
  check_throws("bounded_oob_write", oob_write_src, R"({"raw_k": 2})",
               {1, 2, 3, 4, 5});

  // Matrix indexing against runtime dims, not static capacity.
  const std::string oob_mat_src = R"(
    data { int raw_r; int raw_c; }
    parameters { real x; }
    model {
      int r = max(0, min(raw_r, 4));
      int c = max(0, min(raw_c, 4));
      matrix[r, c] M;
      M[r + 1, 1] = x;
      target += sum(M);
    }
  )";
  check_throws("bounded_mat_oob_write", oob_mat_src,
               R"({"raw_r": 2, "raw_c": 2})", {1.0});

  // Mismatched runtime lengths in elementwise binary op and dot_product.
  const std::string mismatch_ew_src = R"(
    data { int raw_k1; int raw_k2; }
    parameters { vector[4] x; }
    model {
      int k1 = max(0, min(raw_k1, 4));
      int k2 = max(0, min(raw_k2, 4));
      vector[k1] a;
      vector[k2] b;
      target += sum(a + b) + sum(x);
    }
  )";
  check_throws("bounded_ew_mismatch", mismatch_ew_src,
               R"({"raw_k1": 2, "raw_k2": 3})", {1, 2, 3, 4});

  const std::string mismatch_dp_src = R"(
    data { int raw_k1; int raw_k2; }
    parameters { vector[4] x; }
    model {
      int k1 = max(0, min(raw_k1, 4));
      int k2 = max(0, min(raw_k2, 4));
      vector[k1] a;
      vector[k2] b;
      target += dot_product(a, b) + sum(x);
    }
  )";
  check_throws("bounded_dp_mismatch", mismatch_dp_src,
               R"({"raw_k1": 2, "raw_k2": 3})", {1, 2, 3, 4});

  // Empty mean / sd / variance on bounded container throw.
  for (const char* fn : {"mean", "sd", "variance"}) {
    const std::string es = std::string(R"(
      data { int raw_k; }
      parameters { vector[4] x; }
      model {
        int k = max(0, min(raw_k, 4));
        vector[k] a = x[1:k];
        target += )") + fn +
                           "(a); }";
    check_throws(std::string("bounded_empty_") + fn, es, R"({"raw_k": 0})",
                 {1, 2, 3, 4});
  }
}

}  // namespace

int main() {
  test_bounded_decls_and_bounds();
  test_bounded_nan_padding_and_ops();
  test_bounded_runtime_errors();
  std::printf("test_bounded_containers: %d cases\n", g_cases);
  return finish("test_bounded_containers");
}
