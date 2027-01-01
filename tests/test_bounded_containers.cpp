// Track U6b Phase 1: compile-time integer upper-bound tracking, bounded
// runtime-sized container declarations, bounded 1D/2D slices, runtime-checked
// indexing/assignment, shape queries, masked elementwise ops, and bounded
// reductions across both InterpRunner and JitRunner (with STANLI_VERIFY_IR=1
// and STANLI_POISON_SCRATCH=1).
#include "model_test.hpp"

#include <stanli/compile.hpp>
#include <stanli/data.hpp>
#include <stanli/optable.hpp>
#include <stanli/stanc_result.hpp>
#include <stanli/stanlir.hpp>
#include <stanli/stanlir_jit_runner.hpp>
#include <stanli/stanlir_model_runner.hpp>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

using namespace stanli;

namespace {

int g_cases = 0;

using Eval = stanli::test::ModelEval;

CompiledModel compile_source(const std::string& name, const std::string& src,
                             const std::string& data_json = "{}") {
  return stanli::test::compile_model_source(name, src, data_json);
}
Eval eval_interp(const ir::StanLirProgram& prog,
                 const std::vector<double>& params) {
  return stanli::test::eval_model_interp(prog, params);
}
Eval eval_jit(const ir::StanLirProgram& prog, const std::vector<double>& params,
              const std::string& label, bool expect_throw = false) {
  return stanli::test::eval_model_jit(prog, params, label, expect_throw);
}
std::vector<double> central_fd(const ir::StanLirProgram& prog,
                               const std::vector<double>& params,
                               double eps = 1e-6) {
  return stanli::test::model_central_fd(prog, params, eps);
}
void check_close(const std::string& label, double got, double want,
                 double rel_tol = 1e-11) {
  stanli::test::check_model_close(label, got, want, rel_tol);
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

bool is_expected_domain_error(const std::string& msg) {
  static const char* const kAllowed[] = {
      "bound",      "index",     "size",        "shape",    "mismatch",
      "dimension",  "must be",   "must not be", "out of",   "range",
      "positive",   "symmetric", "cholesky",    "definite", "singular",
      "square",     "empty",     "invalid",     "domain",   "reject",
      "non-finite", "finite",    "upper",       "lower",    "exceed",
      "capacity",   "length",    "row",         "col",      "order",
      "argument",   "simplex",
  };
  std::string lower;
  lower.reserve(msg.size());
  for (char c : msg) lower.push_back((char)std::tolower((unsigned char)c));
  if (lower.find("internal error") != std::string::npos ||
      lower.find("invariant") != std::string::npos ||
      lower.find("assertion") != std::string::npos) {
    return false;
  }
  for (const char* tok : kAllowed) {
    if (lower.find(tok) != std::string::npos) return true;
  }
  return false;
}

void check_throws(const std::string& label, const std::string& src,
                  const std::string& data_json,
                  const std::vector<double>& params) {
  const CompiledModel cm = compile_source(label, src, data_json);
  bool interp_threw = false;
  std::string interp_msg;
  try {
    (void)eval_interp(*cm.program.program, params);
  } catch (const std::exception& e) {
    interp_threw = true;
    interp_msg = e.what();
  }
  expect_true(label + " interp throws", interp_threw);
  if (interp_threw) {
    expect_true(label + " interp domain error: " + interp_msg,
                is_expected_domain_error(interp_msg));
  }
  ++g_cases;
  if (ir::jit_available()) {
    bool jit_threw = false;
    std::string jit_msg;
    try {
      (void)eval_jit(*cm.program.program, params, label, /*expect_throw=*/true);
    } catch (const std::exception& e) {
      jit_threw = true;
      jit_msg = e.what();
    }
    expect_true(label + " jit throws", jit_threw);
    if (jit_threw) {
      expect_true(label + " jit domain error: " + jit_msg,
                  is_expected_domain_error(jit_msg));
    }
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

bool has_opcode(const ir::StanLirProgram& prog, uint16_t opcode) {
  for (const ir::KernelSite& s : prog.module->sites)
    if (s.opcode == opcode) return true;
  return false;
}

void test_bounded_linalg_and_mvn() {
  // End-to-end Stan-source tests for all 11 dynamic linear-algebra operations
  // with genuinely runtime parameter-driven (k, r, c) (never constant-folded),
  // NaN-poisoned unused padding lanes, k = 0, 1, 3, 4, exact opcode presence
  // assertions, and parity against static Stan reference models + central FD.
  const std::string src = R"(
    parameters {
      vector[4] y;
      vector[4] mu;
      vector[4] v;
      matrix[4, 4] A;
      matrix[4, 4] B;
      row_vector[4] rv;
      real fk;
      real fr;
      real fc;
    }
    model {
      int k = 0;
      if (fk > 0.5) k += 1;
      if (fk > 1.5) k += 1;
      if (fk > 2.5) k += 1;
      if (fk > 3.5) k += 1;
      int r = 0;
      if (fr > 0.5) r += 1;
      if (fr > 1.5) r += 1;
      if (fr > 2.5) r += 1;
      if (fr > 3.5) r += 1;
      int c = 0;
      if (fc > 0.5) c += 1;
      if (fc > 1.5) c += 1;
      if (fc > 2.5) c += 1;
      if (fc > 3.5) c += 1;
      // Build SPD base matrix S = A * A' + I, then poison inactive padding!
      matrix[4, 4] S = A * A' + diag_matrix(rep_vector(1.5, 4));
      vector[4] yp = y;
      vector[4] mup = mu;
      vector[4] vp = v;
      matrix[4, 4] Sp = S;
      matrix[4, 4] Ap = A;
      matrix[4, 4] Bp = B;
      row_vector[4] rvp = rv;
      for (i in 1:4) {
        if (i > k) {
          yp[i] = not_a_number();
          mup[i] = not_a_number();
          vp[i] = not_a_number();
          rvp[i] = not_a_number();
        }
      }
      for (j in 1:4)
        for (i in 1:4) {
          if (i > k || j > k) Sp[i, j] = not_a_number();
          if (i > r || j > k) Ap[i, j] = not_a_number();
          if (i > k || j > c) Bp[i, j] = not_a_number();
        }
      matrix[k, k] Sk = Sp[1:k, 1:k];
      matrix[k, k] L = cholesky_decompose(Sk);
      vector[k] yk = yp[1:k];
      vector[k] muk = mup[1:k];
      vector[k] vk = vp[1:k];
      matrix[r, k] Ark = Ap[1:r, 1:k];
      matrix[k, c] Bkc = Bp[1:k, 1:c];
      row_vector[k] rvk = rvp[1:k];

      vector[k] sol_tri = mdivide_left_tri_low(L, vk);
      vector[k] sol_spd = mdivide_left_spd(Sk, vk);
      matrix[k, c] sol_tri_m = mdivide_left_tri_low(L, Bkc);
      matrix[k, c] sol_spd_m = mdivide_left_spd(Sk, Bkc);
      matrix[k, k] invS = inverse_spd(Sk);
      real ldet = log_determinant_spd(Sk);
      real detv = determinant(Sk);
      real lmn_c = multi_normal_cholesky_lpdf(yk | muk, L);
      real lmn = 0.0;
      if (k > 0) lmn = multi_normal_lpdf(yk | muk, Sk);
      real qf_v = quad_form(Sk, vk);
      matrix[c, c] qf_m = quad_form(Sk, Bkc);
      matrix[k, k] qfd = quad_form_diag(Sk, vk);
      matrix[r, c] mm = Ark * Bkc;
      vector[r] mv = Ark * vk;
      row_vector[c] rvm = rvk * Bkc;
      real rv_v = rvk * vk;
      matrix[k, k] outer_vv = vk * rvk;
      real ldet2 = log_determinant_spd(Sk + Sk);

      target += sum(sol_tri) + sum(sol_spd) + sum(sol_tri_m) + sum(sol_spd_m)
              + sum(invS) + ldet + 0.01 * detv + lmn_c + lmn
              + qf_v + sum(qf_m) + sum(qfd)
              + sum(mm) + sum(mv) + sum(rvm) + rv_v
              + sum(outer_vv) + ldet2;
    }
  )";
  // Verify first-class kDyn IR and native whitelisted kernel opcodes.
  const CompiledModel cm = compile_source("bounded_linalg_all", src, "{}");
  expect_true("bounded_linalg emitted kDyn IR",
              ir::has_dyn_ir(*cm.program.program->module));
  for (uint16_t op : {OP_CHOLESKY, OP_MDIVIDE_LEFT_TRI_LOW,
                      OP_MULTI_NORMAL_CHOL_LPDF, OP_QUAD_FORM}) {
    expect_true("bounded_linalg emitted opcode " + std::to_string(op),
                has_opcode(*cm.program.program, op));
  }
  // Static exact reference for a fixed (k, r, c).
  const std::string ref_src = R"(
    data { int k; int r; int c; }
    parameters {
      vector[4] y;
      vector[4] mu;
      vector[4] v;
      matrix[4, 4] A;
      matrix[4, 4] B;
      row_vector[4] rv;
    }
    model {
      matrix[4, 4] S = A * A' + diag_matrix(rep_vector(1.5, 4));
      matrix[k, k] Sk = S[1:k, 1:k];
      matrix[k, k] L = cholesky_decompose(Sk);
      vector[k] yk = y[1:k];
      vector[k] muk = mu[1:k];
      vector[k] vk = v[1:k];
      matrix[r, k] Ark = A[1:r, 1:k];
      matrix[k, c] Bkc = B[1:k, 1:c];
      row_vector[k] rvk = rv[1:k];
      real acc = 0.0;
      if (k > 0) {
        acc += sum(mdivide_left_tri_low(L, vk));
        acc += sum(mdivide_left_spd(Sk, vk));
        if (c > 0) {
          acc += sum(mdivide_left_tri_low(L, Bkc));
          acc += sum(mdivide_left_spd(Sk, Bkc));
          acc += sum(quad_form(Sk, Bkc));
        }
        acc += sum(inverse_spd(Sk));
        acc += log_determinant_spd(Sk);
        acc += 0.01 * determinant(Sk);
        acc += multi_normal_cholesky_lpdf(yk | muk, L);
        acc += multi_normal_lpdf(yk | muk, Sk);
        acc += quad_form(Sk, vk);
        acc += sum(quad_form_diag(Sk, vk));
        if (r > 0 && c > 0) acc += sum(Ark * Bkc);
        if (r > 0) acc += sum(Ark * vk);
        if (c > 0) acc += sum(rvk * Bkc);
        acc += rvk * vk;
        acc += sum(vk * rvk);
        acc += log_determinant_spd(Sk + Sk);
      } else {
        acc += 0.01;  // det(0x0) = 1.0
      }
      target += acc;
    }
  )";
  // 4+4+4+16+16+4 = 48 continuous params + 3 selector params (fk, fr, fc).
  std::vector<double> p_ref(48, 0.0);
  for (size_t i = 0; i < 48; ++i)
    p_ref[i] =
        0.15 * std::sin(0.7 * (double)(i + 1)) + 0.05 * ((int)(i % 5) - 2);
  for (auto [k, r, c] : std::vector<std::tuple<int, int, int>>{
           {0, 2, 2}, {1, 3, 2}, {3, 2, 4}, {4, 4, 4}}) {
    std::vector<double> p = p_ref;
    p.push_back((double)k);
    p.push_back((double)r);
    p.push_back((double)c);
    const std::string rd = "{\"k\":" + std::to_string(k) +
                           ",\"r\":" + std::to_string(r) +
                           ",\"c\":" + std::to_string(c) + "}";
    const std::string tag = "bounded_linalg_k" + std::to_string(k);
    const CompiledModel rcm = compile_source(tag + "_ref", ref_src, rd);
    const Eval want = eval_interp(*rcm.program.program, p_ref);
    const Eval interp = eval_interp(*cm.program.program, p);
    check_close(tag + " lp vs ref", interp.lp, want.lp, 1e-10);
    for (size_t i = 0; i < 48; ++i)
      check_close(tag + " grad vs ref[" + std::to_string(i) + "]",
                  interp.grad[i], want.grad[i], 1e-9);
    ++g_cases;
    if (k <= 3) {
      const std::vector<double> fd = central_fd(*cm.program.program, p);
      for (size_t i = 0; i < 48; ++i)
        check_close(tag + " fd grad[" + std::to_string(i) + "]", interp.grad[i],
                    fd[i], 1e-5);
    }
    if (ir::jit_available()) {
      const Eval jit = eval_jit(*cm.program.program, p, tag);
      check_close(tag + " jit==interp lp", jit.lp, interp.lp, 1e-12);
      for (size_t i = 0; i < 48; ++i)
        check_close(tag + " jit==interp grad[" + std::to_string(i) + "]",
                    jit.grad[i], interp.grad[i], 1e-12);
      ++g_cases;
    }
  }

  // Parameter-varying k across if branch (cannot constant-fold or
  // version_extent-split).
  const std::string dyn_k_src = R"(
    parameters { vector[4] y; vector[4] mu; matrix[4, 4] A; real flag; }
    model {
      int k = 1;
      if (flag > 0) k = 3;
      matrix[4, 4] S = A * A' + diag_matrix(rep_vector(1.2, 4));
      matrix[k, k] L = cholesky_decompose(S[1:k, 1:k]);
      target += multi_normal_cholesky_lpdf(y[1:k] | mu[1:k], L);
    }
  )";
  const CompiledModel dcm = compile_source("bounded_mvn_dyn", dyn_k_src, "{}");
  expect_true("bounded_mvn_dyn emitted kDyn IR",
              ir::has_dyn_ir(*dcm.program.program->module));
  expect_true("bounded_mvn_dyn emitted OP_CHOLESKY",
              has_opcode(*dcm.program.program, OP_CHOLESKY));
  expect_true("bounded_mvn_dyn emitted OP_MULTI_NORMAL_CHOL_LPDF",
              has_opcode(*dcm.program.program, OP_MULTI_NORMAL_CHOL_LPDF));
  std::vector<double> pd(25, 0.0);
  for (size_t i = 0; i < 24; ++i) pd[i] = 0.2 * std::cos(0.6 * (double)(i + 1));
  pd[24] = 1.0;
  check_eval("bounded_mvn_dyn_k3", dyn_k_src, "{}", pd, [](const Eval& e) {
    expect_true("bounded_mvn_dyn_k3 finite", std::isfinite(e.lp));
  });
  pd[24] = -1.0;
  check_eval("bounded_mvn_dyn_k1", dyn_k_src, "{}", pd, [](const Eval& e) {
    expect_true("bounded_mvn_dyn_k1 finite", std::isfinite(e.lp));
  });

  // Runtime error checks with genuinely runtime k1, k2, k: mismatch, non-SPD
  // leading k x k.
  const std::string mm_mvn_src = R"(
    parameters { vector[4] y; vector[4] mu; matrix[4, 4] A; real f1; real f2; }
    model {
      int k1 = 2;
      if (f1 > 0) k1 = 3;
      int k2 = 2;
      if (f2 > 0) k2 = 3;
      matrix[4, 4] S = A * A' + diag_matrix(rep_vector(1.0, 4));
      target += multi_normal_lpdf(y[1:k1] | mu[1:k2], S[1:k2, 1:k2]);
    }
  )";
  const CompiledModel mcm =
      compile_source("bounded_mvn_mismatch_ir", mm_mvn_src, "{}");
  expect_true("bounded_mvn_mismatch emitted kDyn IR",
              ir::has_dyn_ir(*mcm.program.program->module));
  expect_true("bounded_mvn_mismatch emitted OP_MULTI_NORMAL_CHOL_LPDF",
              has_opcode(*mcm.program.program, OP_MULTI_NORMAL_CHOL_LPDF));
  std::vector<double> pmm(26, 0.1);
  pmm[24] = -1.0;  // k1 = 2
  pmm[25] = 1.0;   // k2 = 3
  check_throws("bounded_mvn_mismatch", mm_mvn_src, "{}", pmm);

  const std::string nonspd_src = R"(
    parameters { matrix[4, 4] M; real fk; }
    model {
      int k = 1;
      if (fk > 0) k = 2;
      matrix[k, k] L = cholesky_decompose(M[1:k, 1:k]);
      target += sum(L);
    }
  )";
  const CompiledModel ncm =
      compile_source("bounded_chol_nonspd_ir", nonspd_src, "{}");
  expect_true("bounded_chol_nonspd emitted kDyn IR",
              ir::has_dyn_ir(*ncm.program.program->module));
  expect_true("bounded_chol_nonspd emitted OP_CHOLESKY",
              has_opcode(*ncm.program.program, OP_CHOLESKY));
  // Diagonal -1.0 at (2, 2) -> non-SPD for k = 2, SPD for k = 1!
  std::vector<double> m_bad(17, 0.0);
  m_bad[0] = 2.0;
  m_bad[5] = -1.0;
  m_bad[16] = 1.0;  // k = 2
  check_throws("bounded_chol_nonspd", nonspd_src, "{}", m_bad);
  m_bad[16] = -1.0;  // k = 1
  check_eval("bounded_chol_spd_prefix_ok", nonspd_src, "{}", m_bad,
             [](const Eval& e) {
               check_close("bounded_chol_spd_prefix_ok lp", e.lp,
                           std::sqrt(2.0), 1e-12);
             });
}

void test_bounded_r1_regressions() {
  // 1. Bounded elementwise matrix op with differing row capacities (3 vs 2).
  const std::string stride_src = R"(
    parameters { matrix[3, 2] X; matrix[2, 2] Y; real flag; }
    model {
      int r = 1;
      if (flag > 0) r = 2;
      int c = 1;
      if (flag > 0) c = 2;
      matrix[r, c] A = X[1:r, 1:c];
      matrix[r, c] B = Y[1:r, 1:c];
      target += sum(A + B);
    }
  )";
  // X (3x2 col-major): col0=[1, 2, 999], col1=[3, 4, 888]
  // Y (2x2 col-major): col0=[10, 20], col1=[30, 40]
  // active 2x2 sum = (1+2+3+4) + (10+20+30+40) = 110
  std::vector<double> ps{1, 2, 999, 3, 4, 888, 10, 20, 30, 40, 1.0};
  check_eval(
      "bounded_elem_mixed_stride", stride_src, "{}", ps,
      [](const Eval& e) {
        check_close("bounded_elem_mixed_stride lp", e.lp, 110.0, 1e-12);
      },
      /*check_fd=*/false);

  // 2. Reduction over computed bounded container (e.g. mean(exp(a))).
  const std::string comp_red_src = R"(
    parameters { vector[3] v; real flag; }
    model {
      int k = 1;
      if (flag > 0) k = 2;
      vector[k] a = v[1:k];
      target += mean(exp(a));
    }
  )";
  std::vector<double> pcr{1.0, 2.0, 10.0, 1.0};
  const double want_mean = 0.5 * (std::exp(1.0) + std::exp(2.0));
  check_eval(
      "bounded_mean_exp", comp_red_src, "{}", pcr,
      [&](const Eval& e) {
        check_close("bounded_mean_exp lp", e.lp, want_mean, 1e-12);
        check_close("bounded_mean_exp grad[0]", e.grad[0], 0.5 * std::exp(1.0),
                    1e-12);
        check_close("bounded_mean_exp grad[1]", e.grad[1], 0.5 * std::exp(2.0),
                    1e-12);
        check_close("bounded_mean_exp grad[2]", e.grad[2], 0.0, 1e-12);
      },
      /*check_fd=*/false);

  // 3. Mixed indexing A[i, :] / A[:, j] / A[i, c1:c2] / A[r1:r2, j] on bounded
  // matrix (and out-of-range row 3 with 2 active rows and capacity 3).
  const std::string mix_oob_src = R"(
    parameters { matrix[3, 2] M; real flag; }
    model {
      int r = 1;
      if (flag > 0) r = 2;
      matrix[r, 2] A = M[1:r, 1:2];
      target += sum(A[3, :]);
    }
  )";
  check_throws("bounded_mat_row_oob", mix_oob_src, "{}",
               {1, 2, 3, 4, 5, 6, 1.0});

  const std::string mix_ok_src = R"(
    parameters { matrix[3, 2] M; real flag; }
    model {
      int r = 1;
      if (flag > 0) r = 2;
      matrix[r, 2] A = M[1:r, 1:2];
      target += sum(A[r, :]) + sum(A[:, 2]) + sum(A[1:r, 1]) + sum(A[1, 1:2]);
    }
  )";
  // r=2, M (3x2 col-major): [[1, 4], [2, 5], [99, 99]]
  // A[2,:]=[2,5]->7, A[:,2]=[4,5]->9, A[1:2,1]=[1,2]->3, A[1,1:2]=[1,4]->5;
  // sum=24
  check_eval(
      "bounded_mat_mixed_ok", mix_ok_src, "{}", {1, 2, 99, 4, 5, 99, 1.0},
      [](const Eval& e) {
        check_close("bounded_mat_mixed_ok lp", e.lp, 24.0, 1e-12);
      },
      /*check_fd=*/false);

  // 4. Dynamic multi_normal rejects runtime k = 0 (matching Stan Math).
  const std::string mn0_src = R"(
    parameters { vector[3] y; vector[3] mu; matrix[3, 3] A; real fk; }
    model {
      int k = 0;
      if (fk > 0) k = 2;
      matrix[3, 3] S = A * A' + diag_matrix(rep_vector(1.0, 3));
      target += multi_normal_lpdf(y[1:k] | mu[1:k], S[1:k, 1:k]);
    }
  )";
  std::vector<double> pmn0(16, 0.1);
  pmn0[15] = -1.0;  // k = 0
  check_throws("bounded_mvn_k0_throws", mn0_src, "{}", pmn0);

  // 5. Empty integer min/max reject (matching Stan Math).
  for (const char* fn : {"min", "max"}) {
    const std::string int_mm_src = std::string(R"(
      parameters { real fk; }
      model {
        int k = 0;
        if (fk > 0) k = 2;
        array[k] int a;
        for (i in 1:k) a[i] = i * 3;
        target += )") + fn + "(a); }";
    check_throws(std::string("bounded_empty_int_") + fn, int_mm_src, "{}",
                 {-1.0});
    const double want = std::string(fn) == "min" ? 3.0 : 6.0;
    check_eval(
        std::string("bounded_int_") + fn + "_k2", int_mm_src, "{}", {1.0},
        [&](const Eval& e) {
          check_close(std::string("bounded_int_") + fn + "_k2 lp", e.lp, want,
                      1e-12);
        },
        /*check_fd=*/false);
  }
}

void test_bounded_r2_regressions() {
  // 1. Vectorized density on bounded vector MUST only evaluate active lanes
  // (never padding zeros as fictitious observations!).
  const std::string norm_src = R"(
    parameters { real p; real fk; }
    model {
      int n = 0;
      if (fk > 0.5) n = 1;
      if (fk > 1.5) n = 2;
      if (fk > 2.5) n = 3;
      vector[n] v;
      for (i in 1:n) v[i] = p * i;
      target += normal_lpdf(v | 0.0, p);
    }
  )";
  // n=1, p=1 => normal_lpdf(1 | 0, 1) = -0.5*log(2*pi) - 0.5 = -1.4189385332...
  // d/dp [ -log(p) - 0.5*(p/p)^2 ] = -1/p = -1.0 (NOT -3.2568, grad -3!).
  const double want_n1 = -0.5 * std::log(2.0 * M_PI) - 0.5;
  check_eval(
      "bounded_normal_lpdf_n1", norm_src, "{}", {1.0, 1.0},
      [&](const Eval& e) {
        check_close("bounded_normal_lpdf_n1 lp", e.lp, want_n1, 1e-12);
        check_close("bounded_normal_lpdf_n1 grad[0]", e.grad[0], -1.0, 1e-12);
      },
      /*check_fd=*/false);
  // n=0, p=2 => empty density returns 0.0 (validates p > 0!).
  check_eval(
      "bounded_normal_lpdf_n0", norm_src, "{}", {2.0, 0.0},
      [](const Eval& e) {
        check_close("bounded_normal_lpdf_n0 lp", e.lp, 0.0, 1e-12);
        check_close("bounded_normal_lpdf_n0 grad[0]", e.grad[0], 0.0, 1e-12);
      },
      /*check_fd=*/false);
  // n=0, p=-1 => still rejects invalid scale even with 0 observations!
  check_throws("bounded_normal_lpdf_n0_bad_sigma", norm_src, "{}", {-1.0, 0.0});
  // n=2, p=1.5 => normal_lpdf([1.5, 3.0] | 0, 1.5)
  const double want_n2 =
      -2.0 * (0.5 * std::log(2.0 * M_PI) + std::log(1.5)) - 0.5 * (1.0 + 4.0);
  check_eval(
      "bounded_normal_lpdf_n2", norm_src, "{}", {1.5, 2.0},
      [&](const Eval& e) {
        check_close("bounded_normal_lpdf_n2 lp", e.lp, want_n2, 1e-12);
        check_close("bounded_normal_lpdf_n2 grad[0]", e.grad[0], -2.0 / 1.5,
                    1e-12);
      },
      /*check_fd=*/false);

  // 2. transpose() preserves active extents on vectors, row_vectors, matrices.
  const std::string tr_src = R"(
    parameters { matrix[3, 2] M; real fk; }
    model {
      int n = 1;
      if (fk > 1.5) n = 2;
      if (fk > 2.5) n = 3;
      vector[n] v;
      for (i in 1:n) v[i] = i;
      row_vector[n] vt = v';
      matrix[n, 2] A = M[1:n, 1:2];
      matrix[2, n] At = A';
      target += cols(vt) + rows(vt') + rows(At) + cols(At') + cols(At)
              + sum(vt) + sum(At);
    }
  )";
  // n=1, M col-major = [10,20,30, 40,50,60]:
  // cols(vt)=1, rows(vt')=1, rows(At)=2, cols(At')=2, cols(At)=1, sum(vt)=1,
  // sum(At)=10+40=50 => total=58
  check_eval(
      "bounded_transpose_n1", tr_src, "{}", {10, 20, 30, 40, 50, 60, 1.0},
      [](const Eval& e) {
        check_close("bounded_transpose_n1 lp", e.lp, 58.0, 1e-12);
      },
      /*check_fd=*/false);
  // n=2: 2+2+2+2+2 + (1+2) + (10+20+40+50) = 10 + 3 + 120 = 133
  check_eval(
      "bounded_transpose_n2", tr_src, "{}", {10, 20, 30, 40, 50, 60, 2.0},
      [](const Eval& e) {
        check_close("bounded_transpose_n2 lp", e.lp, 133.0, 1e-12);
      },
      /*check_fd=*/false);

  // 3. Foreach loop (`for (x in a)`) uses runtime FnLength(a).
  const std::string fe_src = R"(
    parameters { vector[3] v; real fk; }
    model {
      int n = 0;
      if (fk > 0.5) n = 1;
      if (fk > 1.5) n = 2;
      if (fk > 2.5) n = 3;
      array[n] real a;
      for (i in 1:n) a[i] = v[i] * 2.0;
      for (x in a) target += x;
    }
  )";
  check_eval(
      "bounded_foreach_n0", fe_src, "{}", {1.5, 2.5, 3.5, 0.0},
      [](const Eval& e) {
        check_close("bounded_foreach_n0 lp", e.lp, 0.0, 1e-12);
      },
      /*check_fd=*/false);
  check_eval(
      "bounded_foreach_n1", fe_src, "{}", {1.5, 2.5, 3.5, 1.0},
      [](const Eval& e) {
        check_close("bounded_foreach_n1 lp", e.lp, 3.0, 1e-12);
        check_close("bounded_foreach_n1 grad[0]", e.grad[0], 2.0, 1e-12);
        check_close("bounded_foreach_n1 grad[1]", e.grad[1], 0.0, 1e-12);
      },
      /*check_fd=*/false);
  check_eval(
      "bounded_foreach_n3", fe_src, "{}", {1.5, 2.5, 3.5, 3.0},
      [](const Eval& e) {
        check_close("bounded_foreach_n3 lp", e.lp, 15.0, 1e-12);
      },
      /*check_fd=*/false);
}

void test_bounded_r3_regressions() {
  // 1. Unsupported bounded slice assignment refuses instead of silently
  // validating against static capacity.
  const std::string slice_assign_src = R"(
    parameters { real x; }
    model {
      int k = 1;
      if (x > 0) k = 3;
      vector[k] v;
      v[2:3] = [4, 5]';
      target += sum(v);
    }
  )";
  {
    const std::string ok_assign_src = R"(
      parameters { real x; }
      model {
        int k = 2;
        if (x > 0) k = 3;
        vector[k] v = rep_vector(x, k);
        v[2:k] = rep_vector(x + 1.0, k - 1);
        target += sum(v);
      }
    )";
    check_eval("dyn_slice_assign_ok_k3", ok_assign_src, "{}", {1.0},
               [](const Eval& e) {
                 check_close("dyn_slice_assign_ok_k3 lp", e.lp, 1.0 + 2.0 + 2.0,
                             1e-12);
                 check_close("dyn_slice_assign_ok_k3 dx", e.grad[0], 3.0,
                             1e-12);
               });
    check_throws("dyn_slice_assign_oob_k1", slice_assign_src, "{}", {-1.0});
  }

  // 2. size() on dynamic matrix returns active rows * cols (arrays keep
  // outer length).
  const std::string size_dims_src = R"(
    parameters { real fk; }
    model {
      int r = 1;
      int c = 2;
      if (fk > 0.5) { r = 2; c = 3; }
      matrix[r, c] M;
      vector[r] v;
      row_vector[c] rv;
      array[r] real a;
      array[2] int dm = dims(M);
      array[2] int dv = dims(v);
      array[2] int drv = dims(rv);
      array[1] int da = dims(a);
      target += size(M) + 10.0 * size(a)
              + 100.0 * (dm[1] + 2 * dm[2])
              + 1000.0 * (dv[1] + 2 * dv[2])
              + 10000.0 * (drv[1] + 2 * drv[2])
              + 100000.0 * da[1];
    }
  )";
  // fk=0 => r=1, c=2:
  // size(M)=2, 10*size(a)=10, 100*(1+4)=500, 1000*(1+2)=3000,
  // 10000*(1+4)=50000, 100000*1=100000 => 153512
  check_eval(
      "bounded_size_dims_1x2", size_dims_src, "{}", {0.0},
      [](const Eval& e) {
        check_close("bounded_size_dims_1x2 lp", e.lp, 153512.0, 1e-12);
      },
      /*check_fd=*/false);
  // fk=1 => r=2, c=3:
  // size(M)=6, 10*size(a)=20, 100*(2+6)=800, 1000*(2+2)=4000,
  // 10000*(1+6)=70000, 100000*2=200000 => 274826
  check_eval(
      "bounded_size_dims_2x3", size_dims_src, "{}", {1.0},
      [](const Eval& e) {
        check_close("bounded_size_dims_2x3 lp", e.lp, 274826.0, 1e-12);
      },
      /*check_fd=*/false);
}

void test_bounded_rep_and_fill_constructors() {
  // (1) rep_vector, rep_row_vector, rep_matrix (scalar & vector/row_vector),
  //     rep_array (real & int), zeros_vector, ones_vector, zeros_row_vector,
  //     ones_row_vector, zeros_array, ones_array with active scalar x and
  //     runtime bounded extents including k = 0, mid, and max.
  const std::string rep_src = R"(
    parameters { real x; real fk; }
    model {
      int k = 4;
      if (fk < -0.5) k = 0;
      else if (fk > 0.5) k = 2;
      int c = 3;
      if (fk < -0.5) c = 0;
      else if (fk > 0.5) c = 3;

      vector[k] v = rep_vector(x, k);
      row_vector[k] rv = rep_row_vector(x + 1.0, k);
      matrix[k, c] m = rep_matrix(2.0 * x, k, c);
      matrix[k, c] mv = rep_matrix(v, c);
      matrix[k, c] mrv = rep_matrix(rep_row_vector(x, c), k);
      array[k] real ar = rep_array(x - 0.5, k);
      array[k] int ai = rep_array(3, k);
      vector[k] zv = zeros_vector(k);
      vector[k] ov = ones_vector(k);
      row_vector[k] zrv = zeros_row_vector(k);
      row_vector[k] orv = ones_row_vector(k);
      array[k] real za = zeros_array(k);
      array[k] real oa = ones_array(k);

      target += sum(v) + sum(rv) + sum(m) + sum(mv) + sum(mrv)
              + sum(ar) + sum(ai) + sum(zv) + sum(ov)
              + sum(zrv) + sum(orv) + sum(za) + sum(oa);
    }
  )";
  auto check_rep = [&](const char* label, double x, double fk, int k, int c) {
    const double want = k * x + k * (x + 1.0) + (k * c) * (2.0 * x) +
                        (k * c) * x + (k * c) * x + k * (x - 0.5) + k * 3.0 +
                        0.0 + k + 0.0 + k + 0.0 + k;
    const double want_dx = k + k + 2.0 * k * c + k * c + k * c + k;
    check_eval(
        label, rep_src, "{}", {x, fk},
        [&](const Eval& e) {
          check_close(std::string(label) + " lp", e.lp, want, 1e-12);
          check_close(std::string(label) + " dx", e.grad[0], want_dx, 1e-12);
        },
        /*check_fd=*/true);
  };
  check_rep("bounded_rep_k0_c0", 1.25, -1.0, 0, 0);
  check_rep("bounded_rep_k2_c3", 1.25, 1.0, 2, 3);
  check_rep("bounded_rep_k4_c3", -0.75, 0.0, 4, 3);

  // (2) rep_vector(0.0, k) inside a runtime while loop (matching mutation
  //     fuzzer pattern).
  const std::string while_src = R"(
    parameters { real x; real p; }
    model {
      int k = 4;
      int step = 0;
      while (step < 1) {
        if (p > 0.0) k = 3;
        vector[k] v = rep_vector(x, k);
        target += dot_self(v);
        step += 1;
      }
    }
  )";
  check_eval("bounded_rep_while_k3", while_src, "{}", {1.5, 1.0},
             [](const Eval& e) {
               check_close("bounded_rep_while_k3 lp", e.lp, 3.0 * 2.25, 1e-12);
               check_close("bounded_rep_while_k3 dx", e.grad[0], 9.0, 1e-12);
             });
  check_eval("bounded_rep_while_k4", while_src, "{}", {1.5, -1.0},
             [](const Eval& e) {
               check_close("bounded_rep_while_k4 lp", e.lp, 4.0 * 2.25, 1e-12);
               check_close("bounded_rep_while_k4 dx", e.grad[0], 12.0, 1e-12);
             });

  // (3) Negative runtime extent rejects with a domain error in both Interp and
  //     JIT.
  const std::string neg_src = R"(
    parameters { real x; real fk; }
    model {
      int k = 3;
      if (fk > 0.0) k = -1;
      vector[3] tmp = rep_vector(0.0, 3);
      target += sum(rep_vector(x, k)) + sum(tmp);
    }
  )";
  check_throws("bounded_rep_negative_n", neg_src, "{}", {1.0, 1.0});

  // (4) rep_matrix(bounded_vector/row_vector, constant_count) handles bounded
  //     source dimensions even when the replication count is static.
  const std::string rep_mat_bounded_src = R"(
    parameters { real x; real fk; }
    model {
      int k = fk > 0.0 ? 4 : 2;
      vector[k] v = rep_vector(x, k);
      row_vector[k] rv = rep_row_vector(x + 1.0, k);
      matrix[k, 3] mv = rep_matrix(v, 3);
      matrix[3, k] mrv = rep_matrix(rv, 3);
      target += sum(mv) + sum(mrv);
    }
  )";
  for (auto [fk, k] :
       std::vector<std::pair<double, int>>{{-1.0, 2}, {1.0, 4}}) {
    const double x = 1.25;
    const double want = 3.0 * k * x + 3.0 * k * (x + 1.0);
    const double want_dx = 6.0 * k;
    const std::string label = "bounded_rep_matrix_const_k" + std::to_string(k);
    check_eval(label, rep_mat_bounded_src, "{}", {x, fk}, [&](const Eval& e) {
      check_close(label + " lp", e.lp, want, 1e-12);
      check_close(label + " dx", e.grad[0], want_dx, 1e-12);
    });
  }

  // (5) Negative zero fill preserves signbit (-0.0 -> 1.0 / v[1] == -inf).
  const std::string neg_zero_src = R"(
    parameters { real fk; }
    model {
      int k = fk > 0.0 ? 4 : 2;
      vector[k] v = rep_vector(-0.0, k);
      target += 1.0 / v[1];
    }
  )";
  for (const auto& [label, fk] : std::vector<std::pair<std::string, double>>{
           {"bounded_rep_neg_zero_k2", 0.0},
           {"bounded_rep_neg_zero_k4", 1.0}}) {
    const CompiledModel cm = compile_source(label, neg_zero_src, "{}");
    const Eval ie = eval_interp(*cm.program.program, {fk});
    expect_true(label + " interp == -inf",
                std::isinf(ie.lp) && std::signbit(ie.lp));
    if (ir::jit_available()) {
      const Eval je = eval_jit(*cm.program.program, {fk}, label);
      expect_true(label + " jit == -inf",
                  std::isinf(je.lp) && std::signbit(je.lp));
    }
    ++g_cases;
  }

  // (6) Data-only non-folded extent expressions (e.g. to_int(sum(n))) still
  //     evaluate concretely for rep_vector and ones_vector.
  const std::string data_ext_src = R"(
    data { vector[2] n; }
    parameters { real x; }
    model {
      target += sum(rep_vector(x, to_int(sum(n))))
              + sum(ones_vector(to_int(sum(n))));
    }
  )";
  check_eval("bounded_rep_data_expr_extent", data_ext_src, R"({"n": [1, 2]})",
             {1.5}, [](const Eval& e) {
               check_close("bounded_rep_data_expr_extent lp", e.lp, 7.5, 1e-12);
               check_close("bounded_rep_data_expr_extent dx", e.grad[0], 3.0,
                           1e-12);
             });

  // (7) Inline bounded constructor calls passed directly into reductions and
  //     densities without an intermediate local variable.
  const std::string inline_src = R"(
    parameters { real x; real fk; }
    model {
      int k = fk > 0.0 ? 3 : 2;
      target += normal_lpdf(mean(rep_row_vector(0.25 * x, k)) | 0.0, 3.0)
              + sd(rep_vector(x, k))
              + normal_lpdf(rep_vector(x, k) | 0.0, 1.0);
    }
  )";
  for (auto [fk, k] :
       std::vector<std::pair<double, int>>{{-1.0, 2}, {1.0, 3}}) {
    const double x = 1.2;
    const double mu = 0.25 * x;
    const double c_norm = -0.5 * std::log(2.0 * M_PI);
    const double want =
        (c_norm - std::log(3.0) - 0.5 * (mu / 3.0) * (mu / 3.0)) + 0.0 +
        k * (c_norm - 0.5 * x * x);
    const double want_dx = -(mu / 9.0) * 0.25 + std::sqrt((double)k) - k * x;
    const std::string label = "bounded_rep_inline_k" + std::to_string(k);
    check_eval(
        label, inline_src, "{}", {x, fk},
        [&](const Eval& e) {
          check_close(label + " lp", e.lp, want, 1e-12);
          check_close(label + " dx", e.grad[0], want_dx, 1e-12);
        },
        /*check_fd=*/false);
  }

  // (8) Static data-only extent constructor passed directly to mean() stays
  //     valid via conservative fallback.
  const std::string static_inline_src = R"(
    data { vector[2] n; }
    parameters { real x; }
    model {
      target += mean(rep_row_vector(x, to_int(sum(n))));
    }
  )";
  check_eval(
      "bounded_rep_inline_static_mean", static_inline_src, R"({"n": [1, 2]})",
      {2.25}, [](const Eval& e) {
        check_close("bounded_rep_inline_static_mean lp", e.lp, 2.25, 1e-12);
        check_close("bounded_rep_inline_static_mean dx", e.grad[0], 1.0, 1e-12);
      });

  // (9) Conservatively flagged static extents inside elementwise, linalg, and
  //     reduction wrappers evaluate effectful _lp arguments exactly ONCE.
  const std::string single_eval_src = R"(
    functions {
      real noisy_lp(real x) {
        target += x;
        return x;
      }
    }
    data { vector[2] n; vector[2] v; }
    parameters { real x; }
    model {
      target += sum(exp(rep_vector(noisy_lp(x), to_int(sum(n)))))
              + sum(rep_matrix(noisy_lp(x), to_int(sum(n)), 2) * v);
    }
  )";
  check_eval(
      "bounded_rep_single_eval_lp", single_eval_src,
      R"({"n": [1, 2], "v": [1.0, 2.0]})", {0.1}, [](const Eval& e) {
        const double want_lp =
            0.1 + 3.0 * std::exp(0.1) + 0.1 + 3.0 * 3.0 * 0.1;
        const double want_dx = 1.0 + 3.0 * std::exp(0.1) + 1.0 + 9.0;
        check_close("bounded_rep_single_eval_lp lp", e.lp, want_lp, 1e-12);
        check_close("bounded_rep_single_eval_lp dx", e.grad[0], want_dx, 1e-12);
      });

  // (10) Conservatively flagged static data-only mean() preserves compensated
  //      summation ([1e16, 1, -1e16] -> 1/3, not naive 0).
  const std::string comp_mean_src = R"(
    data { vector[2] n; vector[2] y; }
    model {
      target += mean(append_row(rep_vector(1e16, to_int(sum(n))), y));
    }
  )";
  check_eval(
      "bounded_rep_compensated_mean", comp_mean_src,
      R"({"n": [1, 0], "y": [1.0, -1e16]})", {},
      [](const Eval& e) {
        check_close("bounded_rep_compensated_mean lp", e.lp, 1.0 / 3.0, 1e-12);
      },
      /*check_fd=*/false);
}

void test_bounded_to_static_whole_assign() {
  // Assigning a bounded RHS (e.g. from which()'s w[1:(c-1)]) into a target
  // with compile-time fixed extents checks the shape match and must preserve
  // staticness on the target so downstream IndexMulti does not throw
  // static-only refusals or trigger unnecessary loop unrolling.
  const std::string static_idx_src = R"(
    functions {
      array[] int pick_eq(array[] int x, int y) {
        int n = num_elements(x);
        array[n] int w;
        int c = 1;
        for (i in 1:n) {
          if (x[i] == y) {
            w[c] = i;
            c += 1;
          }
        }
        return w[1:(c - 1)];
      }
    }
    data {
      int<lower=1> N;
      int<lower=1> K;
      array[N] int flag;
      vector[N] vals;
    }
    parameters {
      vector[N] beta;
    }
    model {
      array[K] int idx = pick_eq(flag, 1);
      target += dot_product(vals[idx], beta[idx]);
    }
  )";
  check_eval(
      "bounded_to_static_int_array_index_multi", static_idx_src,
      R"({"N": 5, "K": 3, "flag": [1, 0, 1, 0, 1], "vals": [2.0, 9.0, 3.0, 8.0, 4.0]})",
      {0.1, 0.2, 0.3, 0.4, 0.5}, [](const Eval& e) {
        check_close("bounded_to_static_int_array_index_multi lp", e.lp,
                    2.0 * 0.1 + 3.0 * 0.3 + 4.0 * 0.5, 1e-12);
        check_close("bounded_to_static_int_array_index_multi g0", e.grad[0],
                    2.0, 1e-12);
        check_close("bounded_to_static_int_array_index_multi g1", e.grad[1],
                    0.0, 1e-12);
        check_close("bounded_to_static_int_array_index_multi g2", e.grad[2],
                    3.0, 1e-12);
        check_close("bounded_to_static_int_array_index_multi g3", e.grad[3],
                    0.0, 1e-12);
        check_close("bounded_to_static_int_array_index_multi g4", e.grad[4],
                    4.0, 1e-12);
      });
  check_throws(
      "bounded_to_static_int_array_mismatch", static_idx_src,
      R"({"N": 5, "K": 2, "flag": [1, 0, 1, 0, 1], "vals": [2.0, 9.0, 3.0, 8.0, 4.0]})",
      {0.1, 0.2, 0.3, 0.4, 0.5});

  // Also cover bounded -> static vector and matrix whole assignments.
  const std::string static_vm_src = R"(
    data {
      int<lower=1> N;
      int<lower=1> K;
      vector[N] a;
      matrix[N, 2] M;
    }
    parameters {
      real s;
    }
    model {
      int m = to_int(a[1]);
      vector[K] v = a[1:m];
      matrix[K, 2] B = M[1:m, :];
      target += s * (sum(v) + sum(B));
    }
  )";
  check_eval(
      "bounded_to_static_vec_mat_ok", static_vm_src,
      R"({"N": 4, "K": 2, "a": [2.0, 3.0, 5.0, 7.0], "M": [[1, 2], [3, 4], [5, 6], [7, 8]]})",
      {1.5}, [](const Eval& e) {
        const double want_s = (2.0 + 3.0) + (1.0 + 2.0 + 3.0 + 4.0);
        check_close("bounded_to_static_vec_mat_ok lp", e.lp, 1.5 * want_s,
                    1e-12);
        check_close("bounded_to_static_vec_mat_ok g0", e.grad[0], want_s,
                    1e-12);
      });
  check_throws(
      "bounded_to_static_vec_mat_mismatch", static_vm_src,
      R"({"N": 4, "K": 3, "a": [2.0, 3.0, 5.0, 7.0], "M": [[1, 2], [3, 4], [5, 6], [7, 8]]})",
      {1.5});
}

// ---------------------------------------------------------------------------
// Option 2 Acceptance Suite (all labels prefixed `opt2__`).
// Use BOUNDED_ONLY / BOUNDED_SKIP env vars to isolate individual cases.
// ---------------------------------------------------------------------------
bool opt2_should_run(const std::string& label) {
  static const char* kOnly = std::getenv("BOUNDED_ONLY");
  static const char* kSkip = std::getenv("BOUNDED_SKIP");
  if (kOnly && kOnly[0] && label.find(kOnly) == std::string::npos) return false;
  if (kSkip && kSkip[0] && label.find(kSkip) != std::string::npos) return false;
  return true;
}

void opt2_check_case(const std::string& label,
                     const std::function<void()>& fn) {
  if (!opt2_should_run(label)) return;
  const int before = failures;
  try {
    fn();
  } catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL %s: threw: %s\n", label.c_str(), e.what());
    ++failures;
  }
  std::printf("[%s] %s\n", (failures == before) ? "OPT2_PASS" : "OPT2_FAIL",
              label.c_str());
  std::fflush(stdout);
}

void test_option2_acceptance() {
  // 1. Exact GitHub Issue #1010 end-to-end reproducer (with parameter-guarded
  //    nk so the compiler cannot constant-fold keep[1:nk]).
  opt2_check_case("opt2__issue1010_nk0", [] {
    const std::string src = R"(
      data { int N; array[N] int cond; }
      parameters { vector[N] y; vector[N] mu; real sigma; }
      model {
        array[N] int keep = rep_array(0, N);
        int nk = 0;
        for (i in 1:N) if (cond[i] || y[1] > 1e9) { nk += 1; keep[nk] = i; }
        y[keep[1:nk]] ~ normal(mu[keep[1:nk]], sigma);
      }
    )";
    std::vector<double> p(17, 0.4);
    p[16] = 1.25;
    check_eval(
        "opt2__issue1010_nk0", src, R"({"N":8,"cond":[0,0,0,0,0,0,0,0]})", p,
        [](const Eval& e) {
          check_close("opt2__issue1010_nk0 lp", e.lp, 0.0, 1e-12);
          for (size_t i = 0; i < e.grad.size(); ++i)
            check_close("opt2__issue1010_nk0 g" + std::to_string(i), e.grad[i],
                        0.0, 1e-12);
        },
        /*check_fd=*/false);
  });
  opt2_check_case("opt2__issue1010_nk3", [] {
    const std::string src = R"(
      data { int N; array[N] int cond; }
      parameters { vector[N] y; vector[N] mu; real sigma; }
      model {
        array[N] int keep = rep_array(0, N);
        int nk = 0;
        for (i in 1:N) if (cond[i] || y[1] > 1e9) { nk += 1; keep[nk] = i; }
        y[keep[1:nk]] ~ normal(mu[keep[1:nk]], sigma);
      }
    )";
    std::vector<double> p = {0.2, 9.0, 0.5, 9.0,  -0.3, 9.0, 0.8, 9.0, 0.1,
                             8.0, 0.2, 8.0, -0.1, 8.0,  0.4, 8.0, 1.5};
    double want_lp = 0.0;
    const double c = -std::log(1.5);  // `~ normal` uses normal_lupdf (propto)
    for (int idx : {0, 2, 4}) {
      const double z = (p[idx] - p[8 + idx]) / 1.5;
      want_lp += c - 0.5 * z * z;
    }
    check_eval(
        "opt2__issue1010_nk3", src, R"({"N":8,"cond":[1,0,1,0,1,0,0,0]})", p,
        [&](const Eval& e) {
          check_close("opt2__issue1010_nk3 lp", e.lp, want_lp, 1e-11);
          check_close("opt2__issue1010_nk3 g1", e.grad[1], 0.0, 1e-12);
          check_close("opt2__issue1010_nk3 g3", e.grad[3], 0.0, 1e-12);
          check_close("opt2__issue1010_nk3 g0", e.grad[0],
                      -(p[0] - p[8]) / 2.25, 1e-11);
        },
        /*check_fd=*/true);
  });
  opt2_check_case("opt2__issue1010_nkN", [] {
    const std::string src = R"(
      data { int N; array[N] int cond; }
      parameters { vector[N] y; vector[N] mu; real sigma; }
      model {
        array[N] int keep = rep_array(0, N);
        int nk = 0;
        for (i in 1:N) if (cond[i] || y[1] > 1e9) { nk += 1; keep[nk] = i; }
        y[keep[1:nk]] ~ normal(mu[keep[1:nk]], sigma);
      }
    )";
    std::vector<double> p = {0.2, 0.4, 0.6, 0.8, 0.1, 0.3, 0.5, 0.7, 1.3};
    double want_lp = 0.0;
    const double c = -std::log(1.3);  // `~ normal` uses normal_lupdf (propto)
    for (int i = 0; i < 4; ++i) {
      const double z = (p[i] - p[4 + i]) / 1.3;
      want_lp += c - 0.5 * z * z;
    }
    check_eval(
        "opt2__issue1010_nkN", src, R"({"N":4,"cond":[1,1,1,1]})", p,
        [&](const Eval& e) {
          check_close("opt2__issue1010_nkN lp", e.lp, want_lp, 1e-11);
        },
        /*check_fd=*/true);
  });
  opt2_check_case("opt2__issue1010_oob_elem", [] {
    const std::string src = R"(
      data { int N; int nk_in; array[N] int keep; }
      parameters { vector[N] y; vector[N] mu; real<lower=0> sigma; }
      model {
        int nk = nk_in; if (y[1] > 1e9) nk = 1;
        y[keep[1:nk]] ~ normal(mu[keep[1:nk]], sigma);
      }
    )";
    std::vector<double> p(9, 0.5);
    p[8] = 1.2;
    check_throws("opt2__issue1010_oob_elem", src,
                 R"({"N":4,"nk_in":2,"keep":[1,5,1,1]})", p);
  });
  opt2_check_case("opt2__issue1010_keep_multi_index_sweep", [] {
    // Native C++ counterpart to tests/regressions/issue1010_keep_multi_index
    // (runs under ASan/UBSan where Python cannot dlopen libstanli).
    const std::string src = R"(
      data {
        int<lower=1> N;
        vector[N] y;
      }
      parameters {
        real m;
      }
      model {
        array[N] int keep = rep_array(0, N);
        int nk = 0;
        for (k in 1:N) {
          if (y[k] > m) {
            nk += 1;
            keep[nk] = k;
          }
        }
        target += sum(y[keep[1:nk]] - m);
      }
    )";
    const std::vector<double> ys = {3.0, 1.0, 4.0, 2.0};
    for (double m_val : {0.5, 1.5, 2.5, 3.5, 4.5}) {
      double want_lp = 0.0;
      double nk = 0.0;
      for (double v : ys) {
        if (v > m_val) {
          want_lp += v - m_val;
          nk += 1.0;
        }
      }
      const std::string label =
          "opt2__issue1010_sweep_m" + std::to_string((int)(m_val * 10));
      check_eval(
          label, src, R"({"N":4,"y":[3,1,4,2]})", {m_val},
          [&](const Eval& e) {
            check_close(label + " lp", e.lp, want_lp, 1e-11);
            check_close(label + " g0", e.grad[0], -nk, 1e-11);
          },
          /*check_fd=*/true);
    }
  });

  // 2. Sentinel tests (Codex + Fable P1): uninitialized dynamic locals MUST
  //    read NaN (real containers) or INT_MIN (int arrays), NOT 0.0.
  opt2_check_case("opt2__sentinel_uninit_real", [] {
    const std::string src = R"(
      data { int k_in; }
      parameters { real flag; }
      model {
        int k = k_in; if (flag > 1e9) k = 3;
        vector[k] v;
        row_vector[k] rv;
        matrix[k, k] M;
        array[k] real ar;
        v[1] = 0.0; rv[1] = 0.0; M[1, 1] = 0.0; ar[1] = 0.0;
        target += is_nan(v[2]) + is_nan(rv[2]) + is_nan(M[2, 2]) + is_nan(ar[2]);
      }
    )";
    for (int k : {2, 3}) {
      check_eval(
          "opt2__sentinel_real_k" + std::to_string(k), src,
          "{\"k_in\":" + std::to_string(k) + "}", {0.0},
          [](const Eval& e) {
            check_close("opt2__sentinel_real lp", e.lp, 4.0, 1e-12);
          },
          /*check_fd=*/false);
    }
  });
  opt2_check_case("opt2__sentinel_uninit_int", [] {
    const std::string src = R"(
      data { int k_in; }
      parameters { real flag; }
      model {
        int k = k_in; if (flag > 1e9) k = 3;
        array[k] int ai;
        ai[1] = 0;
        target += (ai[2] == (-2147483647 - 1) ? 1.0 : 0.0);
      }
    )";
    for (int k : {2, 3}) {
      check_eval(
          "opt2__sentinel_int_k" + std::to_string(k), src,
          "{\"k_in\":" + std::to_string(k) + "}", {0.0},
          [](const Eval& e) {
            check_close("opt2__sentinel_int lp", e.lp, 1.0, 1e-12);
          },
          /*check_fd=*/false);
    }
  });

  // 3. Fable P1 large-base tests (grouped slices with small active n = 3).
  auto run_large_base_case = [](const std::string& label,
                                const std::string& src, int N) {
    opt2_check_case(label, [&] {
      const std::string dj =
          "{\"N\":" + std::to_string(N) + ",\"s\":2,\"e\":4,\"n\":3}";
      std::vector<double> p = {0.2, 0.5, -0.3, 1.2, 0.1, 0.9, 0.0, 0.2, 1.1};
      check_eval(
          label, src, dj, p,
          [&](const Eval& e) {
            expect_true(label + " finite lp", std::isfinite(e.lp));
          },
          /*check_fd=*/true);
    });
  };
  const std::string large_mvn_src = R"(
    data { int N; int s; int e; int n; }
    parameters { vector[3] y0; vector[3] mu0; real<lower=0> d1; real r; real<lower=0> d2; }
    model {
      vector[N] y = rep_vector(0.0, N);
      vector[N] mu = rep_vector(0.0, N);
      for (i in 1:3) { y[s + i - 1] = y0[i]; mu[s + i - 1] = mu0[i]; }
      matrix[n, n] L = [[d1, 0.0, 0.0], [r, d2, 0.0], [0.1 * r, 0.2 * r, 1.0]];
      int lo = s; int hi = e;
      if (d1 > 1e9) { lo = 1; hi = n; }
      target += multi_normal_cholesky_lpdf(y[lo:hi] | mu[lo:hi], L[1:n, 1:n]);
    }
  )";
  const std::string large_qfd_src = R"(
    data { int N; int s; int e; int n; }
    parameters { vector[3] y0; vector[3] mu0; real<lower=0> d1; real r; real<lower=0> d2; }
    model {
      vector[N] tau = rep_vector(1.0, N);
      for (i in 1:3) tau[s + i - 1] = 0.5 + abs(y0[i]);
      matrix[n, n] O = [[d1, r, 0.1], [r, d2, 0.05], [0.1, 0.05, 1.2]];
      int lo = s; int hi = e;
      if (d1 > 1e9) { lo = 1; hi = n; }
      target += sum(quad_form_diag(O, tau[lo:hi]));
    }
  )";
  const std::string large_tri_src = R"(
    data { int N; int s; int e; int n; }
    parameters { vector[3] y0; vector[3] mu0; real<lower=0> d1; real r; real<lower=0> d2; }
    model {
      vector[N] y = rep_vector(0.0, N);
      for (i in 1:3) y[s + i - 1] = y0[i];
      matrix[n, n] L = [[d1, 0.0, 0.0], [r, d2, 0.0], [0.1 * r, 0.2 * r, 1.0]];
      int lo = s; int hi = e;
      if (d1 > 1e9) { lo = 1; hi = n; }
      target += sum(mdivide_left_tri_low(L, y[lo:hi]));
    }
  )";
  for (int N : {5000, 65536, 100000}) {
    run_large_base_case("opt2__large_mvn_N" + std::to_string(N), large_mvn_src,
                        N);
  }
  for (int N : {5000, 65536}) {
    run_large_base_case("opt2__large_qfd_N" + std::to_string(N), large_qfd_src,
                        N);
    run_large_base_case("opt2__large_tri_N" + std::to_string(N), large_tri_src,
                        N);
  }

  // 4. append_array on dynamic int/real arrays + empty int min/max rejection.
  opt2_check_case("opt2__append_array_int_real", [] {
    const std::string src = R"(
      data { int k1_in; int k2_in; }
      parameters { vector[4] x; }
      model {
        int k1 = k1_in; int k2 = k2_in;
        if (x[1] > 1e9) { k1 = 2; k2 = 2; }
        array[k1] int a1; array[k2] int a2;
        array[k1] real r1; array[k2] real r2;
        for (i in 1:k1) { a1[i] = i; r1[i] = x[i]; }
        for (i in 1:k2) { a2[i] = 10 + i; r2[i] = x[i] * 2.0; }
        target += sum(append_array(a1, a2)) + sum(append_array(r1, r2));
      }
    )";
    check_eval("opt2__append_array_k0_k2", src, R"({"k1_in":0,"k2_in":2})",
               {0.5, 1.5, 2.5, 3.5}, [](const Eval& e) {
                 check_close("opt2__append_array_k0_k2 lp", e.lp, 23.0 + 4.0,
                             1e-12);
               });
    check_eval("opt2__append_array_k2_k1", src, R"({"k1_in":2,"k2_in":1})",
               {0.5, 1.5, 2.5, 3.5}, [](const Eval& e) {
                 check_close("opt2__append_array_k2_k1 lp", e.lp, 14.0 + 3.0,
                             1e-12);
               });
  });
  opt2_check_case("opt2__empty_int_slice_minmax_reject", [] {
    const std::string src = R"(
      data { int nk_in; array[4] int keep; }
      parameters { real x; }
      model {
        int nk = nk_in; if (x > 1e9) nk = 2;
        target += min(keep[1:nk]);
      }
    )";
    check_throws("opt2__empty_int_slice_min", src,
                 R"({"nk_in":0,"keep":[1,2,3,4]})", {0.5});
    const std::string src_max = R"(
      data { int nk_in; array[4] int keep; }
      parameters { real x; }
      model {
        int nk = nk_in; if (x > 1e9) nk = 2;
        target += max(keep[1:nk]);
      }
    )";
    check_throws("opt2__empty_int_slice_max", src_max,
                 R"({"nk_in":0,"keep":[1,2,3,4]})", {0.5});
  });

  // 5. dirichlet / multi_student_t on dynamic slices (exact parity, never
  //    wrongly lowered as lane-wise scalar loop).
  opt2_check_case("opt2__dirichlet_dyn_slice", [] {
    const std::string t_src = R"(
      data { int lo_in; int hi_in; }
      parameters { vector[5] a; }
      model {
        int lo = lo_in; int hi = hi_in; if (a[1] > 1e9) { lo = 1; hi = 3; }
        vector[3] theta = [0.2, 0.3, 0.5]';
        target += dirichlet_lpdf(theta | exp(a[lo:hi]));
      }
    )";
    const std::string o_src = R"(
      parameters { vector[3] a; }
      model {
        vector[3] theta = [0.2, 0.3, 0.5]';
        target += dirichlet_lpdf(theta | exp(a));
      }
    )";
    const CompiledModel ocm = compile_source("opt2_dir_o", o_src, "{}");
    const Eval want = eval_interp(*ocm.program.program, {0.1, 0.4, -0.2});
    check_eval(
        "opt2__dirichlet_dyn_slice", t_src, R"({"lo_in":2,"hi_in":4})",
        {99.0, 0.1, 0.4, -0.2, 99.0},
        [&](const Eval& e) {
          check_close("opt2__dirichlet_dyn_slice lp", e.lp, want.lp, 1e-11);
          check_close("opt2__dirichlet_dyn_slice g0", e.grad[0], 0.0, 1e-12);
          check_close("opt2__dirichlet_dyn_slice g4", e.grad[4], 0.0, 1e-12);
          for (int i = 0; i < 3; ++i)
            check_close("opt2__dirichlet_dyn_slice g" + std::to_string(i + 1),
                        e.grad[i + 1], want.grad[i], 1e-10);
        },
        /*check_fd=*/true);
  });
  opt2_check_case("opt2__multi_student_t_dyn_slice", [] {
    const std::string t_src = R"(
      data { int lo_in; int hi_in; }
      parameters { vector[5] y; }
      model {
        int lo = lo_in; int hi = hi_in; if (y[1] > 1e9) { lo = 1; hi = 3; }
        vector[3] mu = [0.1, -0.2, 0.3]';
        matrix[3, 3] S = [[1.5, 0.2, 0.0], [0.2, 1.2, 0.1], [0.0, 0.1, 1.0]];
        target += multi_student_t_lpdf(y[lo:hi] | 4.5, mu, S);
      }
    )";
    const std::string o_src = R"(
      parameters { vector[3] y; }
      model {
        vector[3] mu = [0.1, -0.2, 0.3]';
        matrix[3, 3] S = [[1.5, 0.2, 0.0], [0.2, 1.2, 0.1], [0.0, 0.1, 1.0]];
        target += multi_student_t_lpdf(y | 4.5, mu, S);
      }
    )";
    const CompiledModel ocm = compile_source("opt2_mst_o", o_src, "{}");
    const Eval want = eval_interp(*ocm.program.program, {0.3, -0.1, 0.5});
    check_eval(
        "opt2__multi_student_t_dyn_slice", t_src, R"({"lo_in":2,"hi_in":4})",
        {99.0, 0.3, -0.1, 0.5, 99.0},
        [&](const Eval& e) {
          check_close("opt2__multi_student_t_dyn_slice lp", e.lp, want.lp,
                      1e-11);
          check_close("opt2__multi_student_t_dyn_slice g0", e.grad[0], 0.0,
                      1e-12);
          check_close("opt2__multi_student_t_dyn_slice g4", e.grad[4], 0.0,
                      1e-12);
          for (int i = 0; i < 3; ++i)
            check_close(
                "opt2__multi_student_t_dyn_slice g" + std::to_string(i + 1),
                e.grad[i + 1], want.grad[i], 1e-10);
        },
        /*check_fd=*/true);
  });

  // 6. while-loop dynamically sized container with NO compile-time upper bound.
  opt2_check_case("opt2__while_unbounded_vec", [] {
    const std::string src = R"(
      data { int target_n; }
      parameters { real x; }
      model {
        int tn = target_n;
        if (x > 1e9) tn = target_n + 1;
        int k = 1;
        while (k < tn) k *= 2;
        vector[k] v;
        for (i in 1:k) v[i] = x + 0.1 * i;
        target += dot_self(v);
      }
    )";
    double want = 0.0, want_dx = 0.0;
    const double x = 0.75;
    for (int i = 1; i <= 8; ++i) {
      const double vi = x + 0.1 * i;
      want += vi * vi;
      want_dx += 2.0 * vi;
    }
    check_eval(
        "opt2__while_unbounded_vec", src, R"({"target_n":5})", {x},
        [&](const Eval& e) {
          check_close("opt2__while_unbounded_vec lp", e.lp, want, 1e-12);
          check_close("opt2__while_unbounded_vec dx", e.grad[0], want_dx,
                      1e-12);
        },
        /*check_fd=*/true);
  });

  // 7. Changing rank-3/rank-4 multidimensional shapes across repeated evals.
  opt2_check_case("opt2__rank3_changing_shapes", [] {
    const std::string src = R"(
      data { int max_d; }
      parameters { real s1; real s2; real s3; real x; }
      model {
        int a = (s1 > 0.5) ? 3 : ((s1 < -0.5) ? 0 : 2);
        int b = (s2 > 0.0) ? 3 : 2;
        int c = (s3 > 0.0) ? 2 : 1;
        array[a, b, c] real t;
        for (i in 1:a) for (j in 1:b) for (k in 1:c)
          t[i, j, k] = x + 0.1 * i;
        real acc = 0.0;
        for (i in 1:a) for (j in 1:b) for (k in 1:c)
          acc += t[i, j, k];
        target += acc + 0.0 * max_d;
      }
    )";
    const CompiledModel cm =
        compile_source("opt2__rank3_changing_shapes", src, R"({"max_d":3})");
    ir::InterpRunner runner(*cm.program.program->module, cm.program.program->ad,
                            cm.program.program->plain_fn);
    // Sequence: 2x3x2 -> 2x2x1 -> 0x2x1 -> 3x2x2
    struct ShapePt {
      std::vector<double> p;
      int a, b, c;
    };
    const std::vector<ShapePt> pts = {
        {{0.0, 1.0, 1.0, 0.5}, 2, 3, 2},
        {{0.0, -1.0, -1.0, 0.5}, 2, 2, 1},
        {{-1.0, -1.0, -1.0, 0.5}, 0, 2, 1},
        {{1.0, -1.0, 1.0, 0.5}, 3, 2, 2},
    };
    for (const auto& pt : pts) {
      std::vector<double> g(4, 0.0);
      const double lp = runner.gradient(pt.p.data(), 1.0, g.data());
      double want = 0.0;
      for (int i = 1; i <= pt.a; ++i) want += pt.b * pt.c * (pt.p[3] + 0.1 * i);
      check_close("opt2__rank3_changing_shapes lp", lp, want, 1e-12);
      check_close("opt2__rank3_changing_shapes gx", g[3],
                  static_cast<double>(pt.a * pt.b * pt.c), 1e-12);
    }
    ++g_cases;
  });

  // 8. print() ordering/count and untaken-branch silence with dynamic slices.
  opt2_check_case("opt2__print_ordering_and_untaken", [] {
    const std::string src = R"(
      data { int lo_in; int hi_in; }
      parameters { vector[5] v; real flag; }
      model {
        int lo = lo_in; int hi = hi_in;
        if (flag > 1e9) { lo = 1; hi = 2; }
        print("A=", lo);
        if (flag > 0.0) {
          print("B=", sum(v[lo:hi]));
        } else {
          print("NEVER=", sum(v[lo:hi]));
        }
        print("C=", hi);
        target += sum(v[lo:hi]);
      }
    )";
    const CompiledModel cm = compile_source("opt2__print_dyn_slice", src,
                                            R"({"lo_in":2,"hi_in":4})");
    ir::InterpRunner runner(*cm.program.program->module, cm.program.program->ad,
                            cm.program.program->plain_fn);
    std::string sink;
    runner.set_print_sink(&sink);
    const std::vector<double> p{99.0, 1.0, 2.0, 3.0, 99.0, 1.0};
    std::vector<double> g(6, 0.0);
    const double lp = runner.gradient(p.data(), 1.0, g.data());
    check_close("opt2__print_dyn_slice lp", lp, 6.0, 1e-12);
    const size_t pa = sink.find("A=2");
    const size_t pb = sink.find("B=6");
    const size_t pc = sink.find("C=4");
    expect_true("opt2__print_dyn_slice saw A,B,C in order",
                pa != std::string::npos && pb != std::string::npos &&
                    pc != std::string::npos && pa < pb && pb < pc);
    expect_true("opt2__print_dyn_slice untaken silent",
                sink.find("NEVER=") == std::string::npos);
    ++g_cases;
  });

  // 9. Early reject() inside nested while with shape change.
  opt2_check_case("opt2__nested_while_early_reject", [] {
    const std::string src = R"(
      parameters { real x; }
      model {
        int i = 0;
        real acc = 0.0;
        while (i < 4) {
          i += 1;
          int k = i;
          vector[k] v = rep_vector(x, k);
          if (i == 2 && x < 0.0) reject("reject: early_neg");
          acc += sum(v);
        }
        target += acc;
      }
    )";
    check_throws("opt2__nested_while_early_reject", src, "{}", {-1.0});
    check_eval(
        "opt2__nested_while_no_reject", src, "{}", {1.0}, [](const Eval& e) {
          check_close("opt2__nested_while_no_reject lp", e.lp, 10.0, 1e-12);
        });
  });

  // 10. Mixed static/dynamic ND-array assign checks every logical dim, not flat
  // len.
  opt2_check_case("opt2__r1_nd_shape_mismatch", [] {
    const std::string src = R"(
      data { int n; }
      parameters { real x; real fk; }
      model {
        int nn = 0;
        while (nn < n && fk > -1e9) nn += 1;
        array[3, 2] real src = {{1, 2}, {3, 4}, {5, 6}};
        array[nn, 3] real dst;
        dst = src;
        target += x;
      }
    )";
    const CompiledModel cm =
        compile_source("opt2__r1_nd_shape_mismatch_ir", src, R"({"n": 2})");
    expect_true("opt2__r1_nd_shape_mismatch emitted kDyn IR",
                ir::has_dyn_ir(*cm.program.program->module));
    check_throws("opt2__r1_nd_shape_mismatch", src, R"({"n": 2})", {0.5, 0.0});
  });

  // 11. Dynamic multi_student_t_lupdf drops constant quad term when all args
  // are data.
  opt2_check_case("opt2__r1_mst_lupdf_all_data", [] {
    const std::string src = R"(
      data { int k; vector[k] y; vector[k] mu; matrix[k, k] S; }
      parameters { real x; real fk; }
      model {
        int kk = 0;
        while (kk < k && fk > -1e9) kk += 1;
        target += multi_student_t_lupdf(y[1:kk] | 4.0, mu[1:kk], S[1:kk, 1:kk]) + x;
      }
    )";
    check_eval(
        "opt2__r1_mst_lupdf_all_data", src,
        R"({"k": 2, "y": [0.5, 0.5], "mu": [0, 0], "S": [[1, 0], [0, 1]]})",
        {1.25, 0.0}, [](const Eval& e) {
          check_close("opt2__r1_mst_lupdf_all_data lp", e.lp, 1.25, 1e-12);
        });
  });

  // 12. Mixed dynamic/static 2D array elementwise op preserves outer-major
  // layout.
  opt2_check_case("opt2__r1_mixed_2d_array_fmax", [] {
    const std::string src = R"(
      data { int n; }
      parameters { real x; }
      model {
        int nn = 0;
        while (nn < n) nn += 1;
        array[nn, 3] real a;
        a[1, 1] = 1.0; a[1, 2] = 20.0; a[1, 3] = 3.0;
        a[2, 1] = 4.0; a[2, 2] = 5.0;  a[2, 3] = 60.0;
        array[2, 3] real b = {{10.0, 2.0, 30.0}, {40.0, 50.0, 6.0}};
        array[nn, 3] real c = fmax(a, b);
        // Outer-major: c[1,2]=fmax(20,2)=20, c[2,1]=fmax(4,40)=40, c[2,3]=fmax(60,6)=60.
        target += c[1, 2] + 2.0 * c[2, 1] + 3.0 * c[2, 3] + x;
      }
    )";
    check_eval("opt2__r1_mixed_2d_array_fmax", src, R"({"n": 2})", {0.5},
               [](const Eval& e) {
                 const double want = 20.0 + 2.0 * 40.0 + 3.0 * 60.0 + 0.5;
                 check_close("opt2__r1_mixed_2d_array_fmax lp", e.lp, want,
                             1e-12);
               });
  });

  // 13. Dirichlet NaN/Inf checks & multi_student_t NaN/Inf/empty-y parity.
  opt2_check_case("opt2__r1_dirichlet_mst_domain_empty", [] {
    const std::string dir_src = R"(
      data { int k; real t1; real a1; }
      parameters { real x; real fk; }
      model {
        int kk = 0;
        while (kk < k && fk > -1e9) kk += 1;
        vector[kk] th = rep_vector(0.5, kk);
        th[1] = t1;
        vector[kk] al = rep_vector(1.0, kk);
        al[1] = a1;
        target += dirichlet_lpdf(th | al) + x;
      }
    )";
    check_throws("opt2__r1_dirichlet_zero_alpha", dir_src,
                 R"({"k": 2, "t1": 0.5, "a1": 0.0})", {0.0, 0.0});
    const std::string dir_nan_src = R"(
      data { int k; }
      parameters { real x; real fk; }
      model {
        int kk = 0;
        while (kk < k && fk > -1e9) kk += 1;
        vector[kk] th = rep_vector(0.5, kk);
        th[1] = not_a_number();
        vector[kk] al = rep_vector(1.0, kk);
        target += dirichlet_lpdf(th | al) + x;
      }
    )";
    check_throws("opt2__r1_dirichlet_nan_th_val", dir_nan_src, R"({"k": 2})",
                 {0.0, 0.0});
    const std::string dir_inf_a_src = R"(
      data { int k; }
      parameters { real x; real fk; }
      model {
        int kk = 0;
        while (kk < k && fk > -1e9) kk += 1;
        vector[kk] th = rep_vector(0.5, kk);
        vector[kk] al = rep_vector(1.0, kk);
        al[1] = positive_infinity();
        target += dirichlet_lpdf(th | al) + x;
      }
    )";
    check_throws("opt2__r1_dirichlet_inf_alpha", dir_inf_a_src, R"({"k": 2})",
                 {0.0, 0.0});

    const std::string mst_empty_src = R"(
      data { int k; }
      parameters { real x; real fk; }
      model {
        int kk = 0;
        while (kk < k && fk > -1e9) kk += 1;
        vector[kk] y = rep_vector(0.0, kk);
        vector[kk] mu = rep_vector(0.0, kk);
        matrix[kk, kk] S = rep_matrix(0.0, kk, kk);
        target += multi_student_t_lpdf(y | 4.0, mu, S) + x;
      }
    )";
    check_eval("opt2__r1_mst_empty_y", mst_empty_src, R"({"k": 0})", {2.5, 0.0},
               [](const Eval& e) {
                 check_close("opt2__r1_mst_empty_y lp", e.lp, 2.5, 1e-12);
               });
    const std::string mst_nan_nu_src = R"(
      data { int k; }
      parameters { real x; real fk; }
      model {
        int kk = 0;
        while (kk < k && fk > -1e9) kk += 1;
        vector[kk] y = rep_vector(0.0, kk);
        vector[kk] mu = rep_vector(0.0, kk);
        matrix[kk, kk] S = rep_matrix(0.0, kk, kk);
        target += multi_student_t_lpdf(y | not_a_number(), mu, S) + x;
      }
    )";
    check_throws("opt2__r1_mst_nan_nu_empty_y", mst_nan_nu_src, R"({"k": 0})",
                 {0.0, 0.0});
    const std::string mst_inf_nu_src = R"(
      data { int k; }
      parameters { real x; real fk; }
      model {
        int kk = 0;
        while (kk < k && fk > -1e9) kk += 1;
        vector[kk] y = rep_vector(0.0, kk);
        vector[kk] mu = rep_vector(0.0, kk);
        matrix[kk, kk] S = rep_matrix(0.0, kk, kk);
        target += multi_student_t_lpdf(y | positive_infinity(), mu, S) + x;
      }
    )";
    check_throws("opt2__r1_mst_inf_nu_empty_y", mst_inf_nu_src, R"({"k": 0})",
                 {0.0, 0.0});
    const std::string mst_nan_y_src = R"(
      data { int k; matrix[k, k] S; }
      parameters { real x; real fk; }
      model {
        int kk = 0;
        while (kk < k && fk > -1e9) kk += 1;
        vector[kk] y = rep_vector(0.0, kk);
        y[1] = not_a_number();
        vector[kk] mu = rep_vector(0.0, kk);
        target += multi_student_t_lpdf(y | 4.0, mu, S[1:kk, 1:kk]) + x;
      }
    )";
    check_throws("opt2__r1_mst_nan_y", mst_nan_y_src,
                 R"({"k": 2, "S": [[1, 0], [0, 1]]})", {0.0, 0.0});
    const std::string mst_inf_mu_src = R"(
      data { int k; matrix[k, k] S; }
      parameters { real x; real fk; }
      model {
        int kk = 0;
        while (kk < k && fk > -1e9) kk += 1;
        vector[kk] y = rep_vector(0.0, kk);
        vector[kk] mu = rep_vector(0.0, kk);
        mu[1] = positive_infinity();
        target += multi_student_t_lpdf(y | 4.0, mu, S[1:kk, 1:kk]) + x;
      }
    )";
    check_throws("opt2__r1_mst_inf_mu", mst_inf_mu_src,
                 R"({"k": 2, "S": [[1, 0], [0, 1]]})", {0.0, 0.0});
    // Retired multi_student_t onto .stanfunctions via dynamic OP_LDLT_D:
    // rejects non-symmetric dynamic scale matrix and handles array[] vector y.
    const std::string mst_asym_src = R"(
      data { int k; }
      parameters { real x; real fk; }
      model {
        int kk = 0;
        while (kk < k && fk > -1e9) kk += 1;
        vector[kk] y = rep_vector(0.0, kk);
        vector[kk] mu = rep_vector(0.0, kk);
        matrix[kk, kk] S = diag_matrix(rep_vector(1.0, kk));
        S[1, 2] = 0.5;
        target += multi_student_t_lpdf(y | 4.0, mu, S) + x;
      }
    )";
    check_throws("opt2__mst_dyn_asymmetric_rejects", mst_asym_src,
                 R"({"k": 2})", {0.0, 0.0});
    const std::string mst_rv_src = R"(
      data { int k; }
      parameters { row_vector[3] y; row_vector[3] mu; real fk; }
      model {
        int kk = 0;
        while (kk < k && fk > -1e9) kk += 1;
        matrix[kk, kk] S = diag_matrix(rep_vector(2.0, kk));
        target += multi_student_t_lpdf(y[1:kk] | 5.0, mu[1:kk], S);
      }
    )";
    const std::string mst_rv_ref = R"(
      parameters { row_vector[2] y; row_vector[2] mu; }
      model {
        target += multi_student_t_lpdf(y | 5.0, mu,
                                       diag_matrix(rep_vector(2.0, 2)));
      }
    )";
    {
      const CompiledModel cm_ref = compile_source("mst_rv_ref", mst_rv_ref);
      const Eval want =
          eval_interp(*cm_ref.program.program, {0.3, -0.4, 0.7, 0.1});
      check_eval("opt2__mst_dyn_row_vec", mst_rv_src, R"({"k": 2})",
                 {0.3, -0.4, 9.0, 0.7, 0.1, -9.0, 0.0}, [&](const Eval& e) {
                   check_close("opt2__mst_dyn_row_vec lp", e.lp, want.lp,
                               1e-11);
                   check_close("opt2__mst_dyn_row_vec g0", e.grad[0],
                               want.grad[0], 1e-11);
                   check_close("opt2__mst_dyn_row_vec g1", e.grad[1],
                               want.grad[1], 1e-11);
                   check_close("opt2__mst_dyn_row_vec g3", e.grad[3],
                               want.grad[2], 1e-11);
                   check_close("opt2__mst_dyn_row_vec g4", e.grad[4],
                               want.grad[3], 1e-11);
                 });
    }
    // Retired dynamic array-outcome categorical_logit onto .stanfunctions.
    const std::string cat_arr_src = R"(
      data { int k; array[3] int y; }
      parameters { vector[4] beta; real fk; }
      model {
        int kk = 0;
        while (kk < k && fk > -1e9) kk += 1;
        target += categorical_logit_lpmf(y[1:kk] | beta[1:kk]);
      }
    )";
    const std::string cat_arr_ref = R"(
      data { array[3] int y; }
      parameters { vector[3] beta; }
      model { target += categorical_logit_lpmf(y | beta); }
    )";
    {
      const CompiledModel cm_ref =
          compile_source("cat_arr_ref", cat_arr_ref, R"({"y": [1, 3, 2]})");
      const Eval want = eval_interp(*cm_ref.program.program, {0.2, -0.5, 0.8});
      check_eval(
          "opt2__cat_logit_dyn_arr", cat_arr_src, R"({"k": 3, "y": [1, 3, 2]})",
          {0.2, -0.5, 0.8, 9.0, 0.0}, [&](const Eval& e) {
            check_close("opt2__cat_logit_dyn_arr lp", e.lp, want.lp, 1e-12);
            for (int i = 0; i < 3; ++i)
              check_close("opt2__cat_logit_dyn_arr g", e.grad[i], want.grad[i],
                          1e-12);
            check_close("opt2__cat_logit_dyn_arr g3", e.grad[3], 0.0, 1e-12);
          });
    }
  });

  // 14. diag_matrix(dyn_vec) works on kDyn IR for k=0 and k>0 with AD.
  opt2_check_case("opt2__p4_diag_matrix_dyn", [] {
    const std::string src = R"(
      data { int k; }
      parameters { vector[3] v; real fk; }
      model {
        int kk = 0;
        while (kk < k && fk > -1e9) kk += 1;
        vector[kk] dv = v[1:kk];
        matrix[kk, kk] D = diag_matrix(dv);
        target += sum(D * D) + fk;
      }
    )";
    const CompiledModel cm =
        compile_source("opt2__p4_diag_matrix_dyn_ir", src, R"({"k": 3})");
    expect_true("opt2__p4_diag_matrix_dyn emitted kDyn IR",
                ir::has_dyn_ir(*cm.program.program->module));
    check_eval(
        "opt2__p4_diag_matrix_dyn k3", src, R"({"k": 3})",
        {1.5, -2.0, 3.0, 0.0}, [](const Eval& e) {
          check_close("opt2__p4_diag_matrix_dyn k3 lp", e.lp, 2.25 + 4.0 + 9.0,
                      1e-12);
          check_close("opt2__p4_diag_matrix_dyn k3 g0", e.grad[0], 3.0, 1e-12);
          check_close("opt2__p4_diag_matrix_dyn k3 g1", e.grad[1], -4.0, 1e-12);
          check_close("opt2__p4_diag_matrix_dyn k3 g2", e.grad[2], 6.0, 1e-12);
        });
    check_eval("opt2__p4_diag_matrix_dyn k0", src, R"({"k": 0})",
               {1.5, -2.0, 3.0, 0.0}, [](const Eval& e) {
                 check_close("opt2__p4_diag_matrix_dyn k0 lp", e.lp, 0.0,
                             1e-12);
               });
  });

  // 15. Static dirichlet_lpdf rejects alpha[i] = +Inf instead of returning NaN.
  opt2_check_case("opt2__p4_static_dirichlet_inf_alpha", [] {
    const std::string src = R"(
      data { int k; vector[k] th; vector[k] al; }
      parameters { real x; }
      model {
        vector[k] a = al;
        a[1] = positive_infinity();
        target += dirichlet_lpdf(th | a) + x;
      }
    )";
    check_throws("opt2__p4_static_dirichlet_inf_alpha", src,
                 R"({"k": 2, "th": [0.5, 0.5], "al": [1.0, 1.0]})", {0.5});
  });

  // 16. Dynamic zeros_vector/ones_vector/zeros_array/ones_array use kDyn IR.
  opt2_check_case("opt2__p4_dyn_zeros_ones_ctor", [] {
    const std::string src = R"(
      data { int k; }
      parameters { real x; real fk; }
      model {
        int kk = 0;
        while (kk < k && fk > -1e9) kk += 1;
        vector[kk] z = zeros_vector(kk);
        vector[kk] o = ones_vector(kk);
        array[kk] real za = zeros_array(kk);
        array[kk] real oa = ones_array(kk);
        target += (sum(z) + sum(o) + sum(za) + sum(oa)) * x;
      }
    )";
    const CompiledModel cm =
        compile_source("opt2__p4_dyn_zeros_ones_ctor_ir", src, R"({"k": 4})");
    expect_true("opt2__p4_dyn_zeros_ones_ctor emitted kDyn IR",
                ir::has_dyn_ir(*cm.program.program->module));
    check_eval("opt2__p4_dyn_zeros_ones_ctor k4", src, R"({"k": 4})",
               {1.5, 0.0}, [](const Eval& e) {
                 check_close("opt2__p4_dyn_zeros_ones_ctor k4 lp", e.lp, 12.0,
                             1e-12);
                 check_close("opt2__p4_dyn_zeros_ones_ctor k4 g0", e.grad[0],
                             8.0, 1e-12);
               });
    const std::string nested_src = R"(
      data { int k; }
      parameters { real x; real fk; }
      model {
        int kk = 0;
        while (kk < k && fk > -1e9) kk += 1;
        matrix[kk, kk] D = diag_matrix(ones_vector(kk));
        target += (sum(ones_vector(kk)) + sum(zeros_vector(kk))
                   + sum(ones_array(kk)) + sum(D * D)) * x;
      }
    )";
    check_eval("opt2__p4_dyn_zeros_ones_nested k4", nested_src, R"({"k": 4})",
               {1.5, 0.0}, [](const Eval& e) {
                 check_close("opt2__p4_dyn_zeros_ones_nested k4 lp", e.lp, 18.0,
                             1e-12);
                 check_close("opt2__p4_dyn_zeros_ones_nested k4 g0", e.grad[0],
                             12.0, 1e-12);
               });
    check_eval("opt2__p4_dyn_zeros_ones_nested k0", nested_src, R"({"k": 0})",
               {1.5, 0.0}, [](const Eval& e) {
                 check_close("opt2__p4_dyn_zeros_ones_nested k0 lp", e.lp, 0.0,
                             1e-12);
                 check_close("opt2__p4_dyn_zeros_ones_nested k0 g0", e.grad[0],
                             0.0, 1e-12);
               });
  });

  // 17. Dynamic determinant uses OP_DETERMINANT (Stan Math parity on singular
  // zero-pivot matrices and ctx_scratch path for n > 8).
  opt2_check_case("opt2__p4fix_det_singular_and_large", [] {
    const std::string sing_src = R"(
      data { int k; }
      parameters { real x; real fk; }
      model {
        int kk = 0;
        while (kk < k && fk > -1e9) kk += 1;
        matrix[kk, kk] A = rep_matrix(0.0, kk, kk);
        A[1, 2] = 1.0;
        A[2, 1] = x;
        A[2, 2] = 1.0;
        target += determinant(A);
      }
    )";
    const CompiledModel cm =
        compile_source("opt2__p4fix_det_sing_ir", sing_src, R"({"k": 2})");
    expect_true("opt2__p4fix_det_sing emitted kDyn IR",
                ir::has_dyn_ir(*cm.program.program->module));
    expect_true("opt2__p4fix_det_sing emitted OP_DETERMINANT",
                has_opcode(*cm.program.program, OP_DETERMINANT));
    const Eval interp0 = eval_interp(*cm.program.program, {0.0, 0.0});
    check_close("opt2__p4fix_det_sing x0 lp", interp0.lp, 0.0, 1e-12);
    expect_true("opt2__p4fix_det_sing x0 grad is NaN (matches Stan Math)",
                std::isnan(interp0.grad[0]));
    if (ir::jit_available()) {
      const Eval jit0 =
          eval_jit(*cm.program.program, {0.0, 0.0}, "opt2__p4fix_det_sing x0");
      check_close("opt2__p4fix_det_sing x0 jit lp", jit0.lp, 0.0, 1e-12);
      expect_true("opt2__p4fix_det_sing x0 jit grad is NaN",
                  std::isnan(jit0.grad[0]));
    }
    check_eval(
        "opt2__p4fix_det_sing x=0.25", sing_src, R"({"k": 2})", {0.25, 0.0},
        [](const Eval& e) {
          check_close("opt2__p4fix_det_sing x=0.25 lp", e.lp, -0.25, 1e-12);
          check_close("opt2__p4fix_det_sing x=0.25 g0", e.grad[0], -1.0, 1e-12);
        });
    const std::string large_src = R"(
      data { int k; }
      parameters { real x; real fk; }
      model {
        int kk = 0;
        while (kk < k && fk > -1e9) kk += 1;
        matrix[kk, kk] A = diag_matrix(rep_vector(1.0 + x, kk));
        target += determinant(A);
      }
    )";
    check_eval("opt2__p4fix_det_large k=10", large_src, R"({"k": 10})",
               {0.1, 0.0}, [](const Eval& e) {
                 const double want = std::pow(1.1, 10.0);
                 const double dwant = 10.0 * std::pow(1.1, 9.0);
                 check_close("opt2__p4fix_det_large k10 lp", e.lp, want, 1e-11);
                 check_close("opt2__p4fix_det_large k10 g0", e.grad[0], dwant,
                             1e-11);
               });
    check_eval("opt2__p4fix_det_large k=0", large_src, R"({"k": 0})",
               {0.1, 0.0}, [](const Eval& e) {
                 check_close("opt2__p4fix_det_large k0 lp", e.lp, 1.0, 1e-12);
                 check_close("opt2__p4fix_det_large k0 g0", e.grad[0], 0.0,
                             1e-12);
               });
  });

  // 18. try_dyn_declare evaluates effectful extent expressions at most once.
  opt2_check_case("opt2__p4fix_dyn_declare_effect_once", [] {
    const std::string vec_src = R"(
      functions {
        int extent_lp(real x) {
          target += 10.0 * x;
          return 3;
        }
      }
      data { int k; }
      parameters { real x; real fk; }
      model {
        vector[extent_lp(x)] v = rep_vector(1.0, 3);
        target += sum(v);
      }
    )";
    check_eval("opt2__p4fix_decl_vec_effect_once", vec_src, R"({"k": 3})",
               {1.5, 0.0}, [](const Eval& e) {
                 check_close("opt2__p4fix_decl_vec_effect_once lp", e.lp, 18.0,
                             1e-12);
                 check_close("opt2__p4fix_decl_vec_effect_once g0", e.grad[0],
                             10.0, 1e-12);
               });
    const std::string mat_src = R"(
      functions {
        int extent_lp(real x) {
          target += 10.0 * x;
          return 3;
        }
      }
      data { int k; }
      parameters { real x; real fk; }
      model {
        int kk = 0;
        while (kk < k && fk > -1e9) kk += 1;
        matrix[extent_lp(x), kk] m = rep_matrix(1.0, 3, kk);
        target += sum(m);
      }
    )";
    check_eval("opt2__p4fix_decl_mat_effect_once", mat_src, R"({"k": 2})",
               {1.5, 0.0}, [](const Eval& e) {
                 check_close("opt2__p4fix_decl_mat_effect_once lp", e.lp, 21.0,
                             1e-12);
                 check_close("opt2__p4fix_decl_mat_effect_once g0", e.grad[0],
                             10.0, 1e-12);
               });
  });

  // 19. Dynamic head/tail/segment emit Stan-style bounds errors (not generic
  // DynView range out of bounds).
  opt2_check_case("opt2__p4fix_dyn_head_tail_segment_bounds", [] {
    auto expect_stan_err = [](const std::string& label, const std::string& src,
                              const std::string& data_json,
                              const std::vector<double>& params,
                              const std::string& tok) {
      const CompiledModel cm = compile_source(label, src, data_json);
      bool threw = false;
      std::string msg;
      try {
        (void)eval_interp(*cm.program.program, params);
      } catch (const std::exception& e) {
        threw = true;
        msg = e.what();
      }
      expect_true(label + " throws", threw);
      expect_true(
          label + " Stan-style message: " + msg,
          msg.find(tok) != std::string::npos &&
              msg.find("DynView range out of bounds") == std::string::npos);
    };
    expect_stan_err("dyn_head_oob", R"(
      data { int k; int n; }
      parameters { vector[k] x; real fk; }
      model {
        int kk = 0;
        while (kk < k && fk > -1e9) kk += 1;
        vector[kk] v = x[1:kk];
        target += sum(head(v, n));
      }
    )",
                    R"({"k": 4, "n": 6})", {1, 2, 3, 4, 0}, "head:");
    expect_stan_err("dyn_tail_oob", R"(
      data { int k; int n; }
      parameters { vector[k] x; real fk; }
      model {
        int kk = 0;
        while (kk < k && fk > -1e9) kk += 1;
        vector[kk] v = x[1:kk];
        target += sum(tail(v, n));
      }
    )",
                    R"({"k": 4, "n": 6})", {1, 2, 3, 4, 0}, "tail:");
    expect_stan_err("dyn_segment_oob", R"(
      data { int k; int pos; int n; }
      parameters { vector[k] x; real fk; }
      model {
        int kk = 0;
        while (kk < k && fk > -1e9) kk += 1;
        vector[kk] v = x[1:kk];
        target += sum(segment(v, pos, n));
      }
    )",
                    R"({"k": 4, "pos": 3, "n": 5})", {1, 2, 3, 4, 0},
                    "segment:");
    expect_stan_err("dyn_segment_pos0", R"(
      data { int k; int pos; int n; }
      parameters { vector[k] x; real fk; }
      model {
        int kk = 0;
        while (kk < k && fk > -1e9) kk += 1;
        vector[kk] v = x[1:kk];
        target += sum(segment(v, pos, n));
      }
    )",
                    R"({"k": 4, "pos": 0, "n": 1})", {1, 2, 3, 4, 0},
                    "segment:");
  });

  // 20. v0.35 parity ops: empty (k=0), block/sub_row/sub_col, and domain
  // checks.
  opt2_check_case("opt2__v035_parity_ops_edges_and_checks", [] {
    const std::string empty_src = R"(
      data { int k; }
      parameters { real x; real fk; }
      model {
        int kk = 0;
        while (kk < k && fk > -1e9) kk += 1;
        vector[kk] v = rep_vector(x, kk);
        matrix[kk, kk] M = diag_matrix(v);
        target += sum(reverse(v)) + sum(cumulative_sum(v))
                + sum(sort_asc(v)) + sum(sort_desc(v))
                + norm1(v) + norm2(v) + trace(M)
                + sum(diagonal(M)) + sum(crossprod(M)) + sum(tcrossprod(M))
                + sum(diag_pre_multiply(v, M))
                + sum(gp_exp_quad_cov(to_array_1d(v), 1.2, 0.8));
      }
    )";
    check_eval("v035_edges k0", empty_src, R"({"k": 0})", {1.5, 0.0},
               [](const Eval& e) {
                 check_close("v035_edges k0 lp", e.lp, 0.0, 1e-12);
                 check_close("v035_edges k0 g0", e.grad[0], 0.0, 1e-12);
               });
    const std::string sub_src = R"(
      data { int k; }
      parameters { matrix[4, 4] M; real fk; }
      model {
        int kk = 0;
        while (kk < k && fk > -1e9) kk += 1;
        matrix[kk, kk] S = M[1:kk, 1:kk];
        target += sum(block(S, 1, 1, kk, kk))
                + sum(sub_row(S, 1, 1, kk))
                + sum(sub_col(S, 1, 1, kk));
      }
    )";
    check_eval("v035_sub_ops k3", sub_src, R"({"k": 3})",
               std::vector<double>(17, 0.5), [](const Eval& e) {
                 check_close("v035_sub_ops k3 lp", e.lp, 7.5, 1e-12);
               });
    check_eval("v035_softmax_empty", R"(
      data { int k; }
      parameters { real x; real fk; }
      model {
        int kk = 0;
        while (kk < k && fk > -1e9) kk += 1;
        vector[kk] v = rep_vector(x, kk);
        target += sum(softmax(v)) + sum(log_softmax(v));
      }
    )",
               R"({"k": 0})", {0.5, 0.0}, [](const Eval& e) {
                 check_close("v035_softmax_empty lp", e.lp, 0.0, 1e-12);
                 check_close("v035_softmax_empty g0", e.grad[0], 0.0, 1e-12);
               });
    check_throws("v035_cat_logit_oob", R"(
      data { int k; int y; }
      parameters { vector[4] beta; real fk; }
      model {
        int kk = 0;
        while (kk < k && fk > -1e9) kk += 1;
        target += categorical_logit_lpmf(y | beta[1:kk]);
      }
    )",
                 R"({"k": 3, "y": 4})", {0.1, 0.2, 0.3, 0.4, 0.0});
    check_throws("v035_ordered_logistic_oob", R"(
      data { int k; int y; }
      parameters { real eta; vector[4] c; real fk; }
      model {
        int kk = 0;
        while (kk < k && fk > -1e9) kk += 1;
        target += ordered_logistic_lpmf(y | eta, c[1:kk]);
      }
    )",
                 R"({"k": 2, "y": 4})", {0.1, -0.5, 0.5, 1.0, 2.0, 0.0});
    check_throws("v035_ordered_logistic_unordered", R"(
      data { int k; int y; }
      parameters { real eta; vector[4] c; real fk; }
      model {
        int kk = 0;
        while (kk < k && fk > -1e9) kk += 1;
        target += ordered_logistic_lpmf(y | eta, c[1:kk]);
      }
    )",
                 R"({"k": 2, "y": 1})", {0.1, 0.5, -0.5, 1.0, 2.0, 0.0});
    check_throws("v035_block_oob", R"(
      data { int k; }
      parameters { matrix[4, 4] M; real fk; }
      model {
        int kk = 0;
        while (kk < k && fk > -1e9) kk += 1;
        matrix[kk, kk] S = M[1:kk, 1:kk];
        target += sum(block(S, 1, 1, kk + 1, kk));
      }
    )",
                 R"({"k": 2})", std::vector<double>(17, 0.5));
    check_throws("v035_gp_nonpos_rho", R"(
      data { int k; }
      parameters { vector[4] x; real rho; real fk; }
      model {
        int kk = 0;
        while (kk < k && fk > -1e9) kk += 1;
        target += sum(gp_exp_quad_cov(to_array_1d(x[1:kk]), 1.0, rho));
      }
    )",
                 R"({"k": 2})", {0.1, 0.2, 0.3, 0.4, -0.5, 0.0});

    // R1 P1 #1: ordered_logistic interior tail stability at eta=1000, c=[0,1].
    check_eval("r1_ol_extreme_eta", R"(
      data { int k; int y; }
      parameters { real eta; vector[4] c; real fk; }
      model {
        int kk = 0;
        while (kk < k && fk > -1e9) kk += 1;
        target += ordered_logistic_lpmf(y | eta, c[1:kk]);
      }
    )",
               R"({"k": 2, "y": 2})", {1000.0, 0.0, 1.0, 2.0, 3.0, 0.0},
               [](const Eval& e) {
                 const double want = std::log(-std::expm1(-1.0)) - 999.0;
                 check_close("r1_ol_extreme_eta lp", e.lp, want, 1e-9);
                 check_close("r1_ol_extreme_eta deta", e.grad[0], -1.0, 1e-9);
               });
    // R1 P2 #6: ordered_logistic K==1 (0 cutpoints) -> 0.0; empty cat_logit ->
    // 0.0.
    check_eval("r1_ol_k1_zero_cuts", R"(
      data { int k; }
      parameters { real eta; vector[2] c; real fk; }
      model {
        int kk = 0;
        while (kk < k && fk > -1e9) kk += 1;
        target += ordered_logistic_lpmf(1 | eta, c[1:kk]);
      }
    )",
               R"({"k": 0})", {0.5, 0.0, 1.0, 0.0}, [](const Eval& e) {
                 check_close("r1_ol_k1 lp", e.lp, 0.0, 1e-12);
                 check_close("r1_ol_k1 deta", e.grad[0], 0.0, 1e-12);
               });
    check_eval("r1_cat_logit_empty_y", R"(
      data { int k; }
      parameters { vector[2] beta; real fk; }
      model {
        int kk = 0;
        while (kk < k && fk > -1e9) kk += 1;
        array[kk] int y = rep_array(1, kk);
        target += categorical_logit_lpmf(y | beta[1:kk]);
      }
    )",
               R"({"k": 0})", {0.2, 0.3, 0.0}, [](const Eval& e) {
                 check_close("r1_cat_logit_empty lp", e.lp, 0.0, 1e-12);
               });
    // R1 P2 #5: ordered_logistic rejects nonfinite cutpoint/eta.
    check_throws("r1_ol_inf_cut", R"(
      data { int k; }
      parameters { real eta; vector[4] c; real fk; }
      model {
        int kk = 0;
        while (kk < k && fk > -1e9) kk += 1;
        vector[kk] cc = c[1:kk];
        cc[1] = negative_infinity();
        cc[kk] = positive_infinity();
        target += ordered_logistic_lpmf(2 | eta, cc);
      }
    )",
                 R"({"k": 3})", {0.0, 0.0, 0.0, 1.0, 2.0, 0.0});
    // R1 P1 #2: gp_exp_quad_cov diagonal == sigma^2 for tiny
    // length_scale=1e-200.
    check_eval("r1_gp_tiny_ls", R"(
      data { int k; }
      parameters { vector[3] x; real sigma; real fk; }
      model {
        int kk = 0;
        while (kk < k && fk > -1e9) kk += 1;
        target += sum(gp_exp_quad_cov(to_array_1d(x[1:kk]), sigma, 1e-200));
      }
    )",
               R"({"k": 3})", {0.0, 1.0, 2.0, 1.5, 0.0}, [](const Eval& e) {
                 check_close("r1_gp_tiny_ls lp", e.lp, 3.0 * 2.25, 1e-12);
                 check_close("r1_gp_tiny_ls dsigma", e.grad[3], 9.0, 1e-12);
               });
    // Subnormal rho=1e-160 makes rho^2 nonzero (~1e-320) while -0.5/rho^2 ==
    // -Inf.
    check_eval("r2_gp_subnormal_ls", R"(
      data { int k; }
      parameters { vector[3] x; real sigma; real fk; }
      model {
        int kk = 0;
        while (kk < k && fk > -1e9) kk += 1;
        target += sum(gp_exp_quad_cov(to_array_1d(x[1:kk]), sigma, 1e-160));
      }
    )",
               R"({"k": 3})", {0.0, 1.0, 2.0, 1.5, 0.0}, [](const Eval& e) {
                 check_close("r2_gp_subnormal_ls lp", e.lp, 3.0 * 2.25, 1e-12);
                 check_close("r2_gp_subnormal_ls dx0", e.grad[0], 0.0, 1e-12);
                 check_close("r2_gp_subnormal_ls dx1", e.grad[1], 0.0, 1e-12);
                 check_close("r2_gp_subnormal_ls dx2", e.grad[2], 0.0, 1e-12);
                 check_close("r2_gp_subnormal_ls dsigma", e.grad[3], 9.0,
                             1e-12);
               });
    // Active parameter rho=1e-160 must not contaminate drho via -0.5/rho^2 div
    // pullback.
    check_eval(
        "r3_gp_active_subnormal_ls", R"(
      data { int k; }
      parameters { vector[3] x; real sigma; real rho; real fk; }
      model {
        int kk = 0;
        while (kk < k && fk > -1e9) kk += 1;
        target += sum(gp_exp_quad_cov(to_array_1d(x[1:kk]), sigma, rho));
      }
    )",
        R"({"k": 3})", {0.0, 1.0, 2.0, 1.5, 1e-160, 0.0},
        [](const Eval& e) {
          check_close("r3_gp_active_subnormal_ls lp", e.lp, 3.0 * 2.25, 1e-12);
          check_close("r3_gp_active_subnormal_ls dx0", e.grad[0], 0.0, 1e-12);
          check_close("r3_gp_active_subnormal_ls dx1", e.grad[1], 0.0, 1e-12);
          check_close("r3_gp_active_subnormal_ls dx2", e.grad[2], 0.0, 1e-12);
          check_close("r3_gp_active_subnormal_ls dsigma", e.grad[3], 9.0,
                      1e-12);
          check_close("r3_gp_active_subnormal_ls drho", e.grad[4], 0.0, 1e-12);
        },
        /*check_fd=*/false);
    // Empty ordered_logistic (array[0] int, vector[0], cutpoints) returns 0
    // for both lpmf and lupmf while still validating cutpoints.
    for (const char* fn : {"ordered_logistic_lpmf", "ordered_logistic_lupmf"}) {
      const std::string src = std::string(R"(
        data { int k; }
        parameters { vector[2] eta; real fk; }
        model {
          int kk = 0;
          while (kk < k && fk > -1e9) kk += 1;
          array[kk] int y;
          target += )") + fn + R"((y | eta[1:kk], [-0.5, 0.5]');
        }
      )";
      check_eval(std::string("r2_ol_empty_") + fn, src, R"({"k": 0})",
                 {0.0, 0.0, 0.0}, [](const Eval& e) {
                   check_close("r2_ol_empty lp", e.lp, 0.0, 1e-12);
                   check_close("r2_ol_empty g0", e.grad[0], 0.0, 1e-12);
                 });
    }
    // R1 P2 #3: rectangular and empty trace.
    check_eval("r1_trace_rect", R"(
      data { int r; int c; }
      parameters { matrix[4, 4] M; real fk; }
      model {
        int rr = 0;
        int cc = 0;
        while (rr < r && fk > -1e9) rr += 1;
        while (cc < c && fk > -1e9) cc += 1;
        target += trace(M[1:rr, 1:cc]);
      }
    )",
               R"({"r": 2, "c": 4})", std::vector<double>(17, 1.5),
               [](const Eval& e) {
                 check_close("r1_trace_rect lp", e.lp, 3.0, 1e-12);
               });
    check_eval("r1_trace_empty", R"(
      data { int r; int c; }
      parameters { matrix[4, 4] M; real fk; }
      model {
        int rr = 0;
        int cc = 0;
        while (rr < r && fk > -1e9) rr += 1;
        while (cc < c && fk > -1e9) cc += 1;
        target += trace(M[1:rr, 1:cc]);
      }
    )",
               R"({"r": 0, "c": 3})", std::vector<double>(17, 1.5),
               [](const Eval& e) {
                 check_close("r1_trace_empty lp", e.lp, 0.0, 1e-12);
               });
    // R1 P2 #10: empty student_t_cdf validates parameters (nu = -1 must throw).
    check_throws("r1_st_cdf_empty_bad_nu", R"(
      data { int k; }
      parameters { vector[2] v; real nu; real fk; }
      model {
        int kk = 0;
        while (kk < k && fk > -1e9) kk += 1;
        target += log(student_t_cdf(v[1:kk] | nu, 0.0, 1.0));
      }
    )",
                 R"({"k": 0})", {0.1, 0.2, -1.0, 0.0});
    // R1 P2 #11: block zero-extent lower endpoint i=1, nrows=0 -> i+nrows-1=0
    // rejected.
    check_throws("r1_block_zero_ext_i1", R"(
      data { int k; }
      parameters { matrix[4, 4] M; real fk; }
      model {
        int kk = 0;
        while (kk < k && fk > -1e9) kk += 1;
        matrix[kk, kk] S = M[1:kk, 1:kk];
        target += sum(block(S, 1, 1, 0, kk));
      }
    )",
                 R"({"k": 2})", std::vector<double>(17, 0.5));
    // R1 P2 #7: sort_asc rejects NaN (even singleton).
    check_throws("r1_sort_nan", R"(
      data { int k; }
      parameters { real x; real fk; }
      model {
        int kk = 0;
        while (kk < k && fk > -1e9) kk += 1;
        vector[kk] v = rep_vector(x, kk);
        v[1] = not_a_number();
        target += sum(sort_asc(v));
      }
    )",
                 R"({"k": 1})", {1.0, 0.0});
    // R1 P2 #12: norm2([0, 0]) gives primal 0.0 and NaN grad (matches Stan
    // Math).
    {
      const std::string n2_src = R"(
        data { int k; }
        parameters { vector[2] v; real fk; }
        model {
          int kk = 0;
          while (kk < k && fk > -1e9) kk += 1;
          target += norm2(v[1:kk]);
        }
      )";
      const CompiledModel cm =
          compile_source("r1_norm2_zero", n2_src, R"({"k": 2})");
      const Eval e = eval_interp(*cm.program.program, {0.0, 0.0, 0.0});
      check_close("r1_norm2_zero lp", e.lp, 0.0, 1e-12);
      expect_true("r1_norm2_zero g0 NaN", std::isnan(e.grad[0]));
      expect_true("r1_norm2_zero g1 NaN", std::isnan(e.grad[1]));
    }
    // R1 P2 #13: log_softmax([+Inf, 0]) -> [NaN, -Inf].
    {
      const std::string ls_src = R"(
        data { int k; }
        parameters { real fk; }
        model {
          int kk = 0;
          while (kk < k && fk > -1e9) kk += 1;
          vector[kk] v = rep_vector(0.0, kk);
          v[1] = positive_infinity();
          vector[kk] r = log_softmax(v);
          target += r[2];
        }
      )";
      const CompiledModel cm =
          compile_source("r1_log_softmax_pinf", ls_src, R"({"k": 2})");
      const Eval e = eval_interp(*cm.program.program, {0.0});
      expect_true("r1_log_softmax_pinf r[2] == -Inf",
                  std::isinf(e.lp) && e.lp < 0.0);
    }
  });

  // 21. Dynamic col/row, contiguous 2D column views (block/sub_col/slice/
  // to_vector), nested 2D recurrence shape-anchor coalescing, and multi-carry
  // JIT assign parity.
  opt2_check_case("opt2__dyn_2d_col_row_views_and_recurrence", [] {
    // 21a. col(M, j) and row(M, i) on runtime-sized matrix with runtime indices
    // (values + exact reverse-AD pullback + JIT parity).
    const std::string col_row_src = R"(
      data { int nr; int nc; int j_pick; int i_pick; }
      parameters { matrix[4, 4] A; vector[4] w_col; row_vector[4] w_row; real fk; }
      model {
        int r = 0;
        int c = 0;
        while (r < nr && fk > -1e9) r += 1;
        while (c < nc && fk > -1e9) c += 1;
        matrix[r, c] M = A[1:r, 1:c];
        vector[r] cj = col(M, j_pick);
        row_vector[c] ri = row(M, i_pick);
        real acc = 0.0;
        for (k in 1:r) acc += w_col[k] * cj[k];
        for (k in 1:c) acc += w_row[k] * ri[k];
        for (j in 1:c) acc += 0.25 * dot_self(col(M, j));
        target += acc;
      }
    )";
    std::vector<double> p_cr;
    for (int k = 1; k <= 16; ++k) p_cr.push_back(0.15 * k - 1.1);
    for (int k = 1; k <= 4; ++k) p_cr.push_back(0.3 * k);
    for (int k = 1; k <= 4; ++k) p_cr.push_back(-0.2 * k);
    p_cr.push_back(0.0);  // fk
    check_eval("dyn_col_row_3x4", col_row_src,
               R"({"nr": 3, "nc": 4, "j_pick": 3, "i_pick": 2})", p_cr,
               [](const Eval& e) {
                 expect_true("dyn_col_row_3x4 finite", std::isfinite(e.lp));
               });

    // 21b. Empty-axis edge cases: 0 x C col(M, j) and R x 0 row(M, i).
    check_eval("dyn_col_0x3", R"(
      data { int nr; int nc; }
      parameters { real x; real fk; }
      model {
        int r = 0;
        int c = 0;
        while (r < nr && fk > -1e9) r += 1;
        while (c < nc && fk > -1e9) c += 1;
        matrix[r, c] M = rep_matrix(x, r, c);
        vector[r] cj = col(M, 2);
        target += sum(cj) + rows(cj);
      }
    )",
               R"({"nr": 0, "nc": 3})", {1.25, 0.0}, [](const Eval& e) {
                 check_close("dyn_col_0x3 lp", e.lp, 0.0, 1e-12);
                 check_close("dyn_col_0x3 g0", e.grad[0], 0.0, 1e-12);
               });
    check_eval("dyn_row_3x0", R"(
      data { int nr; int nc; }
      parameters { real x; real fk; }
      model {
        int r = 0;
        int c = 0;
        while (r < nr && fk > -1e9) r += 1;
        while (c < nc && fk > -1e9) c += 1;
        matrix[r, c] M = rep_matrix(x, r, c);
        row_vector[c] ri = row(M, 2);
        target += sum(ri) + cols(ri);
      }
    )",
               R"({"nr": 3, "nc": 0})", {1.25, 0.0}, [](const Eval& e) {
                 check_close("dyn_row_3x0 lp", e.lp, 0.0, 1e-12);
                 check_close("dyn_row_3x0 g0", e.grad[0], 0.0, 1e-12);
               });

    // 21c. Out-of-range checks for dynamic col / row (Stan-style messages).
    auto expect_err_tok = [](const std::string& label, const std::string& src,
                             const std::string& data_json,
                             const std::vector<double>& params,
                             const std::string& tok) {
      check_throws(label, src, data_json, params);
      const CompiledModel cm = compile_source(label + "_msg", src, data_json);
      std::string msg;
      try {
        (void)eval_interp(*cm.program.program, params);
      } catch (const std::exception& e) {
        msg = e.what();
      }
      expect_true(
          label + " message: " + msg,
          msg.find(tok) != std::string::npos &&
              msg.find("DynView range out of bounds") == std::string::npos);
    };
    const std::string col_oob_src = R"(
      data { int nr; int nc; int j; }
      parameters { real x; real fk; }
      model {
        int r = 0;
        int c = 0;
        while (r < nr && fk > -1e9) r += 1;
        while (c < nc && fk > -1e9) c += 1;
        matrix[r, c] M = rep_matrix(x, r, c);
        target += sum(col(M, j));
      }
    )";
    expect_err_tok("dyn_col_oob_zero", col_oob_src,
                   R"({"nr": 3, "nc": 2, "j": 0})", {1.0, 0.0}, "col:");
    expect_err_tok("dyn_col_oob_hi", col_oob_src,
                   R"({"nr": 3, "nc": 2, "j": 3})", {1.0, 0.0}, "col:");
    expect_err_tok("dyn_col_oob_empty_cols", col_oob_src,
                   R"({"nr": 3, "nc": 0, "j": 1})", {1.0, 0.0}, "col:");
    const std::string row_oob_src = R"(
      data { int nr; int nc; int i; }
      parameters { real x; real fk; }
      model {
        int r = 0;
        int c = 0;
        while (r < nr && fk > -1e9) r += 1;
        while (c < nc && fk > -1e9) c += 1;
        matrix[r, c] M = rep_matrix(x, r, c);
        target += sum(row(M, i));
      }
    )";
    expect_err_tok("dyn_row_oob_zero", row_oob_src,
                   R"({"nr": 2, "nc": 3, "i": 0})", {1.0, 0.0}, "row:");
    expect_err_tok("dyn_row_oob_hi", row_oob_src,
                   R"({"nr": 2, "nc": 3, "i": 3})", {1.0, 0.0}, "row:");
    expect_err_tok("dyn_row_oob_empty_rows", row_oob_src,
                   R"({"nr": 0, "nc": 3, "i": 1})", {1.0, 0.0}, "row:");

    // 21d. Contiguous column views: block(M, i0, j0, nr, 1), sub_col, M[:, j],
    // M[a:b, j], to_vector(M), to_row_vector(M), to_array_1d(M).
    const std::string views_src = R"(
      data { int nr; int nc; }
      parameters { matrix[4, 4] A; real fk; }
      model {
        int r = 0;
        int c = 0;
        while (r < nr && fk > -1e9) r += 1;
        while (c < nc && fk > -1e9) c += 1;
        matrix[r, c] M = A[1:r, 1:c];
        matrix[r - 1, 1] bm = block(M, 2, 2, r - 1, 1);
        vector[r - 1] bmv = to_vector(bm);
        vector[r - 1] sc = sub_col(M, 2, 3, r - 1);
        vector[r] mc = M[:, 1];
        vector[r - 1] mr = M[2:r, 2];
        vector[r * c] tv = to_vector(M);
        row_vector[r * c] trv = to_row_vector(M);
        array[r * c] real ta = to_array_1d(M);
        real acc = dot_self(bmv) + 2.0 * sum(sc) + 3.0 * sum(mc)
                 - 1.5 * sum(mr) + 0.5 * dot_self(tv) + 0.25 * sum(trv)
                 + 0.1 * sum(ta);
        target += acc;
      }
    )";
    std::vector<double> p_v;
    for (int k = 1; k <= 16; ++k) p_v.push_back(-0.9 + 0.13 * k);
    p_v.push_back(0.0);
    check_eval("dyn_2d_contig_views", views_src, R"({"nr": 4, "nc": 3})", p_v,
               [](const Eval& e) {
                 expect_true("dyn_2d_contig_views finite", std::isfinite(e.lp));
               });
    check_throws("dyn_2d_sub_col_oob", R"(
      data { int nr; int nc; }
      parameters { matrix[3, 3] A; real fk; }
      model {
        int r = 0;
        int c = 0;
        while (r < nr && fk > -1e9) r += 1;
        while (c < nc && fk > -1e9) c += 1;
        matrix[r, c] M = A[1:r, 1:c];
        target += sum(sub_col(M, 2, 1, r));
      }
    )",
                 R"({"nr": 3, "nc": 2})", std::vector<double>(10, 0.5));
    check_throws("dyn_2d_col_slice_oob", R"(
      data { int nr; int nc; }
      parameters { matrix[3, 3] A; real fk; }
      model {
        int r = 0;
        int c = 0;
        while (r < nr && fk > -1e9) r += 1;
        while (c < nc && fk > -1e9) c += 1;
        matrix[r, c] M = A[1:r, 1:c];
        target += sum(M[1:(r + 1), 1]);
      }
    )",
                 R"({"nr": 3, "nc": 2})", std::vector<double>(10, 0.5));

    // 21e. Nested 2D dynamic recurrence with block+to_vector+col: verifies
    // exact AD/FD/JIT parity AND that shape-anchor coalescing eliminates
    // DynSkipIdx and DynDim in FwdBwd.
    const std::string rec_src = R"(
      data { int N; int T; matrix[N, T] Y; }
      parameters { real alpha; real rho; real sigma; real fk; }
      model {
        int nr = 0;
        while (nr < N && fk > -1e9) nr += 1;
        real lp = 0.0;
        if (nr > 0) {
          matrix[nr, T] F;
          matrix[nr, T] Ys;
          for (r in 1:nr) {
            for (t in 1:T) Ys[r, t] = Y[r, t];
          }
          for (r in 1:nr) {
            F[r, 1] = alpha;
            for (t in 2:T) {
              F[r, t] = alpha + rho * (Ys[r, t - 1] - F[r, t - 1]);
            }
          }
          for (t in 1:T) {
            matrix[nr, 1] fm = block(F, 1, t, nr, 1);
            vector[nr] fv = to_vector(fm);
            vector[nr] yv = col(Ys, t);
            for (r in 1:nr) {
              real d = yv[r] - fv[r];
              lp += -0.5 * square(d / exp(sigma));
            }
          }
        }
        target += lp;
      }
    )";
    const std::string rec_data =
        R"({"N": 5, "T": 4, "Y": [[0.2, -0.3, 0.5, 0.1], [-0.4, 0.6, -0.2, 0.8], [0.1, 0.2, 0.3, 0.4], [-0.5, -0.1, 0.2, -0.3], [0.7, -0.6, 0.4, -0.2]]})";
    check_eval("dyn_2d_recurrence_ma1", rec_src, rec_data,
               {0.3, 0.45, -0.2, 0.0}, [](const Eval& e) {
                 expect_true("dyn_2d_recurrence_ma1 finite",
                             std::isfinite(e.lp));
               });
    {
      const CompiledModel cm =
          compile_source("dyn_2d_recurrence_ir_check", rec_src, rec_data);
      const auto& prog = *cm.program.program;
      const ir::Module& m = *prog.module;
      const ir::Function& fn = m.functions[prog.ad.fwdbwd_fn];
      int n_skip = 0, n_dyndim = 0;
      auto count_rec = [&](auto&& self, ir::RegionId rid) -> void {
        for (ir::OpId oi : m.region(rid).ops) {
          const ir::Op& op = m.op(oi);
          if (op.kind == ir::OpKind::DynDim) ++n_dyndim;
          if (op.kind == ir::OpKind::AdjAccum &&
              static_cast<ir::AdjMode>(op.sub) == ir::AdjMode::DynSkipIdx)
            ++n_skip;
          for (int k = 0; k < op.n_regions; ++k) self(self, op.region_id(k));
        }
      };
      count_rec(count_rec, fn.body);
      expect_true("dyn_2d_recurrence zero DynSkipIdx", n_skip == 0);
      expect_true("dyn_2d_recurrence zero DynDim", n_dyndim == 0);
    }

    // 21f. Negative bounds-folding guard: r + 1 inside for (r in 1:nr) must
    // still throw out of range.
    check_throws("dyn_2d_loop_oob_not_folded", R"(
      data { int N; int T; }
      parameters { real a; real fk; }
      model {
        int nr = 0;
        while (nr < N && fk > -1e9) nr += 1;
        matrix[nr, T] M = rep_matrix(a, nr, T);
        real s = 0.0;
        for (r in 1:nr) s += M[r + 1, 1];
        target += s;
      }
    )",
                 R"({"N": 3, "T": 2})", {0.5, 0.0});

    // 21g. Multi-carry dynamic swap loop: exercises JIT copy_values_parallel
    // with both fast path and home-mismatch fallback.
    check_eval("dyn_2d_multi_carry_swap", R"(
      data { int N; }
      parameters { real a; real b; real fk; }
      model {
        int n = 0;
        while (n < N && fk > -1e9) n += 1;
        matrix[n, 2] A = rep_matrix(a, n, 2);
        matrix[n, 2] B = rep_matrix(b, n, 2);
        for (k in 1:3) {
          matrix[n, 2] tmp = A;
          A = B;
          B = tmp;
          for (i in 1:n) A[i, 1] = A[i, 1] + 0.5 * B[i, 2];
        }
        target += sum(col(A, 1)) + 2.0 * sum(col(B, 2));
      }
    )",
               R"({"N": 4})", {0.7, -0.3, 0.0}, [](const Eval& e) {
                 expect_true("dyn_2d_multi_carry_swap finite",
                             std::isfinite(e.lp));
               });
  });
}

}  // namespace

int main() {
  const char* only = std::getenv("BOUNDED_ONLY");
  const char* skip = std::getenv("BOUNDED_SKIP");
  const char* req_full = std::getenv("STANLI_REQUIRE_FULL_ACCEPTANCE");
  if (req_full && req_full[0] == '1' &&
      ((only && only[0]) || (skip && skip[0]))) {
    std::fprintf(stderr,
                 "FAIL: STANLI_REQUIRE_FULL_ACCEPTANCE=1 forbids "
                 "BOUNDED_ONLY/BOUNDED_SKIP\n");
    return 2;
  }
  if ((only && only[0]) || (skip && skip[0])) {
    std::printf("[FILTERED RUN] BOUNDED_ONLY='%s' BOUNDED_SKIP='%s'\n",
                only ? only : "", skip ? skip : "");
  }
  auto run_sec = [&](const char* name, void (*fn)()) {
    if (only && only[0] && std::string(name).find(only) == std::string::npos &&
        std::string("opt2__").find(only) == std::string::npos)
      return;
    if (skip && skip[0] && std::string(name).find(skip) != std::string::npos)
      return;
    fn();
  };
  if (!(only && std::string(only).find("opt2__") == 0)) {
    run_sec("decls", test_bounded_decls_and_bounds);
    run_sec("nan_pad", test_bounded_nan_padding_and_ops);
    run_sec("runtime_err", test_bounded_runtime_errors);
    run_sec("linalg", test_bounded_linalg_and_mvn);
    run_sec("r1", test_bounded_r1_regressions);
    run_sec("r2", test_bounded_r2_regressions);
    run_sec("r3", test_bounded_r3_regressions);
    run_sec("rep", test_bounded_rep_and_fill_constructors);
    run_sec("to_static", test_bounded_to_static_whole_assign);
  }
  test_option2_acceptance();
  std::printf("test_bounded_containers: %d cases\n", g_cases);
  return finish("test_bounded_containers");
}
