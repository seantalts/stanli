#!/usr/bin/env python3
"""End-to-end test suite for tools/stdlib_emit/core_cpp_printer.py and
runtime/kernels/stdlib_core_emit.hpp.

Usage:
    python3 tools/stdlib_emit/test_core_cpp_printer.py BUILD_DIR

Tests:
  1. Negative IR validation (non-Core Reduce/Copy and unknown ops rejected).
  2. Real looped For(1, N) / kForBlock StanLIR-Core Joint FwdBwd lowering via
     `execution_manifest --program --messages` for:
       normal, gamma, beta, student_t, bernoulli_logit, exponential,
       plus an out-of-support (`any_oos`) density with singular log(y) pullback.
  3. Compiles the printed C++17 with the build compiler and runs parity checks
     against Stan Math across regular + edge (0, -0.0, NaN, +-Inf, competing
     Rejects with exact 1-based index & untouched lp/grad, any_oos skipped
     pullback & preserved prior grad) in BOTH Default and Fast modes.
"""
import json
import os
import pathlib
import subprocess
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))

import core_cpp_printer
import gen_stdlib


def run_negative_ir_tests():
    """Verify non-Core ops (Reduce, Copy), unknown ops, and missing --adj-cells are rejected."""
    for bad_op in ("Reduce", "Copy", "BogusOp"):
        fake_ir = (
            "program log_prob forward_only=0 parallel_blas=0 slots 1\n"
            "function 0 role=7 params %0 results %0\n"
            "  region 0 args\n"
            f"    %1:e0r0l0f0s0 = {bad_op}.0 law=0 flags=0 aux=0 %0\n"
            "    = TargetAdd.0 law=0 flags=1 aux=0 %1\n"
            "pool\n"
        )
        try:
            core_cpp_printer.print_core_cpp(fake_ir, fn_name="bad_fn")
        except ValueError as e:
            assert bad_op in str(e), f"unexpected error for {bad_op}: {e}"
        else:
            raise AssertionError(f"expected ValueError for {bad_op}")

    # P1 #2: missing --adj-cells map on an AD function must raise ValueError.
    missing_cells_ir = (
        "program log_prob forward_only=0 parallel_blas=0 slots 1\n"
        "function 0 role=7 params %0 results %0\n"
        "  region 0 args\n"
        "    %1:e1r0l0f4s0 = Const.0 law=0 flags=0 aux=0\n"
        "    %2:e0r0l0f3s0 = Extract.0 law=0 flags=0 aux=0 %0 %1\n"
        "    = TargetAdd.0 law=0 flags=1 aux=0 %2\n"
        "    = AdjAccum.7 law=0 flags=9 aux=0 %2\n"
        "    %3:e0r0l0f0s0 = AdjRead.0 law=0 flags=0 aux=0 %2\n"
        "    = AdjAccum.2 law=0 flags=1 aux=0 %0 %3 %1\n"
        "pool 0000000000000000\n"
    )
    try:
        core_cpp_printer.print_core_cpp(missing_cells_ir, fn_name="no_cells_fn")
    except ValueError as e:
        assert "adj-cells" in str(e), f"unexpected error for missing adj-cells: {e}"
    else:
        raise AssertionError("expected ValueError when --adj-cells is omitted on AD function")

    # P2 #5: vector TargetAdd outside a kForChunkReduce loop must fold in element order.
    vec_target_ir = (
        "program log_prob forward_only=0 parallel_blas=0 slots 65\n"
        "function 0 role=7 params %0 results %0\n"
        "adj_cells n=1 0:0\n"
        "  region 0 args\n"
        "    = TargetAdd.0 law=0 flags=33 aux=0 %0\n"
        "pool\n"
    )
    vec_cpp = core_cpp_printer.print_core_cpp(vec_target_ir, fn_name="vec_target_fn")
    assert "add_target_block" not in vec_cpp, f"unexpected chunking for vector TargetAdd:\n{vec_cpp}"
    assert "ctx.add_target(params[_i], true);" in vec_cpp, f"expected element-order TargetAdd:\n{vec_cpp}"

    print("[PASS] negative IR tests (Reduce, Copy, BogusOp, missing --adj-cells, vec TargetAdd order)")


def lower_stan(tool, manifest, work, name, stan_src, data_dict):
    stan = work / f"{name}.stan"
    sexp = work / f"{name}.sexp"
    dj = work / f"{name}.json"
    stan.write_text(stan_src)
    dj.write_text(json.dumps(data_dict))
    subprocess.run(
        [str(tool), "--vectorize-loops", "off", "--output", str(sexp), str(stan)],
        check=True)
    res = subprocess.run(
        [str(manifest), str(sexp), str(dj), "--program", "--messages",
         "--cse-regroup", "--adj-cells"],
        check=True, capture_output=True, text=True)
    return res.stdout


def load_funcs(stem):
    txt = (REPO / "runtime" / "stdlib" / f"{stem}.stan").read_text()
    return txt[txt.index("functions {"):]


def build_models(tool, manifest, work, n_elems=65):
    """Lower all 6 stdlib families + oos_density into StanLIR-Core C++."""
    emitted = []

    # 1. normal(y[N], mu[N], sigma) — mixed vector + scalar
    normal_stan = load_funcs("normal") + """
data { int<lower=1> N; }
parameters { vector[N] y; vector[N] mu; real sigma; }
model {
  for (n in 1:N) normal_check1(y[n], n);
  for (n in 1:N) normal_check2(mu[n], n);
  normal_check3(sigma, 0);
  for (n in 1:N) target += normal_t1() + normal_t2(sigma) + normal_t3(y[n], mu[n], sigma);
}
"""
    ir_txt = lower_stan(tool, manifest, work, "normal", normal_stan, {"N": n_elems})
    emitted.append(core_cpp_printer.print_core_cpp(ir_txt, fn_name="core_normal"))

    # 2. gamma(y[N], alpha[N], beta_p) — kForBlock + lgamma + comp_cell
    gamma_stan = load_funcs("gamma") + """
data { int<lower=1> N; }
parameters { vector[N] y; vector[N] alpha; real beta_p; }
model {
  for (n in 1:N) gamma_check1(y[n], n);
  for (n in 1:N) gamma_check2(alpha[n], n);
  gamma_check3(beta_p, 0);
  for (n in 1:N)
    target += gamma_t1(alpha[n]) + gamma_t2(alpha[n], beta_p)
            + gamma_t3(y[n], alpha[n]) + gamma_t4(y[n], beta_p);
}
"""
    ir_txt = lower_stan(tool, manifest, work, "gamma", gamma_stan, {"N": n_elems})
    emitted.append(core_cpp_printer.print_core_cpp(ir_txt, fn_name="core_gamma"))

    # 3. beta(y[N], alpha[N], beta_p) — kForBlock without kForChunkReduce
    beta_stan = load_funcs("beta") + """
data { int<lower=1> N; }
parameters { vector[N] y; vector[N] alpha; real beta_p; }
model {
  for (n in 1:N) beta_check1(alpha[n], n);
  beta_check2(beta_p, 0);
  for (n in 1:N) beta_check3(y[n], n);
  for (n in 1:N)
    target += beta_t1(alpha[n]) + beta_t2(beta_p) + beta_t3(y[n], alpha[n])
            + beta_t4(y[n], beta_p) + beta_t5(alpha[n], beta_p);
}
"""
    ir_txt = lower_stan(tool, manifest, work, "beta", beta_stan, {"N": n_elems})
    beta_cpp = core_cpp_printer.print_core_cpp(ir_txt, fn_name="core_beta")
    # P2 #5: beta's kForBlock loop lacks kForChunkReduce, so it must flush in trip order.
    assert "chunk_reduce_64_plain" not in beta_cpp and "add_target_block" not in beta_cpp, (
        "beta without kForChunkReduce must not emit 64-lane chunk reduction")
    emitted.append(beta_cpp)

    # 4. student_t(y[N], nu, mu[N], sigma) — sqrt + log1p + lgamma
    st_stan = load_funcs("student_t") + """
data { int<lower=1> N; }
parameters { vector[N] y; real nu; vector[N] mu; real sigma; }
model {
  for (n in 1:N) student_t_check1(y[n], n);
  student_t_check2(nu, 0);
  for (n in 1:N) student_t_check3(mu[n], n);
  student_t_check4(sigma, 0);
  for (n in 1:N)
    target += student_t_t1(y[n], nu, mu[n], sigma) + student_t_t2()
            + student_t_t3(nu) + student_t_t4(sigma);
}
"""
    ir_txt = lower_stan(tool, manifest, work, "student_t", st_stan, {"N": n_elems})
    emitted.append(core_cpp_printer.print_core_cpp(ir_txt, fn_name="core_student_t"))

    # 5. bernoulli_logit(y[N], alpha[N]) — Select + exp + log1p + SelectRoute
    bl_y = [i % 2 for i in range(n_elems)]
    bl_stan = load_funcs("bernoulli_logit") + """
data { int<lower=1> N; array[N] int y; }
parameters { vector[N] alpha; }
model {
  for (n in 1:N) bernoulli_logit_check1(y[n], n);
  for (n in 1:N) bernoulli_logit_check2(alpha[n], n);
  for (n in 1:N) target += bernoulli_logit_t1(y[n], alpha[n]);
}
"""
    ir_txt = lower_stan(tool, manifest, work, "bernoulli_logit", bl_stan,
                        {"N": n_elems, "y": bl_y})
    emitted.append(core_cpp_printer.print_core_cpp(ir_txt, fn_name="core_bernoulli_logit"))

    # 6. exponential(y[N], beta_p) — log + N*inv hoist + kForBlock
    exp_stan = load_funcs("exponential") + """
data { int<lower=1> N; }
parameters { vector[N] y; real beta_p; }
model {
  for (n in 1:N) exponential_check1(y[n], n);
  exponential_check2(beta_p, 0);
  for (n in 1:N) target += exponential_t1(beta_p) + exponential_t2(y[n], beta_p);
}
"""
    ir_txt = lower_stan(tool, manifest, work, "exponential", exp_stan, {"N": n_elems})
    emitted.append(core_cpp_printer.print_core_cpp(ir_txt, fn_name="core_exponential"))

    # 7. Out-of-support (any_oos) density: skips pullback of singular log(y) when any y[n] <= 0.
    oos_stan = """
data { int<lower=1> N; }
parameters { vector[N] y; real rate; }
model {
  real oos = 0.0;
  for (n in 1:N) {
    if (y[n] <= 0.0) oos = 1.0;
  }
  if (oos != 0.0) {
    target += negative_infinity();
  } else {
    for (n in 1:N) {
      target += log(rate) + log(y[n]) - rate * y[n];
    }
  }
}
"""
    ir_txt = lower_stan(tool, manifest, work, "oos_density", oos_stan, {"N": n_elems})
    emitted.append(core_cpp_printer.print_core_cpp(ir_txt, fn_name="core_oos_density"))

    # 8. P2 #4: 1-element bernoulli_logit (rank=1, size=1) — must emit array, not scalar.
    bl1_ir = lower_stan(tool, manifest, work, "bernoulli_logit_1", bl_stan,
                        {"N": 1, "y": [1]})
    emitted.append(core_cpp_printer.print_core_cpp(bl1_ir, fn_name="core_bernoulli_logit_1"))

    # 9. P1 #1 / P1 #3 / P2 #6: gen_stdlib.py --core-printer end-to-end on
    #    uniform (with support predicate), gamma (65 elems), poisson
    #    (OP_SPECIAL_ELEMENTWISE multiply_log), and binomial (N/n arg names).
    table = gen_stdlib.read_table(manifest)
    env = (tool, manifest, work)
    for stem, n_e, idata, fname in (
        ("uniform", 4, None, "core_hook_uniform"),
        ("gamma", n_elems, None, "core_hook_gamma"),
        ("poisson", n_elems, {"y": [(i % 5) for i in range(n_elems)]}, "core_hook_poisson"),
        ("binomial", n_elems,
         {"n": [i % 4 for i in range(n_elems)], "N": [4 + (i % 3) for i in range(n_elems)]},
         "core_hook_binomial"),
    ):
        fam = gen_stdlib.parse_source(REPO / "runtime" / "stdlib" / f"{stem}.stan", table)
        cpp = gen_stdlib.emit_family_core(fam, env, n_elems=n_e, int_data=idata, fn_name=fname)
        if stem == "poisson":
            assert "ir::special_value" in cpp and "ir::special_pullback" in cpp, (
                "expected OP_SPECIAL_ELEMENTWISE special_value/special_pullback in poisson")
        emitted.append(cpp)

    return "\n".join(emitted)


CPP_HARNESS = r"""
#include <stan/math.hpp>
#include "runtime/kernels/stdlib_core_emit.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

GENERATED_KERNELS_HERE

namespace {

int g_fail = 0;

bool near(double a, double b, double rtol = 1e-11, double atol = 1e-12) {
  if (a == b) return true;
  if (std::isnan(a) && std::isnan(b)) return true;
  if (std::isinf(a) || std::isinf(b)) return false;
  return std::fabs(a - b) <= std::max(atol, rtol * std::max(std::fabs(a), std::fabs(b)));
}

void check(bool ok, const char* msg) {
  if (!ok) {
    ++g_fail;
    std::fprintf(stderr, "FAIL: %s\n", msg);
  }
}

void check_pair(const char* name, double lp, const std::vector<double>& grad,
                double ref_lp, const std::vector<double>& ref_grad) {
  if (!near(lp, ref_lp)) {
    ++g_fail;
    std::fprintf(stderr, "FAIL %s lp: got %.17g ref %.17g\n", name, lp, ref_lp);
  }
  for (size_t i = 0; i < grad.size(); ++i) {
    if (!near(grad[i], ref_grad[i])) {
      ++g_fail;
      std::fprintf(stderr, "FAIL %s grad[%zu]: got %.17g ref %.17g\n",
                   name, i, grad[i], ref_grad[i]);
      break;
    }
  }
}

template <typename Fn>
std::pair<double, std::vector<double>> stan_math_ad(const std::vector<double>& x, Fn fn) {
  stan::math::nested_rev_autodiff nested;
  std::vector<stan::math::var> v(x.begin(), x.end());
  stan::math::var lp = fn(v);
  lp.grad();
  std::vector<double> g(x.size());
  for (size_t i = 0; i < x.size(); ++i) g[i] = v[i].adj();
  return {lp.val(), g};
}

}  // namespace

int main() {
  constexpr int N = 65;

  // --- Runtime helper tests: CompensatedSum, block_*, JIT gating ---
  {
    using namespace stanli::stdlib_core;
    static_assert(kB == 64, "kB must be 64");
    STANLI_CORE_IF_NO_JIT(constexpr int no_jit_check = 1; (void)no_jit_check;)
    double buf_pos[64], buf_small[64], buf_neg[64];
    for (int i = 0; i < 64; ++i) {
      buf_pos[i] = 1e14;
      buf_small[i] = 0.25;
      buf_neg[i] = -1e14;
    }
    CompensatedSum cs_def, cs_fast;
    cs_def.add_chunk_64(buf_pos, false);
    cs_def.add_chunk_64(buf_small, false);
    cs_def.add_chunk_64(buf_neg, false);
    cs_fast.add_chunk_64(buf_pos, true);
    cs_fast.add_chunk_64(buf_small, true);
    cs_fast.add_chunk_64(buf_neg, true);
    check(near(cs_def.value(), 16.0, 1e-12), "CompensatedSum Default finite");
    check(std::isfinite(cs_fast.value()), "CompensatedSum Fast finite");

    // Cold !isfinite replay in Default mode (Inf + finite -> Inf, not NaN).
    double buf[64];
    for (int i = 0; i < 64; ++i) buf[i] = 1.0;
    buf[7] = std::numeric_limits<double>::infinity();
    CompensatedSum cs_inf;
    cs_inf.add_chunk_64(buf, false);
    check(std::isinf(cs_inf.value()) && cs_inf.value() > 0, "CompensatedSum cold Inf replay");

    // NaN propagation.
    buf[3] = std::numeric_limits<double>::quiet_NaN();
    CompensatedSum cs_nan;
    cs_nan.add_chunk_64(buf, false);
    check(std::isnan(cs_nan.value()), "CompensatedSum cold NaN replay");

    // block_* transcendental parity.
    double in_pos[8] = {0.1, 0.5, 1.0, 2.3, 4.5, 0.01, 10.0, 0.99};
    double in_unit[8] = {0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, -0.5};
    double out[8];
    block_log(in_pos, out, 8);
    for (int i = 0; i < 8; ++i) check(near(out[i], std::log(in_pos[i])), "block_log");
    block_exp(in_unit, out, 8);
    for (int i = 0; i < 8; ++i) check(near(out[i], std::exp(in_unit[i])), "block_exp");
    block_log1p_unchecked(in_unit, out, 8);
    for (int i = 0; i < 8; ++i) check(near(out[i], std::log1p(in_unit[i])), "block_log1p_unchecked");
    block_log1m_unchecked(in_unit, out, 8);
    for (int i = 0; i < 8; ++i) check(near(out[i], std::log1p(-in_unit[i])), "block_log1m_unchecked");
    block_lgamma(in_pos, out, 8);
    for (int i = 0; i < 8; ++i) check(near(out[i], stan::math::lgamma(in_pos[i])), "block_lgamma");
    block_digamma(in_pos, out, 8);
    for (int i = 0; i < 8; ++i) check(near(out[i], stan::math::digamma(in_pos[i])), "block_digamma");
    block_erfc(in_unit, out, 8);
    for (int i = 0; i < 8; ++i) check(near(out[i], std::erfc(in_unit[i])), "block_erfc");
    block_log1p_exp(in_unit, out, 8);
    for (int i = 0; i < 8; ++i) check(near(out[i], stan::math::log1p_exp(in_unit[i])), "block_log1p_exp");
    block_inv_logit(in_unit, out, 8);
    for (int i = 0; i < 8; ++i) check(near(out[i], stan::math::inv_logit(in_unit[i])), "block_inv_logit");
  }

  for (bool fast_mode : {false, true}) {
    const char* mode = fast_mode ? "Fast" : "Default";

    // 1. normal(y[N], mu[N], sigma) — regular + edge (-0.0, 0.0)
    {
      std::vector<double> x(2 * N + 1);
      for (int i = 0; i < N; ++i) {
        x[i] = (i == 0) ? 0.0 : (i == 1 ? -0.0 : -1.5 + 0.07 * i);
        x[N + i] = (i == 0) ? -0.0 : 0.25 * std::sin(0.3 * i);
      }
      x[2 * N] = 1.75;
      auto [ref_lp, ref_g] = stan_math_ad(x, [&](const auto& v) {
        Eigen::Matrix<stan::math::var, -1, 1> y(N), mu(N);
        for (int i = 0; i < N; ++i) { y[i] = v[i]; mu[i] = v[N + i]; }
        return stan::math::normal_lpdf(y, mu, v[2 * N]);
      });
      double lp = 0.0;
      std::vector<double> g(x.size(), 0.0);
      core_normal(x.data(), &lp, g.data(), fast_mode);
      check_pair(fast_mode ? "normal(Fast)" : "normal(Default)", lp, g, ref_lp, ref_g);

      // Competing Rejects: y[3] = NaN AND sigma = -1.0 -> must throw Random variable[4] (1-based)
      // and leave lp/grad untouched!
      auto x_bad = x;
      x_bad[3] = std::numeric_limits<double>::quiet_NaN();
      x_bad[2 * N] = -1.0;
      double lp_sent = 42.5;
      std::vector<double> g_sent(x.size(), 7.25);
      std::string err;
      try {
        core_normal(x_bad.data(), &lp_sent, g_sent.data(), fast_mode);
      } catch (const std::exception& e) {
        err = e.what();
      }
      check(err.find("Random variable[4]") != std::string::npos,
            "normal competing reject exact 1-based index");
      check(lp_sent == 42.5 && g_sent[0] == 7.25 && g_sent[2 * N] == 7.25,
            "normal reject leaves lp and grad untouched");
    }

    // 2. gamma(y[N], alpha[N], beta_p)
    {
      std::vector<double> x(2 * N + 1);
      for (int i = 0; i < N; ++i) {
        x[i] = 0.2 + 0.09 * i;
        x[N + i] = 0.8 + 0.05 * i;
      }
      x[2 * N] = 1.4;
      auto [ref_lp, ref_g] = stan_math_ad(x, [&](const auto& v) {
        Eigen::Matrix<stan::math::var, -1, 1> y(N), a(N);
        for (int i = 0; i < N; ++i) { y[i] = v[i]; a[i] = v[N + i]; }
        return stan::math::gamma_lpdf(y, a, v[2 * N]);
      });
      double lp = 0.0;
      std::vector<double> g(x.size(), 0.0);
      core_gamma(x.data(), &lp, g.data(), fast_mode);
      check_pair(fast_mode ? "gamma(Fast)" : "gamma(Default)", lp, g, ref_lp, ref_g);
    }

    // 3. beta(y[N], alpha[N], beta_p) + competing Rejects (alpha[2] = -1 AND y[0] = 2)
    {
      std::vector<double> x(2 * N + 1);
      for (int i = 0; i < N; ++i) {
        x[i] = 0.05 + 0.9 * (double)i / (double)N;
        x[N + i] = 0.7 + 0.04 * i;
      }
      x[2 * N] = 2.3;
      auto [ref_lp, ref_g] = stan_math_ad(x, [&](const auto& v) {
        Eigen::Matrix<stan::math::var, -1, 1> y(N), a(N);
        for (int i = 0; i < N; ++i) { y[i] = v[i]; a[i] = v[N + i]; }
        return stan::math::beta_lpdf(y, a, v[2 * N]);
      });
      double lp = 0.0;
      std::vector<double> g(x.size(), 0.0);
      core_beta(x.data(), &lp, g.data(), fast_mode);
      check_pair(fast_mode ? "beta(Fast)" : "beta(Default)", lp, g, ref_lp, ref_g);

      auto x_bad = x;
      x_bad[0] = 2.0;          // y[1] out of [0,1] (check3)
      x_bad[N + 1] = -0.5;     // alpha[2] <= 0 (check1 — runs BEFORE check3!)
      double lp_sent = -11.25;
      std::vector<double> g_sent(x.size(), 3.5);
      std::string err;
      try {
        core_beta(x_bad.data(), &lp_sent, g_sent.data(), fast_mode);
      } catch (const std::exception& e) {
        err = e.what();
      }
      check(err.find("First shape parameter[2]") != std::string::npos,
            "beta competing reject exact Stan arg-order 1-based index");
      check(lp_sent == -11.25 && g_sent[0] == 3.5,
            "beta reject leaves lp and grad untouched");
    }

    // 4. student_t(y[N], nu, mu[N], sigma)
    {
      std::vector<double> x(2 * N + 2);
      for (int i = 0; i < N; ++i) {
        x[i] = -2.0 + 0.08 * i;
        x[N + 1 + i] = 0.3 * std::cos(0.2 * i);
      }
      x[N] = 4.5;         // nu
      x[2 * N + 1] = 1.2; // sigma
      auto [ref_lp, ref_g] = stan_math_ad(x, [&](const auto& v) {
        Eigen::Matrix<stan::math::var, -1, 1> y(N), mu(N);
        for (int i = 0; i < N; ++i) { y[i] = v[i]; mu[i] = v[N + 1 + i]; }
        return stan::math::student_t_lpdf(y, v[N], mu, v[2 * N + 1]);
      });
      double lp = 0.0;
      std::vector<double> g(x.size(), 0.0);
      core_student_t(x.data(), &lp, g.data(), fast_mode);
      check_pair(fast_mode ? "student_t(Fast)" : "student_t(Default)", lp, g, ref_lp, ref_g);
    }

    // 5. bernoulli_logit(y[N], alpha[N]) — includes 0.0, -0.0, +Inf, -Inf
    {
      std::vector<int> y(N);
      std::vector<double> x(N);
      for (int i = 0; i < N; ++i) {
        y[i] = i % 2;
        if (i == 0) x[i] = 0.0;
        else if (i == 1) x[i] = -0.0;
        else if (i == 2) x[i] = -std::numeric_limits<double>::infinity();
        else if (i == 3) x[i] = std::numeric_limits<double>::infinity();
        else x[i] = -3.0 + 0.1 * i;
      }
      auto [ref_lp, ref_g] = stan_math_ad(x, [&](const auto& v) {
        Eigen::Matrix<stan::math::var, -1, 1> a(N);
        for (int i = 0; i < N; ++i) a[i] = v[i];
        return stan::math::bernoulli_logit_lpmf(y, a);
      });
      double lp = 0.0;
      std::vector<double> g(x.size(), 0.0);
      core_bernoulli_logit(x.data(), &lp, g.data(), fast_mode);
      check_pair(fast_mode ? "bernoulli_logit(Fast)" : "bernoulli_logit(Default)",
                 lp, g, ref_lp, ref_g);
    }

    // 6. exponential(y[N], beta_p) — includes y[0] = 0.0, y[1] = -0.0
    {
      std::vector<double> x(N + 1);
      for (int i = 0; i < N; ++i)
        x[i] = (i == 0) ? 0.0 : (i == 1 ? -0.0 : 0.15 * i);
      x[N] = 2.25;
      auto [ref_lp, ref_g] = stan_math_ad(x, [&](const auto& v) {
        Eigen::Matrix<stan::math::var, -1, 1> y(N);
        for (int i = 0; i < N; ++i) y[i] = v[i];
        return stan::math::exponential_lpdf(y, v[N]);
      });
      double lp = 0.0;
      std::vector<double> g(x.size(), 0.0);
      core_exponential(x.data(), &lp, g.data(), fast_mode);
      check_pair(fast_mode ? "exponential(Fast)" : "exponential(Default)",
                 lp, g, ref_lp, ref_g);
    }

    // 7. any_oos: y[5] = 0.0 triggers -inf support, skips singular log(0) pullback,
    //    and preserves caller's prior gradient!
    {
      std::vector<double> x(N + 1, 1.5);
      x[5] = 0.0;   // singular log(0) if pullback were wrongly run!
      x[N] = 2.0;
      double lp = 12.5;
      std::vector<double> g(N + 1, 3.25);
      core_oos_density(x.data(), &lp, g.data(), fast_mode);
      check(std::isinf(lp) && lp < 0.0, "any_oos sets lp = -inf");
      bool preserved = true;
      for (double gi : g) preserved &= (gi == 3.25);
      check(preserved, "any_oos skips discarded pullback and preserves prior grad");
    }

    // 8. P2 #4: 1-element bernoulli_logit (rank=1, size=1)
    {
      std::vector<int> y = {1};
      std::vector<double> x = {0.75};
      auto [ref_lp, ref_g] = stan_math_ad(x, [&](const auto& v) {
        Eigen::Matrix<stan::math::var, -1, 1> a(1);
        a[0] = v[0];
        return stan::math::bernoulli_logit_lpmf(y, a);
      });
      double lp = 0.0;
      std::vector<double> g(1, 0.0);
      core_bernoulli_logit_1(x.data(), &lp, g.data(), fast_mode);
      check_pair(fast_mode ? "bernoulli_logit_1(Fast)" : "bernoulli_logit_1(Default)",
                 lp, g, ref_lp, ref_g);
    }

    // 9. P1 #3: gen_stdlib --core-printer on uniform (in-support + out-of-support with prior)
    {
      constexpr int U = 4;
      // In-support: y in (alpha, beta)
      std::vector<double> x(3 * U);
      for (int i = 0; i < U; ++i) {
        x[i] = 0.25 + 0.1 * i;           // y
        x[U + i] = 0.0;                  // alpha
        x[2 * U + i] = 1.0 + 0.5 * i;    // beta
      }
      auto [ref_lp, ref_g] = stan_math_ad(x, [&](const auto& v) {
        Eigen::Matrix<stan::math::var, -1, 1> y(U), a(U), b(U);
        for (int i = 0; i < U; ++i) { y[i] = v[i]; a[i] = v[U + i]; b[i] = v[2 * U + i]; }
        return stan::math::uniform_lpdf(y, a, b);
      });
      double lp = 0.0;
      std::vector<double> g(3 * U, 0.0);
      core_hook_uniform(x.data(), &lp, g.data(), fast_mode);
      check_pair(fast_mode ? "hook_uniform_in(Fast)" : "hook_uniform_in(Default)",
                 lp, g, ref_lp, ref_g);

      // Out-of-support: y[0] = 2.0, alpha[0] = 0.0, beta[0] = 1.0 with active prior!
      auto x_oos = x;
      x_oos[0] = 2.0;
      x_oos[U] = 0.0;
      x_oos[2 * U] = 1.0;
      double lp_prior = 9.5;
      std::vector<double> g_prior(3 * U, 2.75);
      core_hook_uniform(x_oos.data(), &lp_prior, g_prior.data(), fast_mode);
      check(std::isinf(lp_prior) && lp_prior < 0.0,
            "hook_uniform out-of-support sets lp = -inf");
      bool preserved = true;
      for (double gi : g_prior) preserved &= (gi == 2.75);
      check(preserved, "hook_uniform out-of-support preserves prior grad");
    }

    // 10. P1 #1: gen_stdlib --core-printer on gamma (65 elems, all vector params)
    {
      std::vector<double> x(3 * N);
      for (int i = 0; i < N; ++i) {
        x[i] = 0.25 + 0.08 * i;
        x[N + i] = 0.7 + 0.04 * i;
        x[2 * N + i] = 1.1 + 0.03 * i;
      }
      auto [ref_lp, ref_g] = stan_math_ad(x, [&](const auto& v) {
        Eigen::Matrix<stan::math::var, -1, 1> y(N), a(N), b(N);
        for (int i = 0; i < N; ++i) { y[i] = v[i]; a[i] = v[N + i]; b[i] = v[2 * N + i]; }
        return stan::math::gamma_lpdf(y, a, b);
      });
      double lp = 0.0;
      std::vector<double> g(3 * N, 0.0);
      core_hook_gamma(x.data(), &lp, g.data(), fast_mode);
      check_pair(fast_mode ? "hook_gamma(Fast)" : "hook_gamma(Default)",
                 lp, g, ref_lp, ref_g);
    }

    // 11. P1 #1: gen_stdlib --core-printer on poisson (OP_SPECIAL_ELEMENTWISE multiply_log)
    {
      std::vector<int> y(N);
      std::vector<double> x(N);
      for (int i = 0; i < N; ++i) {
        y[i] = i % 5;
        x[i] = 0.5 + 0.07 * i;
      }
      auto [ref_lp, ref_g] = stan_math_ad(x, [&](const auto& v) {
        Eigen::Matrix<stan::math::var, -1, 1> lam(N);
        for (int i = 0; i < N; ++i) lam[i] = v[i];
        return stan::math::poisson_lpmf(y, lam);
      });
      double lp = 0.0;
      std::vector<double> g(N, 0.0);
      core_hook_poisson(x.data(), &lp, g.data(), fast_mode);
      check_pair(fast_mode ? "hook_poisson(Fast)" : "hook_poisson(Default)",
                 lp, g, ref_lp, ref_g);
    }

    // 12. P2 #6: gen_stdlib --core-printer on binomial (N / n parameter name collision)
    {
      std::vector<int> ns(N), Ns(N);
      std::vector<double> x(N);
      for (int i = 0; i < N; ++i) {
        ns[i] = i % 4;
        Ns[i] = 4 + (i % 3);
        x[i] = 0.1 + 0.8 * (double)i / (double)N;
      }
      auto [ref_lp, ref_g] = stan_math_ad(x, [&](const auto& v) {
        Eigen::Matrix<stan::math::var, -1, 1> th(N);
        for (int i = 0; i < N; ++i) th[i] = v[i];
        return stan::math::binomial_lpmf(ns, Ns, th);
      });
      double lp = 0.0;
      std::vector<double> g(N, 0.0);
      core_hook_binomial(x.data(), &lp, g.data(), fast_mode);
      check_pair(fast_mode ? "hook_binomial(Fast)" : "hook_binomial(Default)",
                 lp, g, ref_lp, ref_g);
    }

    std::printf("[PASS] all 12 models + edge cases in %s mode\n", mode);
  }

  return g_fail ? 1 : 0;
}
"""


def compile_and_run(build_dir, kernels_cpp, work):
    src = work / "test_core_cpp_driver.cpp"
    exe = work / "test_core_cpp_driver"
    src.write_text(CPP_HARNESS.replace("GENERATED_KERNELS_HERE", kernels_cpp))
    cxx = os.environ.get("CXX", "c++")
    inc = [
        REPO,
        REPO / "runtime" / "include",
        REPO / "deps" / "math",
        REPO / "deps" / "stan" / "src",
        REPO / "deps" / "stan" / "lib" / "rapidjson_1.1.0",
        REPO / "deps" / "math" / "lib" / "eigen_5.0.1",
        REPO / "deps" / "math" / "lib" / "boost_1.87.0",
        REPO / "deps" / "math" / "lib" / "sundials_6.1.1" / "include",
        REPO / "deps" / "math" / "lib" / "tbb_2020.3" / "include",
    ]
    cmd = [cxx, "-std=c++17", "-O2", "-ffp-contract=off",
           "-DBOOST_DISABLE_ASSERTS", "-DSTAN_THREADS=1", "-D_REENTRANT"]
    for d in inc:
        cmd.append(f"-I{d}")
    cmd.append(str(src))
    tbb_stub = build_dir / "CMakeFiles" / "stanli_tbb_stub.dir" / "tests" / "tbb_stub.cpp.o"
    if tbb_stub.is_file():
        cmd.append(str(tbb_stub))
    linked = False
    for name in ("libstanli_test_core.dylib", "libstanli_test_core.so",
                 "libstanli.dylib", "libstanli.so"):
        cand = build_dir / name
        if cand.is_file():
            cmd += [f"-Wl,-rpath,{build_dir}", str(cand)]
            linked = True
            break
    if not linked:
        cmd.append(str(build_dir / "libstanli.a"))
        for jit_a in (
            build_dir / "rust" / "stanli_jit" / "release" / "libstanli_jit.a",
            REPO / "rust" / "stanli_jit" / "target" / "release" / "libstanli_jit.a",
        ):
            if jit_a.is_file():
                cmd.append(str(jit_a))
                break
        cmd += ["-lpthread", "-ldl", "-lm"]
    cmd += ["-o", str(exe)]
    subprocess.run(cmd, check=True)
    subprocess.run([str(exe)], check=True)


def main():
    if len(sys.argv) < 2:
        sys.exit("usage: test_core_cpp_printer.py BUILD_DIR")
    build_dir = pathlib.Path(sys.argv[1]).resolve()
    manifest = build_dir / "execution_manifest"
    if not manifest.is_file():
        sys.exit(f"missing {manifest}")
    run_negative_ir_tests()
    tool = gen_stdlib.probe_tool()
    with tempfile.TemporaryDirectory() as tmp:
        work = pathlib.Path(tmp)
        kernels_cpp = build_models(tool, manifest, work, n_elems=65)
        compile_and_run(build_dir, kernels_cpp, work)
    print("ALL core_cpp_printer TESTS PASSED!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
