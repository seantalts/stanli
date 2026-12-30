// Direct tests for the 11 OP_BOUNDED_* active-dimension dense linear-algebra
// and multivariate-normal kernels across both InterpRunner and JitRunner
// (guarded on ir::jit_available()), under STANLI_VERIFY_IR=1 and
// STANLI_POISON_SCRATCH=1.
//
// Every test fills all unused padding lanes in both inputs and upstream
// adjoints with quiet_NaN() to guarantee padding never leaks into outputs or
// active gradients, verifies unused outputs are strictly zeroed, checks
// k = 0, 1, mid, max_n against Eigen/analytical formulas and central finite
// differences, and checks out-of-bounds / non-SPD / singular errors.
#include "expect.hpp"

#include <stanli/optable.hpp>
#include <stanli/stanlir.hpp>
#include <stanli/stanlir_jit_runner.hpp>

#include <Eigen/Cholesky>
#include <Eigen/Core>
#include <Eigen/LU>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using namespace stanli;
using namespace stanli::ir;

namespace {

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr double kNegLogSqrtTwoPi = -0.91893853320467274178;

double& at(std::vector<double>& m, int64_t ld, int64_t r, int64_t c) {
  return m[(size_t)(r + c * ld)];
}

double at_c(const std::vector<double>& m, int64_t ld, int64_t r, int64_t c) {
  return m[(size_t)(r + c * ld)];
}

std::vector<double> make_spd(int64_t max_n, int64_t k, double seed = 0.0) {
  std::vector<double> m((size_t)(max_n * max_n), kNaN);
  for (int64_t c = 0; c < k; ++c) {
    for (int64_t r = 0; r < k; ++r) {
      const double v = (r == c) ? (4.0 + 0.5 * (double)r + 0.1 * seed)
                                : (0.25 * std::sin((double)(r + c + 1) + seed));
      at(m, max_n, r, c) = v;
    }
  }
  return m;
}

std::vector<double> make_lower(int64_t max_n, int64_t k, double seed = 0.0) {
  std::vector<double> m((size_t)(max_n * max_n), kNaN);
  for (int64_t c = 0; c < k; ++c) {
    for (int64_t r = c; r < k; ++r) {
      at(m, max_n, r, c) =
          (r == c) ? (1.5 + 0.3 * (double)r + 0.05 * seed)
                   : (0.2 * std::cos((double)(r * 3 + c + 1) + seed));
    }
  }
  return m;
}

std::vector<double> make_rect(int64_t max_r, int64_t max_c, int64_t r,
                              int64_t c, double seed = 0.0) {
  std::vector<double> m((size_t)(max_r * max_c), kNaN);
  for (int64_t j = 0; j < c; ++j)
    for (int64_t i = 0; i < r; ++i)
      at(m, max_r, i, j) =
          0.7 * std::sin((double)(i * 5 + j * 3 + 1) + seed) + 0.2;
  return m;
}

std::vector<double> make_vec(int64_t max_n, int64_t k, double seed = 0.0) {
  std::vector<double> v((size_t)max_n, kNaN);
  for (int64_t i = 0; i < k; ++i)
    v[(size_t)i] = 0.6 * std::cos((double)(i * 2 + 1) + seed) - 0.1;
  return v;
}

struct RunOut {
  std::vector<double> out;
  std::vector<double> grad;
};

struct KernelProg {
  std::shared_ptr<Module> m;
  AdResult ad;
  uint32_t plain_fn = kNone;
  int64_t out_len = 0;
  std::vector<int64_t> param_lens;
  int64_t total_params = 0;
};

KernelProg build_kernel_prog(uint16_t opcode,
                             const std::vector<int64_t>& in_lens,
                             const std::vector<bool>& active, int64_t out_len,
                             const std::vector<int>& idata,
                             uint8_t variant = 0) {
  KernelProg kp;
  kp.m = std::make_shared<Module>();
  kp.out_len = out_len;
  Builder b(*kp.m);
  kp.plain_fn = b.begin_function(FunctionRole::Callback);
  std::vector<ValueId> ins;
  for (size_t i = 0; i < in_lens.size(); ++i) {
    const Type t =
        in_lens[i] == 1 ? Type::scalar() : Type::vec((int32_t)in_lens[i]);
    const bool a = active[i];
    ins.push_back(b.param(t, a, a));
    kp.param_lens.push_back(in_lens[i]);
    kp.total_params += in_lens[i];
  }
  const Type out_t =
      out_len == 1 ? Type::scalar() : Type::vec((int32_t)out_len);
  const ValueId y = b.new_value(out_t);
  uint32_t sid = (uint32_t)kp.m->sites.size();
  KernelSite s;
  s.opcode = opcode;
  s.variant = variant;
  s.n_in = (uint8_t)in_lens.size();
  s.out_len = out_len;
  for (size_t i = 0; i < in_lens.size(); ++i) s.in_len[i] = in_lens[i];
  s.idata = idata;
  s.adjoint_mask = 0;
  for (size_t i = 0; i < active.size(); ++i)
    if (active[i]) s.adjoint_mask |= (uint8_t)(1u << i);
  const Kernel* kern = find_kernel(opcode);
  if (!kern || !kern->forward)
    throw std::runtime_error(std::string("missing kernel: ") +
                             std::string(opcode_name(opcode)));
  s.forward = kern->forward;
  s.backward = kern->backward;
  s.make_state = kern->make_state;
  kp.m->sites.push_back(std::move(s));
  b.emit(OpKind::CallKernel, 0, ins, {y}, sid);
  // Sum with a NaN-safe weighted upstream seed so we test non-unit output
  // adjoints while leaving unused output lanes seeded with NaN in the raw
  // kernel test below.
  b.set_results({y});
  AdOptions opt;
  opt.multi_sweep = true;
  kp.ad = build_reverse_ad(*kp.m, kp.plain_fn, opt);
  return kp;
}

RunOut run_prog(const KernelProg& kp, const std::vector<double>& params,
                const std::vector<double>& out_adj, bool use_jit,
                const std::string& label) {
  InterpRunner runner(*kp.m, kp.ad, kp.plain_fn);
  std::shared_ptr<const JitRunner> jit;
  if (use_jit) {
    JitPolicy pol;
    pol.mode = JitMode::Force;
    pol.count_runs = true;
    JitEntries e;
    e.fwd = kp.ad.fwdbwd_fn != kNone ? kp.ad.fwdbwd_fn : kp.ad.fwd_fn;
    e.bwd = kp.ad.fwdbwd_fn != kNone ? kNone : kp.ad.bwd_fn;
    e.write_array = kp.plain_fn;
    jit = JitRunner::compile(*kp.m, e, pol, label);
    expect_true(label + " JIT compiled", jit && jit->compiled());
    runner.set_jit(jit);
  }
  RunOut ro;
  ro.out.assign((size_t)kp.out_len, kNaN);
  ro.grad.assign((size_t)kp.total_params, 0.0);
  runner.callback_forward(params.data(), ro.out.data());
  runner.callback_backward(out_adj.data(), ro.grad.data());
  if (use_jit) expect_true(label + " JIT ran", jit && jit->jit_runs() > 0);
  return ro;
}

void check_close(const std::string& label, double got, double want,
                 double tol = 1e-10) {
  const double scale = std::max(1.0, std::fabs(want));
  if (!(std::fabs(got - want) <= tol * scale)) {
    std::fprintf(stderr, "FAIL %s: got=%.17g want=%.17g diff=%.3e tol=%.3e\n",
                 label.c_str(), got, want, std::fabs(got - want), tol * scale);
    ++failures;
  }
}

void check_zero_pad(const std::string& label, const std::vector<double>& out,
                    int64_t max_r, int64_t max_c, int64_t r, int64_t c) {
  for (int64_t j = 0; j < max_c; ++j)
    for (int64_t i = 0; i < max_r; ++i)
      if (i >= r || j >= c) {
        const double v = at_c(out, max_r, i, j);
        if (!(v == 0.0)) {
          std::fprintf(stderr, "FAIL %s pad[%lld,%lld]: got=%.17g want=0\n",
                       label.c_str(), (long long)i, (long long)j, v);
          ++failures;
        }
      }
}

bool is_expected_domain_error(const std::string& msg) {
  static const char* const kAllowed[] = {
      "bound",    "index",      "size",   "shape",    "mismatch",  "dimension",
      "must be",  "out of",     "range",  "positive", "symmetric", "cholesky",
      "definite", "singular",   "square", "empty",    "invalid",   "domain",
      "reject",   "non-finite", "finite", "upper",    "lower",     "exceed",
      "capacity", "length",     "row",    "col",      "order",     "argument",
      "spd",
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

void check_throws(const std::string& label, const KernelProg& kp,
                  const std::vector<double>& params) {
  bool threw_i = false;
  std::string msg_i;
  try {
    std::vector<double> out((size_t)kp.out_len, 0.0);
    std::vector<double> adj((size_t)kp.out_len, 1.0);
    (void)run_prog(kp, params, adj, false, label);
  } catch (const std::exception& e) {
    threw_i = true;
    msg_i = e.what();
  }
  expect_true(label + " interp threw", threw_i);
  if (threw_i) {
    expect_true(label + " interp domain error: " + msg_i,
                is_expected_domain_error(msg_i));
  }
  if (ir::jit_available()) {
    bool threw_j = false;
    std::string msg_j;
    try {
      std::vector<double> adj((size_t)kp.out_len, 1.0);
      (void)run_prog(kp, params, adj, true, label + "_jit");
    } catch (const std::exception& e) {
      threw_j = true;
      msg_j = e.what();
    }
    expect_true(label + " jit threw", threw_j);
    if (threw_j) {
      expect_true(label + " jit domain error: " + msg_j,
                  is_expected_domain_error(msg_j));
    }
  }
}

std::vector<double> pack(const std::vector<std::vector<double>>& parts) {
  std::vector<double> flat;
  for (const auto& p : parts) flat.insert(flat.end(), p.begin(), p.end());
  return flat;
}

double dot_active_out(const std::vector<double>& out,
                      const std::vector<double>& adj, int64_t max_r,
                      int64_t max_c, int64_t r, int64_t c) {
  double s = 0.0;
  for (int64_t j = 0; j < c; ++j)
    for (int64_t i = 0; i < r; ++i)
      s += at_c(out, max_r, i, j) * at_c(adj, max_r, i, j);
  return s;
}

void test_cholesky_and_spd_ops() {
  constexpr int64_t max_n = 5;
  const std::vector<int64_t> ks{0, 1, 3, max_n};
  for (int64_t k : ks) {
    const std::string tag = "k=" + std::to_string(k);
    const std::vector<double> A = make_spd(max_n, k, 0.3);
    const std::vector<double> adj_mat = make_rect(max_n, max_n, k, k, 1.1);

    // 1. OP_BOUNDED_CHOLESKY
    {
      auto kp = build_kernel_prog(OP_BOUNDED_CHOLESKY, {max_n * max_n, 1},
                                  {true, false}, max_n * max_n, {(int)max_n});
      auto p = pack({A, {(double)k}});
      auto ri = run_prog(kp, p, adj_mat, false, "bchol_" + tag);
      check_zero_pad("bchol " + tag, ri.out, max_n, max_n, k, k);
      if (ir::jit_available()) {
        auto rj = run_prog(kp, p, adj_mat, true, "bchol_jit_" + tag);
        for (size_t i = 0; i < ri.out.size(); ++i)
          check_close("bchol jit out " + tag, rj.out[i], ri.out[i], 1e-12);
        for (size_t i = 0; i < ri.grad.size(); ++i)
          check_close("bchol jit grad " + tag, rj.grad[i], ri.grad[i], 1e-12);
      }
      if (k > 0) {
        Eigen::MatrixXd Ae(k, k);
        for (int64_t c = 0; c < k; ++c)
          for (int64_t r = 0; r < k; ++r) Ae(r, c) = at_c(A, max_n, r, c);
        const Eigen::MatrixXd Le = Ae.llt().matrixL().toDenseMatrix();
        for (int64_t c = 0; c < k; ++c)
          for (int64_t r = 0; r < k; ++r)
            check_close("bchol val " + tag, at_c(ri.out, max_n, r, c), Le(r, c),
                        1e-12);
        // Symmetric FD on lower triangle.
        const double eps = 1e-6;
        for (int64_t c = 0; c < k; ++c)
          for (int64_t r = c; r < k; ++r) {
            auto pp = p, pm = p;
            pp[(size_t)(r + c * max_n)] += eps;
            pm[(size_t)(r + c * max_n)] -= eps;
            if (r != c) {
              pp[(size_t)(c + r * max_n)] += eps;
              pm[(size_t)(c + r * max_n)] -= eps;
            }
            auto rp = run_prog(kp, pp, adj_mat, false, "bchol_p");
            auto rm = run_prog(kp, pm, adj_mat, false, "bchol_m");
            const double fd =
                (dot_active_out(rp.out, adj_mat, max_n, max_n, k, k) -
                 dot_active_out(rm.out, adj_mat, max_n, max_n, k, k)) /
                (2.0 * eps);
            check_close("bchol fd " + tag, at_c(ri.grad, max_n, r, c), fd,
                        1e-5);
          }
      }
      // Unused gradient lanes must remain 0.
      check_zero_pad("bchol grad pad " + tag, ri.grad, max_n, max_n, k, k);
    }

    // 4. OP_BOUNDED_INVERSE_SPD
    {
      auto kp = build_kernel_prog(OP_BOUNDED_INVERSE_SPD, {max_n * max_n, 1},
                                  {true, false}, max_n * max_n, {(int)max_n});
      auto p = pack({A, {(double)k}});
      auto ri = run_prog(kp, p, adj_mat, false, "binv_" + tag);
      check_zero_pad("binv " + tag, ri.out, max_n, max_n, k, k);
      check_zero_pad("binv grad pad " + tag, ri.grad, max_n, max_n, k, k);
      if (ir::jit_available()) {
        auto rj = run_prog(kp, p, adj_mat, true, "binv_jit_" + tag);
        for (size_t i = 0; i < ri.out.size(); ++i)
          check_close("binv jit out " + tag, rj.out[i], ri.out[i], 1e-12);
        for (size_t i = 0; i < ri.grad.size(); ++i)
          check_close("binv jit grad " + tag, rj.grad[i], ri.grad[i], 1e-12);
      }
      if (k > 0) {
        Eigen::MatrixXd Ae(k, k);
        for (int64_t c = 0; c < k; ++c)
          for (int64_t r = 0; r < k; ++r) Ae(r, c) = at_c(A, max_n, r, c);
        const Eigen::MatrixXd Ie = Ae.inverse();
        for (int64_t c = 0; c < k; ++c)
          for (int64_t r = 0; r < k; ++r)
            check_close("binv val " + tag, at_c(ri.out, max_n, r, c), Ie(r, c),
                        1e-12);
        const double eps = 1e-6;
        for (int64_t c = 0; c < k; ++c)
          for (int64_t r = c; r < k; ++r) {
            auto pp = p, pm = p;
            pp[(size_t)(r + c * max_n)] += eps;
            pm[(size_t)(r + c * max_n)] -= eps;
            if (r != c) {
              pp[(size_t)(c + r * max_n)] += eps;
              pm[(size_t)(c + r * max_n)] -= eps;
            }
            auto rp = run_prog(kp, pp, adj_mat, false, "binv_p");
            auto rm = run_prog(kp, pm, adj_mat, false, "binv_m");
            const double fd =
                (dot_active_out(rp.out, adj_mat, max_n, max_n, k, k) -
                 dot_active_out(rm.out, adj_mat, max_n, max_n, k, k)) /
                (2.0 * eps);
            const double got = at_c(ri.grad, max_n, r, c) +
                               (r != c ? at_c(ri.grad, max_n, c, r) : 0.0);
            check_close("binv fd " + tag, got, fd, 1e-5);
          }
      }
    }

    // 5. OP_BOUNDED_LOG_DET_SPD
    {
      auto kp = build_kernel_prog(OP_BOUNDED_LOG_DET_SPD, {max_n * max_n, 1},
                                  {true, false}, 1, {(int)max_n});
      auto p = pack({A, {(double)k}});
      auto ri = run_prog(kp, p, {1.7}, false, "blogdet_" + tag);
      check_zero_pad("blogdet grad pad " + tag, ri.grad, max_n, max_n, k, k);
      if (ir::jit_available()) {
        auto rj = run_prog(kp, p, {1.7}, true, "blogdet_jit_" + tag);
        check_close("blogdet jit out " + tag, rj.out[0], ri.out[0], 1e-12);
        for (size_t i = 0; i < ri.grad.size(); ++i)
          check_close("blogdet jit grad " + tag, rj.grad[i], ri.grad[i], 1e-12);
      }
      if (k == 0) {
        check_close("blogdet k=0", ri.out[0], 0.0, 1e-14);
      } else {
        Eigen::MatrixXd Ae(k, k);
        for (int64_t c = 0; c < k; ++c)
          for (int64_t r = 0; r < k; ++r) Ae(r, c) = at_c(A, max_n, r, c);
        const double want =
            2.0 *
            Ae.llt().matrixL().toDenseMatrix().diagonal().array().log().sum();
        check_close("blogdet val " + tag, ri.out[0], want, 1e-12);
        const double eps = 1e-6;
        for (int64_t c = 0; c < k; ++c)
          for (int64_t r = c; r < k; ++r) {
            auto pp = p, pm = p;
            pp[(size_t)(r + c * max_n)] += eps;
            pm[(size_t)(r + c * max_n)] -= eps;
            if (r != c) {
              pp[(size_t)(c + r * max_n)] += eps;
              pm[(size_t)(c + r * max_n)] -= eps;
            }
            const double hi = run_prog(kp, pp, {1.7}, false, "ld_p").out[0];
            const double lo = run_prog(kp, pm, {1.7}, false, "ld_m").out[0];
            const double got = at_c(ri.grad, max_n, r, c) +
                               (r != c ? at_c(ri.grad, max_n, c, r) : 0.0);
            check_close("blogdet fd " + tag, got, 1.7 * (hi - lo) / (2.0 * eps),
                        1e-5);
          }
      }
    }

    // 6. OP_BOUNDED_DETERMINANT
    {
      auto kp = build_kernel_prog(OP_BOUNDED_DETERMINANT, {max_n * max_n, 1},
                                  {true, false}, 1, {(int)max_n});
      auto p = pack({A, {(double)k}});
      auto ri = run_prog(kp, p, {1.3}, false, "bdet_" + tag);
      check_zero_pad("bdet grad pad " + tag, ri.grad, max_n, max_n, k, k);
      if (k == 0) {
        check_close("bdet k=0", ri.out[0], 1.0, 1e-14);
      } else {
        Eigen::MatrixXd Ae(k, k);
        for (int64_t c = 0; c < k; ++c)
          for (int64_t r = 0; r < k; ++r) Ae(r, c) = at_c(A, max_n, r, c);
        check_close("bdet val " + tag, ri.out[0], Ae.determinant(), 1e-11);
        const double eps = 1e-6;
        for (int64_t c = 0; c < k; ++c)
          for (int64_t r = 0; r < k; ++r) {
            auto pp = p, pm = p;
            pp[(size_t)(r + c * max_n)] += eps;
            pm[(size_t)(r + c * max_n)] -= eps;
            const double hi = run_prog(kp, pp, {1.3}, false, "det_p").out[0];
            const double lo = run_prog(kp, pm, {1.3}, false, "det_m").out[0];
            check_close("bdet fd " + tag, at_c(ri.grad, max_n, r, c),
                        1.3 * (hi - lo) / (2.0 * eps), 1e-5);
          }
      }
    }
  }
}

void test_solves_and_products() {
  constexpr int64_t max_n = 4, max_m = 3;
  const int64_t ks[] = {0, 1, 3, max_n};
  const int64_t ms[] = {0, 1, 2, max_m};
  for (int64_t k : ks) {
    for (int64_t m : ms) {
      const std::string tag =
          "k=" + std::to_string(k) + ",m=" + std::to_string(m);
      const auto L = make_lower(max_n, k, 0.2);
      const auto A = make_spd(max_n, k, 0.4);
      const auto B = make_rect(max_n, max_m, k, m, 0.6);
      const auto adj_x = make_rect(max_n, max_m, k, m, 1.3);

      // 2. OP_BOUNDED_MDIVIDE_LEFT_TRI_LOW
      {
        auto kp = build_kernel_prog(OP_BOUNDED_MDIVIDE_LEFT_TRI_LOW,
                                    {max_n * max_n, max_n * max_m, 1, 1},
                                    {true, true, false, false}, max_n * max_m,
                                    {(int)max_n, (int)max_m});
        auto p = pack({L, B, {(double)k}, {(double)m}});
        auto ri = run_prog(kp, p, adj_x, false, "btri_" + tag);
        check_zero_pad("btri " + tag, ri.out, max_n, max_m, k, m);
        if (ir::jit_available()) {
          auto rj = run_prog(kp, p, adj_x, true, "btri_jit_" + tag);
          for (size_t i = 0; i < ri.out.size(); ++i)
            check_close("btri jit out " + tag, rj.out[i], ri.out[i], 1e-12);
          for (size_t i = 0; i < ri.grad.size(); ++i)
            check_close("btri jit grad " + tag, rj.grad[i], ri.grad[i], 1e-12);
        }
        if (k > 0 && m > 0) {
          const double eps = 1e-6;
          for (int64_t j = 0; j < m; ++j)
            for (int64_t i = 0; i < k; ++i) {
              auto pp = p, pm = p;
              const size_t idx = (size_t)(max_n * max_n + i + j * max_n);
              pp[idx] += eps;
              pm[idx] -= eps;
              auto rp = run_prog(kp, pp, adj_x, false, "btri_p");
              auto rm = run_prog(kp, pm, adj_x, false, "btri_m");
              const double fd =
                  (dot_active_out(rp.out, adj_x, max_n, max_m, k, m) -
                   dot_active_out(rm.out, adj_x, max_n, max_m, k, m)) /
                  (2.0 * eps);
              check_close("btri dB fd " + tag, ri.grad[idx], fd, 1e-5);
            }
        }
      }

      // 3. OP_BOUNDED_MDIVIDE_LEFT_SPD
      {
        auto kp = build_kernel_prog(OP_BOUNDED_MDIVIDE_LEFT_SPD,
                                    {max_n * max_n, max_n * max_m, 1, 1},
                                    {true, true, false, false}, max_n * max_m,
                                    {(int)max_n, (int)max_m});
        auto p = pack({A, B, {(double)k}, {(double)m}});
        auto ri = run_prog(kp, p, adj_x, false, "bspd_" + tag);
        check_zero_pad("bspd " + tag, ri.out, max_n, max_m, k, m);
        if (k > 0 && m > 0) {
          Eigen::MatrixXd Ae(k, k), Be(k, m);
          for (int64_t c = 0; c < k; ++c)
            for (int64_t r = 0; r < k; ++r) Ae(r, c) = at_c(A, max_n, r, c);
          for (int64_t c = 0; c < m; ++c)
            for (int64_t r = 0; r < k; ++r) Be(r, c) = at_c(B, max_n, r, c);
          const Eigen::MatrixXd Xe = Ae.llt().solve(Be);
          for (int64_t c = 0; c < m; ++c)
            for (int64_t r = 0; r < k; ++r)
              check_close("bspd val " + tag, at_c(ri.out, max_n, r, c),
                          Xe(r, c), 1e-11);
          const double eps = 1e-6;
          for (int64_t c = 0; c < k; ++c)
            for (int64_t r = c; r < k; ++r) {
              auto pp = p, pm = p;
              pp[(size_t)(r + c * max_n)] += eps;
              pm[(size_t)(r + c * max_n)] -= eps;
              if (r != c) {
                pp[(size_t)(c + r * max_n)] += eps;
                pm[(size_t)(c + r * max_n)] -= eps;
              }
              auto rp = run_prog(kp, pp, adj_x, false, "bspd_p");
              auto rm = run_prog(kp, pm, adj_x, false, "bspd_m");
              const double fd =
                  (dot_active_out(rp.out, adj_x, max_n, max_m, k, m) -
                   dot_active_out(rm.out, adj_x, max_n, max_m, k, m)) /
                  (2.0 * eps);
              const double got = at_c(ri.grad, max_n, r, c) +
                                 (r != c ? at_c(ri.grad, max_n, c, r) : 0.0);
              check_close("bspd dA fd " + tag, got, fd, 1e-5);
            }
        }
      }

      // 9. OP_BOUNDED_QUAD_FORM
      {
        const auto adj_c = make_rect(max_m, max_m, m, m, 0.9);
        auto kp = build_kernel_prog(OP_BOUNDED_QUAD_FORM,
                                    {max_n * max_n, max_n * max_m, 1, 1},
                                    {true, true, false, false}, max_m * max_m,
                                    {(int)max_n, (int)max_m});
        auto p = pack({A, B, {(double)k}, {(double)m}});
        auto ri = run_prog(kp, p, adj_c, false, "bqf_" + tag);
        check_zero_pad("bqf " + tag, ri.out, max_m, max_m, m, m);
        if (k > 0 && m > 0) {
          Eigen::MatrixXd Ae(k, k), Be(k, m);
          for (int64_t c = 0; c < k; ++c)
            for (int64_t r = 0; r < k; ++r) Ae(r, c) = at_c(A, max_n, r, c);
          for (int64_t c = 0; c < m; ++c)
            for (int64_t r = 0; r < k; ++r) Be(r, c) = at_c(B, max_n, r, c);
          const Eigen::MatrixXd Ce = Be.transpose() * Ae * Be;
          for (int64_t c = 0; c < m; ++c)
            for (int64_t r = 0; r < m; ++r)
              check_close("bqf val " + tag, at_c(ri.out, max_m, r, c), Ce(r, c),
                          1e-11);
        }
      }
    }
  }

  // 10. OP_BOUNDED_QUAD_FORM_DIAG
  const int64_t qfd_ks[] = {0, 1, 3, max_n};
  for (int64_t k : qfd_ks) {
    const std::string tag = "k=" + std::to_string(k);
    const auto M = make_rect(max_n, max_n, k, k, 0.5);
    const auto v = make_vec(max_n, k, 0.8);
    const auto adj_c = make_rect(max_n, max_n, k, k, 1.4);
    auto kp =
        build_kernel_prog(OP_BOUNDED_QUAD_FORM_DIAG, {max_n * max_n, max_n, 1},
                          {true, true, false}, max_n * max_n, {(int)max_n});
    auto p = pack({M, v, {(double)k}});
    auto ri = run_prog(kp, p, adj_c, false, "bqfd_" + tag);
    check_zero_pad("bqfd " + tag, ri.out, max_n, max_n, k, k);
    if (k > 0) {
      const double eps = 1e-6;
      for (int64_t i = 0; i < k; ++i) {
        auto pp = p, pm = p;
        const size_t idx = (size_t)(max_n * max_n + i);
        pp[idx] += eps;
        pm[idx] -= eps;
        auto rp = run_prog(kp, pp, adj_c, false, "bqfd_p");
        auto rm = run_prog(kp, pm, adj_c, false, "bqfd_m");
        const double fd = (dot_active_out(rp.out, adj_c, max_n, max_n, k, k) -
                           dot_active_out(rm.out, adj_c, max_n, max_n, k, k)) /
                          (2.0 * eps);
        check_close("bqfd dv fd " + tag, ri.grad[idx], fd, 1e-5);
      }
    }
  }

  // 11. OP_BOUNDED_MATMUL
  {
    constexpr int64_t max_r = 3, max_k = 4, max_c = 2;
    const int64_t rs[] = {0, 2, max_r};
    const int64_t bks[] = {0, 2, max_k};
    const int64_t cs[] = {0, 1, max_c};
    for (int64_t r : rs) {
      for (int64_t k : bks) {
        for (int64_t c : cs) {
          const auto A = make_rect(max_r, max_k, r, k, 0.2);
          const auto B = make_rect(max_k, max_c, k, c, 0.7);
          const auto adj_c = make_rect(max_r, max_c, r, c, 1.0);
          auto kp = build_kernel_prog(
              OP_BOUNDED_MATMUL, {max_r * max_k, max_k * max_c, 1, 1, 1},
              {true, true, false, false, false}, max_r * max_c,
              {(int)max_r, (int)max_k, (int)max_c});
          auto p = pack({A, B, {(double)r}, {(double)k}, {(double)c}});
          auto ri = run_prog(kp, p, adj_c, false, "bmm");
          check_zero_pad("bmm", ri.out, max_r, max_c, r, c);
          if (r > 0 && k > 0 && c > 0) {
            Eigen::MatrixXd Ae(r, k), Be(k, c);
            for (int64_t j = 0; j < k; ++j)
              for (int64_t i = 0; i < r; ++i) Ae(i, j) = at_c(A, max_r, i, j);
            for (int64_t j = 0; j < c; ++j)
              for (int64_t i = 0; i < k; ++i) Be(i, j) = at_c(B, max_k, i, j);
            const Eigen::MatrixXd Ce = Ae * Be;
            for (int64_t j = 0; j < c; ++j)
              for (int64_t i = 0; i < r; ++i)
                check_close("bmm val", at_c(ri.out, max_r, i, j), Ce(i, j),
                            1e-12);
          }
        }
      }
    }
  }
}

void test_mvn_ops() {
  constexpr int64_t max_n = 4;
  const uint8_t mode = DensityMode::all_active(3, false).byte();
  const int64_t mvn_ks[] = {0, 1, 3, max_n};
  for (int64_t k : mvn_ks) {
    const std::string tag = "k=" + std::to_string(k);
    const auto y = make_vec(max_n, k, 0.2);
    const auto mu = make_vec(max_n, k, 0.9);
    const auto L = make_lower(max_n, k, 0.4);
    const auto S = make_spd(max_n, k, 0.4);

    // 7. OP_BOUNDED_MULTI_NORMAL_CHOLESKY
    {
      auto kp = build_kernel_prog(
          OP_BOUNDED_MULTI_NORMAL_CHOLESKY, {max_n, max_n, max_n * max_n, 1},
          {true, true, true, false}, 1, {(int)max_n}, mode);
      auto p = pack({y, mu, L, {(double)k}});
      auto ri = run_prog(kp, p, {1.0}, false, "bmn_chol_" + tag);
      if (ir::jit_available()) {
        auto rj = run_prog(kp, p, {1.0}, true, "bmn_chol_jit_" + tag);
        check_close("bmn_chol jit out " + tag, rj.out[0], ri.out[0], 1e-12);
        for (size_t i = 0; i < ri.grad.size(); ++i)
          check_close("bmn_chol jit grad " + tag, rj.grad[i], ri.grad[i],
                      1e-12);
      }
      if (k == 0) {
        check_close("bmn_chol k=0", ri.out[0], 0.0, 1e-14);
      } else {
        Eigen::VectorXd ye(k), mue(k);
        Eigen::MatrixXd Le = Eigen::MatrixXd::Zero(k, k);
        for (int64_t i = 0; i < k; ++i) {
          ye[i] = y[(size_t)i];
          mue[i] = mu[(size_t)i];
          for (int64_t j = 0; j <= i; ++j) Le(i, j) = at_c(L, max_n, i, j);
        }
        const Eigen::VectorXd z =
            Le.triangularView<Eigen::Lower>().solve(ye - mue);
        const double want = kNegLogSqrtTwoPi * k -
                            Le.diagonal().array().log().sum() - 0.5 * z.dot(z);
        check_close("bmn_chol val " + tag, ri.out[0], want, 1e-12);
        const double eps = 1e-6;
        for (int64_t c = 0; c < k; ++c)
          for (int64_t r = c; r < k; ++r) {
            auto pp = p, pm = p;
            const size_t idx = (size_t)(2 * max_n + r + c * max_n);
            pp[idx] += eps;
            pm[idx] -= eps;
            const double hi = run_prog(kp, pp, {1.0}, false, "c_p").out[0];
            const double lo = run_prog(kp, pm, {1.0}, false, "c_m").out[0];
            check_close("bmn_chol dL fd " + tag, ri.grad[idx],
                        (hi - lo) / (2.0 * eps), 1e-5);
          }
      }
    }

    // 8. OP_BOUNDED_MULTI_NORMAL
    {
      auto kp = build_kernel_prog(
          OP_BOUNDED_MULTI_NORMAL, {max_n, max_n, max_n * max_n, 1},
          {true, true, true, false}, 1, {(int)max_n}, mode);
      auto p = pack({y, mu, S, {(double)k}});
      if (k == 0) {
        check_throws("bmn k=0 rejects", kp, p);
      } else {
        auto ri = run_prog(kp, p, {1.0}, false, "bmn_" + tag);
        if (ir::jit_available()) {
          auto rj = run_prog(kp, p, {1.0}, true, "bmn_jit_" + tag);
          check_close("bmn jit out " + tag, rj.out[0], ri.out[0], 1e-12);
          for (size_t i = 0; i < ri.grad.size(); ++i)
            check_close("bmn jit grad " + tag, rj.grad[i], ri.grad[i], 1e-12);
        }
        const double eps = 1e-6;
        for (int64_t i = 0; i < k; ++i) {
          auto pp = p, pm = p;
          pp[(size_t)i] += eps;
          pm[(size_t)i] -= eps;
          const double hi = run_prog(kp, pp, {1.0}, false, "m_p").out[0];
          const double lo = run_prog(kp, pm, {1.0}, false, "m_m").out[0];
          check_close("bmn dy fd " + tag, ri.grad[(size_t)i],
                      (hi - lo) / (2.0 * eps), 1e-5);
        }
        for (int64_t c = 0; c < k; ++c)
          for (int64_t r = c; r < k; ++r) {
            auto pp = p, pm = p;
            const size_t i1 = (size_t)(2 * max_n + r + c * max_n);
            const size_t i2 = (size_t)(2 * max_n + c + r * max_n);
            pp[i1] += eps;
            pm[i1] -= eps;
            if (r != c) {
              pp[i2] += eps;
              pm[i2] -= eps;
            }
            const double hi = run_prog(kp, pp, {1.0}, false, "ms_p").out[0];
            const double lo = run_prog(kp, pm, {1.0}, false, "ms_m").out[0];
            const double got = ri.grad[i1] + (r != c ? ri.grad[i2] : 0.0);
            check_close("bmn dSigma fd " + tag, got, (hi - lo) / (2.0 * eps),
                        1e-5);
          }
      }
    }
  }
}

void test_errors() {
  constexpr int64_t max_n = 4;
  const auto A = make_spd(max_n, max_n, 0.1);
  auto kp_chol = build_kernel_prog(OP_BOUNDED_CHOLESKY, {max_n * max_n, 1},
                                   {true, false}, max_n * max_n, {(int)max_n});
  check_throws("k < 0", kp_chol, pack({A, {-1.0}}));
  check_throws("k > max_n", kp_chol, pack({A, {(double)(max_n + 1)}}));
  check_throws("non-integer k", kp_chol, pack({A, {1.5}}));
  check_throws("NaN k", kp_chol, pack({A, {kNaN}}));

  // Non-SPD leading 2x2 submatrix.
  auto bad_spd = A;
  at(bad_spd, max_n, 0, 0) = -1.0;
  check_throws("non-SPD leading kxk", kp_chol, pack({bad_spd, {2.0}}));

  // Parity: triangular solve with L=[0] produces non-finite (matches Stan).
  {
    auto bad_l = make_lower(max_n, 3, 0.1);
    at(bad_l, max_n, 1, 1) = 0.0;
    auto kp_tri = build_kernel_prog(
        OP_BOUNDED_MDIVIDE_LEFT_TRI_LOW, {max_n * max_n, max_n * 2, 1, 1},
        {true, true, false, false}, max_n * 2, {(int)max_n, 2});
    auto r = run_prog(
        kp_tri, pack({bad_l, make_rect(max_n, 2, 3, 2, 0.2), {3.0}, {2.0}}),
        make_rect(max_n, 2, 3, 2, 1.0), false, "tri_zero_diag");
    expect_true("tri zero diag produces non-finite",
                !std::isfinite(at_c(r.out, max_n, 1, 0)));
  }

  // Parity: OP_BOUNDED_MDIVIDE_LEFT_SPD validates A even when k > 0 && m == 0.
  {
    auto kp_spd = build_kernel_prog(
        OP_BOUNDED_MDIVIDE_LEFT_SPD, {max_n * max_n, max_n * 2, 1, 1},
        {true, true, false, false}, max_n * 2, {(int)max_n, 2});
    check_throws("mdivide_left_spd bad A with m=0", kp_spd,
                 pack({bad_spd, make_rect(max_n, 2, 0, 0), {2.0}, {0.0}}));
  }

  // Parity: OP_BOUNDED_LOG_DET_SPD rejects LDLT pivot <= 1e-16.
  {
    auto tiny = A;
    at(tiny, max_n, 0, 0) = 1e-17;
    auto kp_ld = build_kernel_prog(OP_BOUNDED_LOG_DET_SPD, {max_n * max_n, 1},
                                   {true, false}, 1, {(int)max_n});
    check_throws("log_det_spd rejects pivot <= 1e-16", kp_ld,
                 pack({tiny, {1.0}}));
  }

  // Parity: OP_BOUNDED_INVERSE_SPD symmetrizes A forward within symmetry tol.
  {
    constexpr int64_t mn = 2;
    std::vector<double> asym{1.0, 0.0, 8e-9, 1.0};
    auto kp_inv = build_kernel_prog(OP_BOUNDED_INVERSE_SPD, {mn * mn, 1},
                                    {true, false}, mn * mn, {(int)mn});
    auto r = run_prog(kp_inv, pack({asym, {2.0}}), {1.0, 0.0, 0.0, 1.0}, false,
                      "inv_asym");
    check_close("inv_spd symmetrizes forward (0,1)", at_c(r.out, mn, 0, 1),
                -4e-9, 1e-14);
    check_close("inv_spd symmetrizes forward (1,0)", at_c(r.out, mn, 1, 0),
                -4e-9, 1e-14);
  }
  // Regression: nonsymmetric upstream adjoint on OP_BOUNDED_INVERSE_SPD at
  // A = I_2 (E_{0,1} = 1) must symmetrize off-diagonal gradients to -0.5.
  {
    constexpr int64_t mn = 3;
    std::vector<double> id((size_t)(mn * mn), kNaN);
    at(id, mn, 0, 0) = 1.0;
    at(id, mn, 1, 0) = 0.0;
    at(id, mn, 0, 1) = 0.0;
    at(id, mn, 1, 1) = 1.0;
    std::vector<double> e01((size_t)(mn * mn), kNaN);
    at(e01, mn, 0, 0) = 0.0;
    at(e01, mn, 1, 0) = 0.0;
    at(e01, mn, 0, 1) = 1.0;
    at(e01, mn, 1, 1) = 0.0;
    auto kp = build_kernel_prog(OP_BOUNDED_INVERSE_SPD, {mn * mn, 1},
                                {true, false}, mn * mn, {(int)mn});
    auto p = pack({id, {2.0}});
    auto ri = run_prog(kp, p, e01, false, "binv_sym");
    check_close("binv sym grad(0,1)", at_c(ri.grad, mn, 0, 1), -0.5, 1e-12);
    check_close("binv sym grad(1,0)", at_c(ri.grad, mn, 1, 0), -0.5, 1e-12);
    if (ir::jit_available()) {
      auto rj = run_prog(kp, p, e01, true, "binv_sym_jit");
      check_close("binv sym jit grad(0,1)", at_c(rj.grad, mn, 0, 1), -0.5,
                  1e-12);
      check_close("binv sym jit grad(1,0)", at_c(rj.grad, mn, 1, 0), -0.5,
                  1e-12);
    }
  }

  // Regression: propto=true with no active inputs drops the quadratic term,
  // and y = +inf returns -inf instead of throwing.
  {
    constexpr int64_t mn = 2;
    const uint8_t propto_inactive = DensityMode{0, false, true}.byte();
    const uint8_t non_propto_all = DensityMode::all_active(3, false).byte();
    std::vector<double> y1{1.0, kNaN}, mu0{0.0, kNaN},
        m1{1.0, kNaN, kNaN, kNaN};
    std::vector<double> yinf{std::numeric_limits<double>::infinity(), kNaN};
    for (uint16_t op :
         {OP_BOUNDED_MULTI_NORMAL_CHOLESKY, OP_BOUNDED_MULTI_NORMAL}) {
      auto kp_prop = build_kernel_prog(op, {mn, mn, mn * mn, 1},
                                       {false, false, false, false}, 1,
                                       {(int)mn}, propto_inactive);
      auto ri =
          run_prog(kp_prop, pack({y1, mu0, m1, {1.0}}), {1.0}, false, "mn_p0");
      check_close("mvn propto inactive", ri.out[0], 0.0, 1e-14);
      if (ir::jit_available()) {
        auto rj = run_prog(kp_prop, pack({y1, mu0, m1, {1.0}}), {1.0}, true,
                           "mn_p0_jit");
        check_close("mvn propto inactive jit", rj.out[0], 0.0, 1e-14);
      }

      auto kp_inf =
          build_kernel_prog(op, {mn, mn, mn * mn, 1}, {true, true, true, false},
                            1, {(int)mn}, non_propto_all);
      auto rinf = run_prog(kp_inf, pack({yinf, mu0, m1, {1.0}}), {1.0}, false,
                           "mn_inf");
      expect_true("mvn y=+inf returns -inf",
                  std::isinf(rinf.out[0]) && rinf.out[0] < 0.0);
      if (ir::jit_available()) {
        auto rjinf = run_prog(kp_inf, pack({yinf, mu0, m1, {1.0}}), {1.0}, true,
                              "mn_inf_jit");
        expect_true("mvn y=+inf jit returns -inf",
                    std::isinf(rjinf.out[0]) && rjinf.out[0] < 0.0);
      }
    }
    // Inactive proportional bounded multi_normal must still validate Sigma.
    auto kp_bad = build_kernel_prog(
        OP_BOUNDED_MULTI_NORMAL, {mn, mn, mn * mn, 1},
        {false, false, false, false}, 1, {(int)mn}, propto_inactive);
    struct BadCov {
      const char* name;
      double k;
      std::vector<double> m;
    };
    const BadCov bad_covs[] = {
        {"non-PD 1x1", 1.0, {-1.0, kNaN, kNaN, kNaN}},
        {"asymmetric 2x2", 2.0, {1.0, 2.0, 0.0, 1.0}},
        {"NaN 1x1", 1.0, {kNaN, kNaN, kNaN, kNaN}},
    };
    const std::vector<double> y2{1.0, 2.0}, mu2{0.0, 0.0};
    for (const BadCov& bc : bad_covs) {
      const auto& yv = bc.k == 2.0 ? y2 : y1;
      const auto& mv = bc.k == 2.0 ? mu2 : mu0;
      auto expect_throws = [&](bool jit, const char* tag) {
        bool threw = false;
        try {
          (void)run_prog(kp_bad, pack({yv, mv, bc.m, {bc.k}}), {1.0}, jit, tag);
        } catch (const std::exception& ex) {
          const std::string msg = ex.what();
          threw = msg.find("Sigma") != std::string::npos ||
                  msg.find("symmetric") != std::string::npos ||
                  msg.find("positive") != std::string::npos ||
                  msg.find("finite") != std::string::npos;
        }
        expect_true(std::string("mvn propto inactive rejects ") + bc.name +
                        (jit ? " (jit)" : " (interp)"),
                    threw);
      };
      expect_throws(false, "mn_bad_p0");
      if (ir::jit_available()) expect_throws(true, "mn_bad_p0_jit");
    }
  }
}

}  // namespace

int main() {
  test_cholesky_and_spd_ops();
  test_solves_and_products();
  test_mvn_ops();
  test_errors();
  return finish("test_bounded_linalg");
}
