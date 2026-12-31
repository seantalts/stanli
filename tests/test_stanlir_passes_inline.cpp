// Stdlib density/value-returning inlining, custom VJP pullback activity, and
// compiler perf tests.
#include "stanlir_pass_test_helpers.hpp"
#include <stan/math.hpp>

namespace {

using namespace stanli;
using namespace stanli::ir;
using namespace stanli_pass_tests;

// Helper: build a scalar or vector density call program for
// pass_inline_stdlib_densities tests.
Prog stdlib_density_prog(uint16_t opcode, int n_args, int64_t vec_len,
                         DensityMode mode) {
  return build([&](Builder& b) {
    std::vector<ValueId> ins;
    std::vector<int64_t> lens;
    for (int k = 0; k < n_args; ++k) {
      const Type t =
          vec_len == 1 ? Type::scalar() : Type::vec((int32_t)vec_len);
      const bool act = mode.is_active(k);
      ins.push_back(b.param(t, act, act));
      lens.push_back(vec_len);
    }
    KernelSite site;
    const int64_t out_len = mode.elementwise ? vec_len : 1;
    if (!bind_kernel_site(opcode, mode.byte(), lens, out_len, {}, nullptr,
                          &site))
      throw std::logic_error("missing stdlib density kernel");
    site.adjoint_mask = mode.active;
    const uint32_t s = b.add_site(site);
    const Type out_t =
        out_len == 1 ? Type::scalar() : Type::vec((int32_t)out_len);
    ValueId res = b.call_kernel(s, ins, {out_t})[0];
    if (out_len > 1) res = b.reduce(ReduceOp::Sum, res);
    b.target_add(res);
  });
}

void test_inline_stdlib_scalar_and_vector() {
  struct Fam {
    const char* name;
    uint16_t op;
    int arity;
    std::vector<std::vector<double>> pts;
  };
  const std::vector<Fam> fams = {
      {"weibull", OP_WEIBULL_LPDF, 3, {{1.2, 1.5, 2.0}, {0.4, 3.0, 0.7}}},
      {"inv_gamma", OP_INV_GAMMA_LPDF, 3, {{1.2, 2.5, 1.8}, {0.5, 0.8, 3.0}}},
      {"normal", OP_NORMAL_LPDF, 3, {{1.2, -0.3, 1.7}, {-2.5, 0.4, 0.5}}},
      {"std_normal", OP_STD_NORMAL_LPDF, 1, {{1.2}, {-2.5}, {0.0}}},
      // Large nu: log1p keeps the scaled square that 1 + x would round away.
      {"student_t",
       OP_STUDENT_T_LPDF,
       4,
       {{1.2, 3.0, -0.3, 1.7}, {-2.5, 0.7, 0.4, 0.5}, {0.3, 1e12, 0.1, 2.0}}},
      {"gamma", OP_GAMMA_LPDF, 3, {{1.2, 2.5, 1.8}, {0.05, 0.4, 3.0}}},
      {"beta", OP_BETA_LPDF, 3, {{0.3, 2.5, 1.8}, {0.9, 0.4, 0.7}}},
      {"lognormal", OP_LOGNORMAL_LPDF, 3, {{1.2, -0.3, 1.7}, {0.02, 0.4, 0.5}}},
      {"cauchy", OP_CAUCHY_LPDF, 3, {{1.2, -0.3, 1.7}, {-25.0, 0.4, 0.5}}},
  };
  for (const Fam& f : fams) {
    const uint8_t all = (uint8_t)((1u << f.arity) - 1u);
    for (bool propto : {false, true}) {
      for (uint8_t act = 0; act <= all; ++act) {
        const std::string tag = std::string(f.name) +
                                " act=" + std::to_string(act) +
                                (propto ? " propto" : "");
        const Prog before = stdlib_density_prog(
            f.op, f.arity, 1, DensityMode{act, false, propto});
        Prog after = before;
        PassStats st;
        const int n =
            pass_inline_stdlib_densities(after.m, after.fn, PassOptions{}, &st);
        expect_count(tag + " inlined", n, 1);
        expect_count(tag + " CallKernel removed",
                     count(after, OpKind::CallKernel), 0);
        check_parity(tag, before, after, f.pts, 1e-13, false);
        check_parity(tag + " jit", before, after, f.pts, 1e-13, true);
        // Bit-identity between interpreter and JIT on the inlined program.
        check_parity(tag + " interp==jit", after, after, f.pts, 0.0, true);
      }
    }
    // Vector (N > 1, direct TargetAdd): every family inlines to a checked
    // loop.
    {
      const Prog vec_before =
          stdlib_density_prog(f.op, f.arity, 8, DensityMode{all, false, false});
      Prog vec_after = vec_before;
      const int n = pass_inline_stdlib_densities(vec_after.m, vec_after.fn,
                                                 PassOptions{});
      expect_count(std::string(f.name) + " vector inlined", n, 1);
      expect_count(std::string(f.name) + " vector CallKernel removed",
                   count(vec_after, OpKind::CallKernel), 0);
    }
    // Elementwise calls inline to a loop of scalar calls.
    {
      const Prog elt_before =
          stdlib_density_prog(f.op, f.arity, 1, DensityMode{all, true, false});
      Prog elt_after = elt_before;
      const int n = pass_inline_stdlib_densities(elt_after.m, elt_after.fn,
                                                 PassOptions{});
      expect_count(std::string(f.name) + " elementwise inlined", n, 1);
      expect_count(std::string(f.name) + " elementwise CallKernel removed",
                   count(elt_after, OpKind::CallKernel), 0);
      check_parity(std::string(f.name) + " elementwise", elt_before, elt_after,
                   f.pts, 1e-13, false);
    }
  }
}

void test_inline_stdlib_lpmf_dispatch() {
  struct LpmfCase {
    const char* name;
    uint16_t op;
    bool two_int;
    std::vector<int32_t> scalar_idata;
    std::vector<int32_t> vec_idata;
    std::vector<std::vector<double>> pts;
  };
  auto pack2 = [](const std::vector<int32_t>& n, bool sn,
                  const std::vector<int32_t>& N, bool sN) {
    std::vector<int32_t> id;
    append_int_group(id, n.data(), (int64_t)n.size());
    append_int_group(id, N.data(), (int64_t)N.size());
    id.push_back((sn ? 1 : 0) | (sN ? 2 : 0));
    return id;
  };
  const std::vector<LpmfCase> cases = {
      {"bernoulli",
       OP_BERNOULLI_LPMF,
       false,
       {1},
       {0, 1, 1, 0, 1, 0, 1, 1},
       {{0.25}, {0.8}}},
      {"bernoulli_logit",
       OP_BERNOULLI_LOGIT_LPMF,
       false,
       {1},
       {0, 1, 1, 0, 1, 0, 1, 1},
       {{-1.2}, {0.7}, {40.0}}},
      {"binomial",
       OP_BINOMIAL_LPMF,
       true,
       pack2({3}, true, {7}, true),
       pack2({0, 1, 2, 3, 4, 5, 2, 1}, false, {5, 5, 5, 5, 5, 5, 5, 5}, false),
       {{0.3}, {0.75}}},
      {"binomial_logit",
       OP_BINOMIAL_LOGIT_LPMF,
       true,
       pack2({1}, true, {1}, true),
       pack2({0, 1, 2, 3, 4, 5, 2, 1}, false, {5, 5, 5, 5, 5, 5, 5, 5}, false),
       {{-1.5}, {0.4}, {40.0}}},
  };
  auto build_lpmf = [](uint16_t op, const std::vector<int32_t>& idata,
                       int64_t vec_len, DensityMode mode) {
    return build([&](Builder& b) {
      const Type t =
          vec_len == 1 ? Type::scalar() : Type::vec((int32_t)vec_len);
      const bool act = mode.is_active(0);
      const ValueId theta = b.param(t, act, act);
      KernelSite site;
      const int64_t out_len = mode.elementwise ? vec_len : 1;
      if (!bind_kernel_site(op, mode.byte(), {vec_len}, out_len, idata, nullptr,
                            &site))
        throw std::logic_error("missing LPMF kernel");
      site.adjoint_mask = mode.active;
      const uint32_t s = b.add_site(site);
      const Type out_t =
          out_len == 1 ? Type::scalar() : Type::vec((int32_t)out_len);
      ValueId res = b.call_kernel(s, {theta}, {out_t})[0];
      if (out_len > 1) res = b.reduce(ReduceOp::Sum, res);
      b.target_add(res);
    });
  };
  for (const LpmfCase& c : cases) {
    // Scalar (N = 1, summed) must inline via runtime/stdlib.
    for (bool propto : {false, true}) {
      const std::string tag =
          std::string(c.name) + " scalar" + (propto ? " propto" : "");
      const Prog before =
          build_lpmf(c.op, c.scalar_idata, 1, DensityMode{1, false, propto});
      Prog after = before;
      const int n =
          pass_inline_stdlib_densities(after.m, after.fn, PassOptions{});
      expect_count(tag + " inlined", n, 1);
      expect_count(tag + " CallKernel removed",
                   count(after, OpKind::CallKernel), 0);
      check_parity(tag, before, after, c.pts, 1e-12, false);
      check_parity(tag + " jit", before, after, c.pts, 1e-12, true);
    }
    // Vector (N = 8, summed): all graduated LPMFs (bernoulli, bernoulli_logit,
    // binomial, binomial_logit) inline to StanLIR loops by default.
    {
      const Prog vec_before =
          build_lpmf(c.op, c.vec_idata, 8, DensityMode{1, false, false});
      Prog vec_after = vec_before;
      const int n = pass_inline_stdlib_densities(vec_after.m, vec_after.fn,
                                                 PassOptions{});
      expect_count(std::string(c.name) + " vector default dispatch", n, 1);
      if (c.op == OP_BERNOULLI_LPMF || c.op == OP_BERNOULLI_LOGIT_LPMF)
        expect_count(std::string(c.name) + " vector CallKernel removed",
                     count(vec_after, OpKind::CallKernel), 0);
    }
    // Elementwise (N = 8) inlines to a loop of scalar calls.
    {
      const Prog elt_before =
          build_lpmf(c.op, c.vec_idata, 8, DensityMode{1, true, false});
      Prog elt_after = elt_before;
      const int n = pass_inline_stdlib_densities(elt_after.m, elt_after.fn,
                                                 PassOptions{});
      expect_count(std::string(c.name) + " elt inlined", n, 1);
      int density_calls = 0;
      std::function<void(RegionId)> scan = [&](RegionId r) {
        for (OpId oi : elt_after.m.region(r).ops) {
          const ir::Op op = elt_after.m.op(oi);
          if (op.kind == OpKind::CallKernel &&
              elt_after.m.site(op.site_id()).opcode == c.op)
            ++density_calls;
          for (int k = 0; k < op.n_regions; ++k) scan(op.region_id(k));
        }
      };
      scan(elt_after.m.functions[elt_after.fn].body);
      expect_count(std::string(c.name) + " elt density call removed",
                   density_calls, 0);
    }
  }
}

void test_inline_stdlib_constant_folding() {
  for (bool propto : {false, true}) {
    const std::string tag =
        std::string("normal(y | 0, 1)") + (propto ? " propto" : "");
    const Prog before = build([&](Builder& b) {
      const ValueId y = b.param(Type::scalar(), true, true);
      KernelSite site;
      if (!bind_kernel_site(OP_NORMAL_LPDF,
                            DensityMode{0x1, false, propto}.byte(), {1, 1, 1},
                            1, {}, nullptr, &site))
        throw std::logic_error("missing OP_NORMAL_LPDF");
      site.adjoint_mask = 0x1;
      const uint32_t s = b.add_site(site);
      b.target_add(b.call_kernel(s, {y, b.constant(0.0), b.constant(1.0)},
                                 {Type::scalar()})[0]);
    });
    Prog after = before;
    const int n =
        pass_inline_stdlib_densities(after.m, after.fn, PassOptions{});
    expect_count(tag + " inlined", n, 1);
    expect_count(tag + " no CallKernel", count(after, OpKind::CallKernel), 0);
    expect_count(tag + " only y check remains", count(after, OpKind::Reject),
                 1);
    expect_count(tag + " no log", count(after, OpKind::Unary, UnaryOp::Log), 0);
    expect_count(tag + " no inv", count(after, OpKind::Unary, UnaryOp::Inv), 0);
    check_parity(tag, before, after, {{-2.0}, {0.0}, {1.5}}, 1e-13, true);
  }
}

void test_inline_stdlib_loop_hoisting() {
  constexpr int N = 300;
  std::vector<double> y_data((size_t)N);
  for (int i = 0; i < N; ++i) y_data[(size_t)i] = 0.25 + 0.01 * i;

  const Prog before = build(
      [&](Builder& b) {
        const ValueId mu = b.param(Type::scalar(), true, true);
        const ValueId sigma = b.param(Type::scalar(), true, true);
        const ValueId y = b.data(Type::vec(N), 0);
        KernelSite site;
        if (!bind_kernel_site(OP_NORMAL_LPDF,
                              DensityMode{0x6, false, false}.byte(), {1, 1, 1},
                              1, {}, nullptr, &site))
          throw std::logic_error("missing OP_NORMAL_LPDF");
        site.adjoint_mask = 0x6;
        const uint32_t s = b.add_site(site);
        b.for_loop(i32(b, 0), i32(b, N - 1), {},
                   [&](ValueId idx, const std::vector<ValueId>&) {
                     const ValueId yi = b.extract(y, {idx});
                     b.target_add(b.call_kernel(s, {yi, mu, sigma},
                                                {Type::scalar()})[0]);
                     return std::vector<ValueId>{};
                   });
      },
      y_data);
  Prog after = before;
  PassOptions opt;
  const int n = pass_inline_stdlib_densities(after.m, after.fn, opt);
  expect_count("normal loop inlined", n, 1);
  expect_count("normal loop no CallKernel", count(after, OpKind::CallKernel),
               0);
  const auto loop = find_op(after, OpKind::For);
  expect_true("normal loop still exists", loop.has_value());
  if (loop) {
    const RegionId body = loop->region_id(0);
    expect_count(
        "no inv inside loop",
        count_in(after.m, body, OpKind::Unary, (int)UnaryOp::Inv, true), 0);
    expect_count(
        "no log inside loop",
        count_in(after.m, body, OpKind::Unary, (int)UnaryOp::Log, true), 0);
    expect_count("no Reject inside loop",
                 count_in(after.m, body, OpKind::Reject, -1, true), 0);
    expect_count("no If inside loop",
                 count_in(after.m, body, OpKind::If, -1, true), 0);
  }
  expect_count("no unsafe inv outside loop",
               count(after, OpKind::Unary, UnaryOp::Inv), 0);
  expect_count("hoisted log outside loop",
               count(after, OpKind::Unary, UnaryOp::Log), 1);
  // Checks on mu and sigma hoisted outside the loop (2 Rejects at top level).
  expect_count("hoisted checks outside loop", count(after, OpKind::Reject), 2);
  check_parity("normal loop hoisting", before, after,
               {{0.5, 1.3}, {-1.0, 2.5}, {kInf, 1.0}, {0.5, -1.0}}, 1e-12,
               true);
}

void test_inline_stdlib_subnormal_grad() {
  // gamma_lpdf(1e-309 | 1, 2) and beta_lpdf(1e-309 | 1, 2) must keep finite
  // lp and finite gradients (no 0 * inv(1e-309) = NaN) across partial activity
  // masks and both propto settings, in both interpreter and JIT.
  struct SubCase {
    const char* name;
    uint16_t op;
    std::vector<double> pt;
    double want_dy;
  };
  const std::vector<SubCase> cases = {
      {"gamma_1e-309", OP_GAMMA_LPDF, {1e-309, 1.0, 2.0}, -2.0},
      {"beta_1e-309", OP_BETA_LPDF, {1e-309, 1.0, 2.0}, -1.0},
  };
  for (const auto& c : cases) {
    for (bool propto : {false, true}) {
      for (uint8_t act :
           {uint8_t{0x1}, uint8_t{0x3}, uint8_t{0x5}, uint8_t{0x7}}) {
        const std::string tag = std::string(c.name) +
                                " act=" + std::to_string(act) +
                                (propto ? " propto" : "");
        const Prog before =
            stdlib_density_prog(c.op, 3, 1, DensityMode{act, false, propto});
        Prog after = before;
        pass_inline_stdlib_densities(after.m, after.fn, PassOptions{});
        for (bool use_jit : {false, true}) {
          auto compiled = compile(after, use_jit);
          const Outcome o = evaluate(*compiled, c.pt);
          const std::string mtag = tag + (use_jit ? " jit" : " interp");
          expect_true(mtag + " finite lp", !o.threw && std::isfinite(o.lp));
          expect_true(mtag + " dy matches",
                      std::isfinite(o.grad[0]) &&
                          std::fabs(o.grad[0] - c.want_dy) < 1e-12);
        }
      }
    }
  }
  // Also check scalar-inlined student_t at subnormal nu = 1e-309 and
  // sigma = y = 1e-309 across partial activity masks, both propto settings,
  // and both interp & JIT: assert BOTH lp AND grad (no 0 * inf = NaN).
  struct StudentSubCase {
    const char* name;
    std::vector<double> pt;
    double want_lp;  // NaN means check std::isfinite only (non-propto)
    double want_dy;
  };
  const std::vector<StudentSubCase> st_cases = {
      {"student_t_nu_1e-309", {0.0, 1e-309, 0.0, 1.0}, -356.44254404814, 0.0},
      {"student_t_sigma_1e-309", {1e-309, 3.0, 0.0, 1e-309}, NAN, -kInf},
  };
  for (const auto& c : st_cases) {
    for (uint8_t act : {uint8_t{0x1}, uint8_t{0x5}, uint8_t{0xF}}) {
      for (bool propto : {false, true}) {
        const Prog before = stdlib_density_prog(
            OP_STUDENT_T_LPDF, 4, 1, DensityMode{act, false, propto});
        Prog after = before;
        pass_inline_stdlib_densities(after.m, after.fn, PassOptions{});
        for (bool use_jit : {false, true}) {
          auto compiled = compile(after, use_jit);
          const Outcome o = evaluate(*compiled, c.pt);
          const std::string mtag =
              std::string(c.name) + " act=" + std::to_string(act) +
              (propto ? " propto" : "") + (use_jit ? " jit" : " interp");
          expect_true(mtag + " finite lp", !o.threw && std::isfinite(o.lp));
          if (!propto && !std::isnan(c.want_lp))
            expect_true(mtag + " lp matches",
                        std::fabs(o.lp - c.want_lp) < 1e-9);
          expect_true(mtag + " dy matches", o.grad[0] == c.want_dy);
          if (act & 0x4)
            expect_true(mtag + " dmu matches", o.grad[2] == -c.want_dy);
        }
      }
    }
  }
}

void test_pending_recip_no_overflow() {
  // Multiple divisions by the same active denominator x must NOT form
  // quotient * seed or combine coefficients before dividing by x when no
  // dominating primal reciprocal exists: at x = 1e307,
  //   1e308 * (1e308 / x - 10) + 1e308 * (9e307 / x - 9)
  // has lp = 0 and analytic gradient -190 (not -inf).
  const Prog p = build([&](Builder& b) {
    const ValueId x = b.param(Type::scalar(), true, true);
    const ValueId q1 = b.binary(BinaryOp::Div, b.constant(1e308), x);
    const ValueId t1 = b.binary(BinaryOp::Mul, b.constant(1e308),
                                b.binary(BinaryOp::Sub, q1, b.constant(10.0)));
    const ValueId q2 = b.binary(BinaryOp::Div, b.constant(9e307), x);
    const ValueId t2 = b.binary(BinaryOp::Mul, b.constant(1e308),
                                b.binary(BinaryOp::Sub, q2, b.constant(9.0)));
    b.target_add(b.binary(BinaryOp::Add, t1, t2));
  });
  for (bool use_jit : {false, true}) {
    auto compiled = compile(p, use_jit);
    const Outcome o = evaluate(*compiled, {1e307});
    const std::string tag = std::string("pending_recip_no_overflow") +
                            (use_jit ? " jit" : " interp");
    expect_true(tag + " ok", !o.threw && o.lp == 0.0);
    expect_true(
        tag + " grad ~ -190",
        std::isfinite(o.grad[0]) && std::fabs(o.grad[0] - (-190.0)) < 1e-10);
  }
}

void test_inline_stdlib_support_boundary() {
  // weibull at y = -1.0 and inv_gamma at y = 0.0, -1.0 must return -inf with
  // exact 0.0 gradients (no NaN from log(y) in reverse AD).
  {
    const Prog before = stdlib_density_prog(OP_WEIBULL_LPDF, 3, 1,
                                            DensityMode{0x7, false, false});
    Prog after = before;
    pass_inline_stdlib_densities(after.m, after.fn, PassOptions{});
    const std::vector<std::vector<double>> pts = {{-1.0, 1.5, 2.0}};
    check_parity("weibull outside support", before, after, pts, 0.0, false);
    check_parity("weibull outside support jit", before, after, pts, 0.0, true);
    auto c = compile(after, true);
    const Outcome o = evaluate(*c, pts[0]);
    expect_true("weibull outside support -inf",
                !o.threw && o.lp == -kInf && o.lp_double == -kInf);
    for (int k = 0; k < 3; ++k)
      expect_true("weibull outside support grad[" + std::to_string(k) + "]==0",
                  o.grad[(size_t)k] == 0.0);
  }
  {
    const Prog before = stdlib_density_prog(OP_INV_GAMMA_LPDF, 3, 1,
                                            DensityMode{0x7, false, false});
    Prog after = before;
    pass_inline_stdlib_densities(after.m, after.fn, PassOptions{});
    const std::vector<std::vector<double>> pts = {{0.0, 1.5, 2.0},
                                                  {-1.0, 1.5, 2.0}};
    check_parity("inv_gamma outside support", before, after, pts, 0.0, false);
    check_parity("inv_gamma outside support jit", before, after, pts, 0.0,
                 true);
    auto c = compile(after, true);
    for (const auto& pt : pts) {
      const Outcome o = evaluate(*c, pt);
      expect_true("inv_gamma outside support -inf",
                  !o.threw && o.lp == -kInf && o.lp_double == -kInf);
      for (int k = 0; k < 3; ++k)
        expect_true(
            "inv_gamma outside support grad[" + std::to_string(k) + "]==0",
            o.grad[(size_t)k] == 0.0);
    }
  }
  // lognormal at y = 0 returns LOG_ZERO with zero partials, propto or not,
  // for every active set that keeps a term.
  for (bool propto : {false, true}) {
    for (uint8_t act = propto ? 1 : 0; act <= 0x7; ++act) {
      const std::string tag = "lognormal y=0 act=" + std::to_string(act) +
                              (propto ? " propto" : "");
      const Prog before = stdlib_density_prog(OP_LOGNORMAL_LPDF, 3, 1,
                                              DensityMode{act, false, propto});
      Prog after = before;
      pass_inline_stdlib_densities(after.m, after.fn, PassOptions{});
      const std::vector<std::vector<double>> pts = {{0.0, 0.3, 2.0},
                                                    {-0.0, 0.3, 2.0}};
      check_parity(tag, before, after, pts, 0.0, false);
      check_parity(tag + " jit", before, after, pts, 0.0, true);
      auto c = compile(after, true);
      for (const auto& pt : pts) {
        const Outcome o = evaluate(*c, pt);
        expect_true(tag + " -inf", !o.threw && o.lp == -kInf);
        for (size_t k = 0; k < o.grad.size(); ++k)
          expect_true(tag + " grad[" + std::to_string(k) + "]==0",
                      o.grad[k] == 0.0);
      }
    }
  }
  // beta at y = 0 and y = 1 with shapes below, at and above 1: the term
  // (alpha - 1) * log(y) is +inf, NaN or -inf, as in Stan Math.
  {
    const Prog before =
        stdlib_density_prog(OP_BETA_LPDF, 3, 1, DensityMode{0x7, false, false});
    Prog after = before;
    pass_inline_stdlib_densities(after.m, after.fn, PassOptions{});
    std::vector<std::vector<double>> pts;
    for (double y : {0.0, 1.0})
      for (double s : {0.5, 1.0, 2.0}) {
        pts.push_back({y, s, 2.0});
        pts.push_back({y, 2.0, s});
      }
    check_parity("beta boundary", before, after, pts, 1e-13, false);
    check_parity("beta boundary jit", before, after, pts, 1e-13, true);
  }
}

void test_inline_stdlib_domain_errors() {
  struct ErrCase {
    const char* name;
    uint16_t op;
    int arity;
    std::vector<std::vector<double>> pts;
  };
  const std::vector<ErrCase> cases = {
      {"weibull",
       OP_WEIBULL_LPDF,
       3,
       {{kNaN, 1.5, 2.0},
        {kInf, 1.5, 2.0},
        {-kInf, 1.5, 2.0},
        {1.0, 0.0, 2.0},
        {1.0, -1.0, 2.0},
        {1.0, kInf, 2.0},
        {1.0, kNaN, 2.0},
        {1.0, 1.5, 0.0},
        {1.0, 1.5, -2.0},
        {1.0, 1.5, kInf},
        {1.0, 1.5, kNaN}}},
      {"inv_gamma",
       OP_INV_GAMMA_LPDF,
       3,
       {{kNaN, 1.5, 2.0},
        {1.0, 0.0, 2.0},
        {1.0, -1.0, 2.0},
        {1.0, kInf, 2.0},
        {1.0, kNaN, 2.0},
        {1.0, 1.5, 0.0},
        {1.0, 1.5, -2.0},
        {1.0, 1.5, kInf},
        {1.0, 1.5, kNaN}}},
      {"normal",
       OP_NORMAL_LPDF,
       3,
       {{kNaN, 0.0, 1.0},
        {1.0, kInf, 1.0},
        {1.0, -kInf, 1.0},
        {1.0, kNaN, 1.0},
        {1.0, 0.0, 0.0},
        {1.0, 0.0, -1.0},
        {1.0, 0.0, kNaN},
        // sigma = +inf passes check_positive in Stan Math and returns -inf!
        {1.0, 0.0, kInf},
        // y = +-inf passes check_not_nan in Stan Math and returns -inf!
        {kInf, 0.0, 1.0},
        {-kInf, 0.0, 1.0}}},
      {"std_normal", OP_STD_NORMAL_LPDF, 1, {{kNaN}, {kInf}, {-kInf}}},
      {"student_t",
       OP_STUDENT_T_LPDF,
       4,
       {{kNaN, 3.0, 0.0, 1.0},
        {1.0, 0.0, 0.0, 1.0},
        {1.0, -1.0, 0.0, 1.0},
        {1.0, kInf, 0.0, 1.0},
        {1.0, kNaN, 0.0, 1.0},
        {1.0, 3.0, kInf, 1.0},
        {1.0, 3.0, kNaN, 1.0},
        {1.0, 3.0, 0.0, 0.0},
        {1.0, 3.0, 0.0, kInf},
        {1.0, 3.0, 0.0, kNaN},
        // y = +-inf passes check_not_nan and returns -inf.
        {kInf, 3.0, 0.0, 1.0},
        {-kInf, 3.0, 0.0, 1.0}}},
      {"gamma",
       OP_GAMMA_LPDF,
       3,
       {{0.0, 1.0, 2.0},
        {0.0, 0.5, 2.0},
        {-1.0, 1.5, 2.0},
        {kInf, 1.5, 2.0},
        {kNaN, 1.5, 2.0},
        {1.0, 0.0, 2.0},
        {1.0, kInf, 2.0},
        {1.0, kNaN, 2.0},
        {1.0, 1.5, 0.0},
        {1.0, 1.5, kInf},
        {1.0, 1.5, kNaN}}},
      {"beta",
       OP_BETA_LPDF,
       3,
       {{-0.1, 2.0, 3.0},
        {1.1, 2.0, 3.0},
        {kNaN, 2.0, 3.0},
        {kInf, 2.0, 3.0},
        {0.5, 0.0, 3.0},
        {0.5, kInf, 3.0},
        {0.5, kNaN, 3.0},
        {0.5, 2.0, -1.0},
        {0.5, 2.0, kInf},
        {0.5, 2.0, kNaN}}},
      {"lognormal",
       OP_LOGNORMAL_LPDF,
       3,
       {{-1.0, 0.0, 1.0},
        {kNaN, 0.0, 1.0},
        {-kInf, 0.0, 1.0},
        {1.0, kInf, 1.0},
        {1.0, kNaN, 1.0},
        {1.0, 0.0, 0.0},
        {1.0, 0.0, kInf},
        {1.0, 0.0, kNaN},
        // y = +inf passes check_nonnegative and returns -inf.
        {kInf, 0.0, 1.0}}},
      {"cauchy",
       OP_CAUCHY_LPDF,
       3,
       {{kNaN, 0.0, 1.0},
        {1.0, kInf, 1.0},
        {1.0, kNaN, 1.0},
        {1.0, 0.0, 0.0},
        {1.0, 0.0, -1.0},
        {1.0, 0.0, kInf},
        {1.0, 0.0, kNaN},
        {kInf, 0.0, 1.0},
        {-kInf, 0.0, 1.0}}},
  };
  for (const ErrCase& c : cases) {
    const uint8_t all = (uint8_t)((1u << c.arity) - 1u);
    for (bool propto : {false, true}) {
      const std::string tag =
          std::string(c.name) + " errors" + (propto ? " propto" : "");
      const Prog before = stdlib_density_prog(c.op, c.arity, 1,
                                              DensityMode{all, false, propto});
      Prog after = before;
      pass_inline_stdlib_densities(after.m, after.fn, PassOptions{});
      // Exact error class, message, and edge values/gradients vs Stan Math.
      check_parity(tag, before, after, c.pts, 1e-13, false);
      check_parity(tag + " jit", before, after, c.pts, 1e-13, true);
    }
  }
}

void test_inline_int_error_messages() {
  auto binom_idata = [](const std::vector<int32_t>& n,
                        const std::vector<int32_t>& N, int scalar_mask) {
    std::vector<int32_t> idata;
    append_int_group(idata, n.data(), (int64_t)n.size());
    append_int_group(idata, N.data(), (int64_t)N.size());
    idata.push_back(scalar_mask);
    return idata;
  };
  // Must-Fix #7: scalar integer inline checks print actual offending value
  // (-17, INT_MIN), never literal -1, for BOTH static-idata and
  // runtime-outcome.
  {
    auto check_inline_msg = [&](uint16_t op, std::vector<int32_t> idata,
                                int n_real, const std::vector<double>& xvals,
                                const std::string& expect_exact,
                                const char* label) {
      Prog p = build([&](Builder& b) {
        std::vector<ValueId> rargs;
        std::vector<int64_t> rlens((size_t)n_real, 1);
        for (int k = 0; k < n_real; ++k)
          rargs.push_back(b.param(Type::scalar()));
        KernelSite s;
        const uint8_t mode =
            DensityMode::all_active((uint8_t)n_real, false).byte();
        expect_true(std::string(label) + " bind",
                    bind_kernel_site(op, mode, rlens, 1, idata, nullptr, &s));
        const uint32_t sid = (uint32_t)b.module().sites.size();
        b.module().sites.push_back(std::move(s));
        b.target_add(b.call_kernel(sid, rargs, {Type::scalar()})[0]);
      });
      const int inlined =
          pass_inline_stdlib_densities(p.m, p.fn, PassOptions{});
      expect_count(std::string(label) + " inlined", inlined, 1);
      AdResult ad = build_reverse_ad(p.m, p.fn);
      lower_to_core(p.m);
      InterpRunner r(p.m, ad, p.fn);
      std::string msg;
      try {
        r.forward(xvals.data());
      } catch (const std::domain_error& e) {
        msg = e.what();
      }
      expect_true(
          std::string(label) + " got='" + msg + "' want='" + expect_exact + "'",
          msg == expect_exact);
    };
    check_inline_msg(OP_POISSON_LPMF, {-17}, 1, {1.0},
                     "poisson_lpmf: Random variable is -17, but must be >= 0!",
                     "inline_poisson_neg17");
    check_inline_msg(
        OP_POISSON_LPMF, {std::numeric_limits<int32_t>::min()}, 1, {1.0},
        "poisson_lpmf: Random variable is -2147483648, but must be >= 0!",
        "inline_poisson_intmin");
    check_inline_msg(OP_BETA_BINOMIAL_LPMF, binom_idata({0}, {-17}, 3), 2,
                     {1.0, 1.0},
                     "beta_binomial_lpmf: Population size parameter is -17, "
                     "but must be >= 0!",
                     "inline_beta_binomial_neg17");
    // Runtime-outcome scalar inlining path (OP_RUNTIME_INT_DENSITY),
    // covering both -17 and INT_MIN with exact full error messages.
    auto check_rt_inline_msg =
        [&](double y_val, const std::string& expect_exact, const char* label) {
          Prog p = build([&](Builder& b) {
            const ValueId y_rt = b.constant(y_val);
            const ValueId lam = b.param(Type::scalar());
            KernelSite inner;
            const uint8_t mode = DensityMode::all_active(1, false).byte();
            expect_true(std::string(label) + " bind inner",
                        bind_kernel_site(OP_POISSON_LPMF, mode, {1}, 1, {0},
                                         nullptr, &inner));
            static const DensitySpec poisson{OP_POISSON_LPMF, 2, 1};
            auto payload = std::make_shared<RuntimeIntDensity>();
            payload->spec = &poisson;
            payload->name = "poisson_lpmf";
            RuntimeIntDensity::Argument y, lambda;
            y.integer = y.scalar = true;
            y.len = 1;
            lambda.scalar = true;
            payload->arguments = {y, lambda};
            payload->kernel = find_kernel(OP_POISSON_LPMF);
            payload->is_planned = true;
            payload->variant = mode;
            payload->idata = {0};
            payload->slots = {{0, 0}};
            KernelSite rt;
            rt.opcode = OP_RUNTIME_INT_DENSITY;
            rt.n_in = 2;
            rt.variant = mode;
            rt.forward = find_kernel(OP_RUNTIME_INT_DENSITY)->forward;
            rt.backward = runtime_int_density_bwd;
            rt.scratch_len = inner.scratch_len;
            rt.in_len[0] = 1;
            rt.in_len[1] = 1;
            rt.out_len = 1;
            rt.udata = std::move(payload);
            const uint32_t sid = (uint32_t)b.module().sites.size();
            b.module().sites.push_back(std::move(rt));
            b.target_add(b.call_kernel(sid, {y_rt, lam}, {Type::scalar()})[0]);
          });
          const int inlined =
              pass_inline_stdlib_densities(p.m, p.fn, PassOptions{});
          expect_count(std::string(label) + " inlined", inlined, 1);
          AdResult ad = build_reverse_ad(p.m, p.fn);
          lower_to_core(p.m);
          InterpRunner r(p.m, ad, p.fn);
          std::string msg;
          try {
            const double x[1] = {1.0};
            r.forward(x);
          } catch (const std::domain_error& e) {
            msg = e.what();
          }
          expect_true(std::string(label) + " got='" + msg + "' want='" +
                          expect_exact + "'",
                      msg == expect_exact);
        };
    check_rt_inline_msg(
        -17.0, "poisson_lpmf: Random variable is -17, but must be >= 0!",
        "rt_inline_neg17");
    check_rt_inline_msg(
        static_cast<double>(std::numeric_limits<int32_t>::min()),
        "poisson_lpmf: Random variable is -2147483648, but must be >= 0!",
        "rt_inline_intmin");
  }
}

void test_m4_vec_stdlib_semantics() {
  std::function<void(const Module&, RegionId,
                     const std::function<void(const ir::Op&)>&)>
      walk_ops = [&](const Module& m, RegionId r,
                     const std::function<void(const ir::Op&)>& fn) {
        for (OpId oi : m.region(r).ops) {
          const ir::Op op = m.op(oi);
          fn(op);
          for (int k = 0; k < op.n_regions; ++k)
            walk_ops(m, op.region_id(k), fn);
        }
      };

  // 1. Vectorized normal_lpdf(y_vec | mu_vec, sigma_scalar):
  //    - kForBlock set on body loop
  //    - exact Stan arg-order 1-based error index (idx1 for vector, 0 for
  //    scalar)
  //    - frame.lp untouched on reject
  //    - bitwise Interp == JIT parity
  {
    const Prog before = build([&](Builder& b) {
      const ValueId y = b.param(Type::vec(8), true, true);
      const ValueId mu = b.param(Type::vec(8), true, true);
      const ValueId sigma = b.param(Type::scalar(), true, true);
      // Prior contribution before density to verify frame.lp stays untouched on
      // reject.
      b.target_add(b.constant(42.0));
      KernelSite site;
      if (!bind_kernel_site(OP_NORMAL_LPDF, DensityMode{7, false, false}.byte(),
                            {8, 8, 1}, 1, {}, nullptr, &site))
        throw std::logic_error("missing normal_lpdf");
      site.adjoint_mask = 7u;
      const uint32_t sid = b.add_site(site);
      const ValueId lp =
          b.call_kernel(sid, {y, mu, sigma}, {Type::scalar()})[0];
      b.target_add(lp);
    });
    Prog after = before;
    PassOptions opt;
    const int n = pass_inline_stdlib_densities(after.m, after.fn, opt);
    expect_count("m4 normal vec inlined", n, 1);
    expect_count("m4 normal vec CallKernel", count(after, OpKind::CallKernel),
                 0);

    // Check at least one kForBlock For loop was emitted.
    int n_block_loops = 0;
    walk_ops(after.m, after.m.functions[after.fn].body, [&](const ir::Op& op) {
      if (op.kind == OpKind::For && (op.law & kForBlock)) ++n_block_loops;
    });
    expect_true("m4 normal vec has kForBlock", n_block_loops >= 1);

    // Valid point: parity against reference + bitwise Interp == JIT.
    const std::vector<double> valid_pt = {
        0.1, -0.5, 1.2, 0.3,  -1.1, 0.7, 0.0,  2.1,  // y[8]
        0.0, 0.2,  0.5, -0.3, 0.1,  0.4, -0.2, 1.0,  // mu[8]
        1.5                                          // sigma
    };
    check_parity("m4 normal vec", before, after, {valid_pt}, 1e-12, false);
    check_parity("m4 normal vec jit", before, after, {valid_pt}, 1e-12, true);
    check_parity("m4 normal vec interp==jit", after, after, {valid_pt}, 0.0,
                 true);

    // Competing multi-arg reject: y[2]=NaN (vector, 1-based idx=3) AND
    // sigma=-1.0 (scalar, idx=0). Stan order MUST report Random variable[3]!
    auto compiled = compile(after);
    std::vector<double> bad_both = valid_pt;
    bad_both[2] = std::numeric_limits<double>::quiet_NaN();
    bad_both[16] = -1.0;
    const Outcome ob = evaluate(*compiled, bad_both);
    expect_true("m4 normal competing reject throws", ob.threw);
    expect_true("m4 normal competing reject names Random variable[3]",
                ob.error.find("Random variable[3]") != std::string::npos);

    // Scalar arg reject: sigma=-1.0 only -> MUST NOT have "[1]"!
    std::vector<double> bad_sigma = valid_pt;
    bad_sigma[16] = -1.0;
    const Outcome os = evaluate(*compiled, bad_sigma);
    expect_true("m4 normal scalar reject throws", os.threw);
    expect_true("m4 normal scalar reject names Scale parameter without index",
                os.error.find("Scale parameter is ") != std::string::npos &&
                    os.error.find("Scale parameter[") == std::string::npos);
  }

  // 2. any_oos zero-adjoint + preserved prior gradient on lognormal_lpdf:
  //    y = [1.0, 0.0, 2.0, 1.5], mu = 2.0, sigma = 1.5, plus prior -0.5*mu^2.
  {
    const Prog before = build([&](Builder& b) {
      const ValueId y = b.param(Type::vec(4), true, true);
      const ValueId mu = b.param(Type::scalar(), true, true);
      const ValueId sigma = b.param(Type::scalar(), true, true);
      // Prior on mu: -0.5 * mu * mu -> d/dmu = -mu = -2.0.
      b.target_add(b.binary(BinaryOp::Mul, b.constant(-0.5),
                            b.unary(UnaryOp::Square, mu)));
      KernelSite site;
      if (!bind_kernel_site(OP_LOGNORMAL_LPDF,
                            DensityMode{7, false, false}.byte(), {4, 1, 1}, 1,
                            {}, nullptr, &site))
        throw std::logic_error("missing lognormal_lpdf");
      site.adjoint_mask = 7u;
      const uint32_t sid = b.add_site(site);
      b.target_add(b.call_kernel(sid, {y, mu, sigma}, {Type::scalar()})[0]);
    });
    Prog after = before;
    const int n =
        pass_inline_stdlib_densities(after.m, after.fn, PassOptions{});
    expect_count("m4 lognormal vec inlined", n, 1);

    const std::vector<double> oos_pt = {1.0, 0.0, 2.0, 1.5, 2.0, 1.5};
    auto compiled = compile(after);
    const Outcome oo = evaluate(*compiled, oos_pt);
    expect_true("m4 lognormal oos does not throw", !oo.threw);
    expect_true("m4 lognormal oos returns -inf",
                std::isinf(oo.lp) && oo.lp < 0.0);
    if (oo.grad.size() == oos_pt.size()) {
      for (int i = 0; i < 4; ++i)
        expect_true("m4 lognormal oos y grad is 0", oo.grad[(size_t)i] == 0.0);
      expect_true("m4 lognormal oos prior mu grad preserved (-2.0)",
                  std::abs(oo.grad[4] - (-2.0)) < 1e-12);
      expect_true("m4 lognormal oos sigma grad is 0", oo.grad[5] == 0.0);
    }
  }
}

void test_inline_value_returning_vec_stdlib() {
  std::function<void(const Module&, RegionId,
                     const std::function<void(const ir::Op&)>&)>
      walk_ops = [&](const Module& m, RegionId r,
                     const std::function<void(const ir::Op&)>& fn) {
        for (OpId oi : m.region(r).ops) {
          const ir::Op op = m.op(oi);
          fn(op);
          for (int k = 0; k < op.n_regions; ++k)
            walk_ops(m, op.region_id(k), fn);
        }
      };

  // 1. Value-returning bernoulli_lpmf(y | p_vec) inside log_sum_exp (mixture /
  //    capture-recapture pattern): inline + data check elim + data-partition
  //    on For(n_out == 1) + Interp/JIT parity + domain error ordering.
  {
    const std::vector<int32_t> y = {1, 0, 1, 0, 0, 1, 0, 1};
    const Prog before = build([&](Builder& b) {
      const ValueId omega = b.param(Type::scalar(), true, true);
      const ValueId p = b.param(Type::vec(8), true, true);
      KernelSite site;
      if (!bind_kernel_site(OP_BERNOULLI_LPMF,
                            DensityMode{1, false, false}.byte(), {8}, 1, y,
                            nullptr, &site))
        throw std::logic_error("missing bernoulli_lpmf");
      site.adjoint_mask = 1u;
      const uint32_t sid = b.add_site(site);
      const ValueId ll = b.call_kernel(sid, {p}, {Type::scalar()})[0];
      const ValueId a =
          b.binary(BinaryOp::Add, b.unary(UnaryOp::Log, omega), ll);
      const ValueId b0 = b.unary(UnaryOp::Log1m, omega);
      b.target_add(b.binary(BinaryOp::LogSumExp, a, b0));
    });
    Prog after = before;
    PassOptions opt;
    const int n = pass_inline_stdlib_densities(after.m, after.fn, opt);
    expect_count("val-vec bernoulli inlined", n, 1);
    expect_count("val-vec bernoulli CallKernel",
                 count(after, OpKind::CallKernel), 0);
    int n_carried_for = 0;
    walk_ops(after.m, after.m.functions[after.fn].body, [&](const ir::Op& op) {
      if (op.kind == OpKind::For && op.n_out == 2) ++n_carried_for;
    });
    expect_true("val-vec bernoulli emitted TwoSum carried For",
                n_carried_for >= 1);

    // Run downstream prep-time hoist + data-partitioning on the carried loop.
    pass_loop_data_hoist_and_spec(after.m, after.fn, opt);
    pass_const_fold_and_licm(after.m, after.fn, opt);
    pass_dce_and_cleanup(after.m, after.fn);
    const int n_part = pass_partition_data_select_loops(after.m, after.fn, opt);
    expect_true("val-vec bernoulli partitioned", n_part >= 1);

    const std::vector<double> pt = {0.6,  0.2, 0.8, 0.35, 0.7,
                                    0.15, 0.9, 0.4, 0.55};
    check_parity("val-vec bernoulli lse", before, after, {pt}, 1e-12, false);
    check_parity("val-vec bernoulli lse jit", before, after, {pt}, 1e-12, true);
    check_parity("val-vec bernoulli lse interp==jit", after, after, {pt}, 0.0,
                 true);

    // Domain rejection on p[3] (1-based index 4).
    auto compiled = compile(after);
    std::vector<double> bad_p = pt;
    bad_p[1 + 3] = 1.5;
    const Outcome ob = evaluate(*compiled, bad_p);
    expect_true("val-vec bernoulli reject throws", ob.threw);
    expect_true("val-vec bernoulli reject names Probability parameter[4]",
                ob.error.find("Probability parameter[4]") != std::string::npos);
  }

  // 2. Value-returning bernoulli_lpmf(y | p_scalar) inside log_sum_exp:
  //    data-partitioning + fold_carried_add_invariant_loops collapses both
  //    y==1 and y==0 loops to O(1) (zero For loops remaining).
  {
    const std::vector<int32_t> y = {1, 0, 0, 1, 0, 1, 0, 0, 1, 0, 0, 1};
    const Prog before = build([&](Builder& b) {
      const ValueId omega = b.param(Type::scalar(), true, true);
      const ValueId p = b.param(Type::scalar(), true, true);
      KernelSite site;
      if (!bind_kernel_site(OP_BERNOULLI_LPMF,
                            DensityMode{1, false, false}.byte(), {1}, 1, y,
                            nullptr, &site))
        throw std::logic_error("missing bernoulli_lpmf");
      site.adjoint_mask = 1u;
      const uint32_t sid = b.add_site(site);
      const ValueId ll = b.call_kernel(sid, {p}, {Type::scalar()})[0];
      const ValueId a =
          b.binary(BinaryOp::Add, b.unary(UnaryOp::Log, omega), ll);
      const ValueId b0 = b.unary(UnaryOp::Log1m, omega);
      b.target_add(b.binary(BinaryOp::LogSumExp, a, b0));
    });
    Prog after = before;
    PassOptions opt;
    expect_count("val-vec scalar-p bernoulli inlined",
                 pass_inline_stdlib_densities(after.m, after.fn, opt), 1);
    pass_loop_data_hoist_and_spec(after.m, after.fn, opt);
    pass_const_fold_and_licm(after.m, after.fn, opt);
    pass_dce_and_cleanup(after.m, after.fn);
    pass_partition_data_select_loops(after.m, after.fn, opt);
    pass_const_fold_and_licm(after.m, after.fn, opt);
    pass_fold_loop_target_terms(after.m, after.fn, opt);
    pass_dce_and_cleanup(after.m, after.fn);

    expect_count("val-vec scalar-p bernoulli O(1) zero For loops",
                 count(after, OpKind::For), 0);
    const std::vector<double> pt = {0.4, 0.65};
    check_parity("val-vec scalar-p bernoulli", before, after, {pt}, 1e-12,
                 false);
    check_parity("val-vec scalar-p bernoulli jit", before, after, {pt}, 1e-12,
                 true);
  }

  // 3. Value-returning outside-support (any_oos) on lognormal_lpdf feeding
  //    log_sum_exp: when y contains 0.0, Loop 2 MUST NOT execute in fwd or bwd,
  //    so log_sum_exp(-inf, log(0.3)) == log(0.3) with exact 0.0 density grads
  //    and preserved prior gradient (-mu = -2.0).
  {
    const Prog before = build([&](Builder& b) {
      const ValueId y = b.param(Type::vec(4), true, true);
      const ValueId mu = b.param(Type::scalar(), true, true);
      const ValueId sigma = b.param(Type::scalar(), true, true);
      // Prior on mu: -0.5 * mu^2 -> d/dmu = -mu.
      b.target_add(b.binary(BinaryOp::Mul, b.constant(-0.5),
                            b.unary(UnaryOp::Square, mu)));
      KernelSite site;
      if (!bind_kernel_site(OP_LOGNORMAL_LPDF,
                            DensityMode{7, false, false}.byte(), {4, 1, 1}, 1,
                            {}, nullptr, &site))
        throw std::logic_error("missing lognormal_lpdf");
      site.adjoint_mask = 7u;
      const uint32_t sid = b.add_site(site);
      const ValueId ll =
          b.call_kernel(sid, {y, mu, sigma}, {Type::scalar()})[0];
      b.target_add(
          b.binary(BinaryOp::LogSumExp, ll, b.constant(std::log(0.3))));
    });
    Prog after = before;
    expect_count("val-vec lognormal inlined",
                 pass_inline_stdlib_densities(after.m, after.fn, PassOptions{}),
                 1);
    expect_count("val-vec lognormal CallKernel",
                 count(after, OpKind::CallKernel), 0);

    // Valid in-support point.
    const std::vector<double> in_pt = {1.0, 0.5, 2.0, 1.5, 2.0, 1.5};
    check_parity("val-vec lognormal in-support", before, after, {in_pt}, 1e-12,
                 false);
    check_parity("val-vec lognormal in-support jit", before, after, {in_pt},
                 1e-12, true);

    // Out-of-support point (y[1] == 0.0): must yield finite -0.5*4 + log(0.3)
    // with exact 0.0 grads on y and sigma, and exact -2.0 grad on mu!
    const std::vector<double> oos_pt = {1.0, 0.0, 2.0, 1.5, 2.0, 1.5};
    for (bool jit : {false, true}) {
      auto compiled = compile(after, jit);
      const Outcome out = evaluate(*compiled, oos_pt);
      const std::string tag =
          jit ? "val-vec lognormal oos jit" : "val-vec lognormal oos interp";
      expect_true(tag + " no throw", !out.threw);
      expect_true(tag + " lp",
                  std::abs(out.lp - (-2.0 + std::log(0.3))) < 1e-12);
      expect_true(tag + " y[0..3] grads exact 0",
                  out.grad[0] == 0.0 && out.grad[1] == 0.0 &&
                      out.grad[2] == 0.0 && out.grad[3] == 0.0);
      expect_true(tag + " mu prior grad",
                  std::abs(out.grad[4] - (-2.0)) < 1e-12);
      expect_true(tag + " sigma grad exact 0", out.grad[5] == 0.0);
    }
  }

  // 4. Domain rejection ordering on value-returning normal_lpdf inside
  //    log_sum_exp (competing vector y[2]=NaN vs scalar sigma=-1.0).
  {
    const Prog before = build([&](Builder& b) {
      const ValueId y = b.param(Type::vec(6), true, true);
      const ValueId mu = b.param(Type::vec(6), true, true);
      const ValueId sigma = b.param(Type::scalar(), true, true);
      KernelSite site;
      if (!bind_kernel_site(OP_NORMAL_LPDF, DensityMode{7, false, false}.byte(),
                            {6, 6, 1}, 1, {}, nullptr, &site))
        throw std::logic_error("missing normal_lpdf");
      site.adjoint_mask = 7u;
      const uint32_t sid = b.add_site(site);
      const ValueId ll =
          b.call_kernel(sid, {y, mu, sigma}, {Type::scalar()})[0];
      b.target_add(b.binary(BinaryOp::LogSumExp, ll, b.constant(-1.0)));
    });
    Prog after = before;
    PassOptions opt;
    expect_count("val-vec normal inlined",
                 pass_inline_stdlib_densities(after.m, after.fn, opt), 1);
    expect_count("val-vec normal CallKernel", count(after, OpKind::CallKernel),
                 0);

    const std::vector<double> valid_pt = {
        0.1, -0.5, 1.2, 0.3,  -1.1, 0.7,  // y[6]
        0.0, 0.2,  0.5, -0.3, 0.1,  0.4,  // mu[6]
        1.5                               // sigma
    };
    check_parity("val-vec normal lse", before, after, {valid_pt}, 1e-12, false);
    check_parity("val-vec normal lse jit", before, after, {valid_pt}, 1e-12,
                 true);

    auto compiled = compile(after);
    std::vector<double> bad_both = valid_pt;
    bad_both[2] = std::numeric_limits<double>::quiet_NaN();
    bad_both[12] = -1.0;
    const Outcome ob = evaluate(*compiled, bad_both);
    expect_true("val-vec normal competing reject throws", ob.threw);
    expect_true("val-vec normal competing reject names Random variable[3]",
                ob.error.find("Random variable[3]") != std::string::npos);

    std::vector<double> bad_sigma = valid_pt;
    bad_sigma[12] = -1.0;
    const Outcome os = evaluate(*compiled, bad_sigma);
    expect_true("val-vec normal scalar reject throws", os.threw);
    expect_true("val-vec normal scalar reject names Scale parameter",
                os.error.find("Scale parameter is ") != std::string::npos &&
                    os.error.find("Scale parameter[") == std::string::npos);
  }

  // 5. Elementwise OP_BERNOULLI_LPMF (both all-zero y and mixed-y N=64):
  //    parity, boundary probabilities (0/0-free grads), and domain rejection.
  {
    std::vector<int32_t> y_mix(64);
    for (int i = 0; i < 64; ++i) y_mix[(size_t)i] = (i % 3 == 0) ? 1 : 0;
    const Prog before = build([&](Builder& b) {
      const ValueId p = b.param(Type::vec(64), true, true);
      KernelSite site;
      if (!bind_kernel_site(OP_BERNOULLI_LPMF,
                            (uint8_t)(DensityMode{1, false, false}.byte() |
                                      DensityMode::kElementwiseBit),
                            {64}, 64, y_mix, nullptr, &site))
        throw std::logic_error("missing elementwise bernoulli_lpmf");
      site.adjoint_mask = 1u;
      const uint32_t sid = b.add_site(site);
      const ValueId ev = b.call_kernel(sid, {p}, {Type::vec(64)})[0];
      b.target_add(b.reduce(ReduceOp::Sum, ev));
    });
    Prog after = before;
    expect_count("elem-vec bernoulli inlined",
                 pass_inline_stdlib_densities(after.m, after.fn, PassOptions{}),
                 1);
    expect_count("elem-vec bernoulli CallKernel",
                 count(after, OpKind::CallKernel), 0);

    std::vector<double> pt(64);
    for (int i = 0; i < 64; ++i) pt[(size_t)i] = 0.1 + 0.8 * ((double)i / 63.0);
    // Boundary probabilities: p[0]=1.0 (y[0]=1) and p[1]=0.0 (y[1]=0).
    pt[0] = 1.0;
    pt[1] = 0.0;
    check_parity("elem-vec bernoulli boundary", before, after, {pt}, 1e-12,
                 false);
    check_parity("elem-vec bernoulli boundary jit", before, after, {pt}, 1e-12,
                 true);

    auto compiled = compile(after);
    std::vector<double> bad_p = pt;
    bad_p[5] = -0.1;
    const Outcome ob = evaluate(*compiled, bad_p);
    expect_true("elem-vec bernoulli reject throws", ob.threw);
    expect_true(
        "elem-vec bernoulli reject uses scalar diagnostic shape",
        ob.error.find("Probability parameter is ") != std::string::npos &&
            ob.error.find("Probability parameter[") == std::string::npos);
  }

  // 6. Elementwise OP_BERNOULLI_LPMF guards (Codex R1 #4 & #5): invalid y
  //    (not in {0, 1}) and mixed y with a broadcast scalar p (len(p) == 1)
  //    skip the vector form and inline as a loop of scalar calls.
  {
    std::vector<int32_t> y_bad(64, 0);
    y_bad[3] = 2;
    Prog prog_bad_y = build([&](Builder& b) {
      const ValueId p = b.param(Type::vec(64), true, true);
      KernelSite site;
      if (!bind_kernel_site(OP_BERNOULLI_LPMF,
                            (uint8_t)(DensityMode{1, false, false}.byte() |
                                      DensityMode::kElementwiseBit),
                            {64}, 64, y_bad, nullptr, &site))
        throw std::logic_error("missing elementwise bernoulli_lpmf");
      site.adjoint_mask = 1u;
      const uint32_t sid = b.add_site(site);
      const ValueId ev = b.call_kernel(sid, {p}, {Type::vec(64)})[0];
      b.target_add(b.reduce(ReduceOp::Sum, ev));
    });
    expect_count("elem-vec bernoulli invalid y inlined as scalar calls",
                 pass_inline_stdlib_densities(prog_bad_y.m, prog_bad_y.fn,
                                              PassOptions{}),
                 1);
    expect_count("elem-vec bernoulli invalid y CallKernel removed",
                 count(prog_bad_y, OpKind::CallKernel), 0);

    std::vector<int32_t> y_mix(64);
    for (int i = 0; i < 64; ++i) y_mix[(size_t)i] = i & 1;
    Prog prog_scalar_p = build([&](Builder& b) {
      const ValueId p = b.param(Type::scalar(), true, true);
      KernelSite site;
      if (!bind_kernel_site(OP_BERNOULLI_LPMF,
                            (uint8_t)(DensityMode{1, false, false}.byte() |
                                      DensityMode::kElementwiseBit),
                            {1}, 64, y_mix, nullptr, &site))
        throw std::logic_error("missing elementwise bernoulli_lpmf");
      site.adjoint_mask = 1u;
      const uint32_t sid = b.add_site(site);
      const ValueId ev = b.call_kernel(sid, {p}, {Type::vec(64)})[0];
      b.target_add(b.reduce(ReduceOp::Sum, ev));
    });
    expect_count("elem-vec bernoulli mixed-y scalar-p inlined as scalar calls",
                 pass_inline_stdlib_densities(prog_scalar_p.m, prog_scalar_p.fn,
                                              PassOptions{}),
                 1);
  }

  // 7. Compensated Knuth TwoSum accuracy on N=4096 value-returning
  //    std_normal_lpdf with y[0] = 2^27 (Codex R1 #2):
  //    Plain summation rounds away ~3,764 log units; TwoSum retains the full
  //    normalizing sum to < 1e-9 (interp + JIT).
  {
    constexpr int N = 4096;
    const Prog before = build([&](Builder& b) {
      const ValueId y = b.param(Type::vec(N), true, true);
      KernelSite site;
      if (!bind_kernel_site(OP_STD_NORMAL_LPDF,
                            DensityMode{1, false, false}.byte(), {N}, 1, {},
                            nullptr, &site))
        throw std::logic_error("missing std_normal_lpdf");
      site.adjoint_mask = 1u;
      const uint32_t sid = b.add_site(site);
      const ValueId ll = b.call_kernel(sid, {y}, {Type::scalar()})[0];
      // Value-returning use: add 0.0 before TargetAdd so it is not direct-TA.
      b.target_add(b.binary(BinaryOp::Add, ll, b.constant(0.0)));
    });
    Prog after = before;
    expect_count("val-vec std_normal_lpdf N=4096 inlined",
                 pass_inline_stdlib_densities(after.m, after.fn, PassOptions{}),
                 1);
    expect_count("val-vec std_normal_lpdf N=4096 CallKernel",
                 count(after, OpKind::CallKernel), 0);

    std::vector<double> pt((size_t)N, 0.0);
    pt[0] = std::ldexp(1.0, 27);  // 2^27 => -0.5 * y[0]^2 = -2^53
    const double exact_lp =
        -0.5 * pt[0] * pt[0] -
        0.5 * (double)N * std::log(2.0 * 3.14159265358979323846);
    for (bool jit : {false, true}) {
      auto compiled = compile(after, jit);
      const Outcome out = evaluate(*compiled, pt);
      const std::string tag = jit ? "val-vec std_normal_lpdf 2^27 jit"
                                  : "val-vec std_normal_lpdf 2^27 interp";
      expect_true(tag + " no throw", !out.threw);
      expect_true(tag + " compensated lp within 1e-9",
                  std::abs(out.lp - exact_lp) < 1e-9);
      expect_true(tag + " y[0] grad exact -2^27", out.grad[0] == -pt[0]);
      expect_true(tag + " y[1] grad exact 0", out.grad[1] == 0.0);
    }
  }

  // 8. Partitioned 2-carried Knuth TwoSum loop over [2^54, -2^54, 1, -1] with
  //    alternating Stage::Data predicates (Codex R1 #2/#3b):
  //    Splitting threads (sum, comp) across the two halves and yields exact
  //    0.0.
  {
    const Prog before = build([&](Builder& b) {
      const ValueId x = b.param(Type::vec(4), true, true);
      const ValueId flag = b.constant_ivec({1, 0, 1, 0});
      std::vector<ValueId> outs = b.for_loop(
          b.constant_i32(0), b.constant_i32(3),
          {b.constant(0.0), b.constant(0.0)},
          [&](ValueId iv,
              const std::vector<ValueId>& carried) -> std::vector<ValueId> {
            const ValueId f = b.emit1(OpKind::Extract, 0, {flag, iv},
                                      Type::scalar(Elem::I32));
            const ValueId cond = b.cmp(CmpOp::Eq, f, b.constant_i32(1));
            const ValueId xi_raw =
                b.emit1(OpKind::Extract, 0, {x, iv}, Type::scalar(Elem::F64));
            const ValueId xi =
                b.binary(BinaryOp::Fmin,
                         b.binary(BinaryOp::Fmax, xi_raw, b.constant(-1e20)),
                         b.constant(1e20));
            // Heavy op gated by Stage::Data cond so partition triggers.
            const ValueId a = b.binary(BinaryOp::Add, xi,
                                       b.unary(UnaryOp::Log, b.constant(1.0)));
            const ValueId c = b.binary(
                BinaryOp::Add, xi, b.unary(UnaryOp::Log1m, b.constant(0.0)));
            const ValueId term = b.select(cond, a, c);
            const ValueId s = b.binary(BinaryOp::Add, carried[0], term);
            const ValueId v = b.binary(BinaryOp::Sub, s, carried[0]);
            const ValueId e = b.binary(BinaryOp::Add,
                                       b.binary(BinaryOp::Sub, carried[0],
                                                b.binary(BinaryOp::Sub, s, v)),
                                       b.binary(BinaryOp::Sub, term, v));
            const ValueId fin =
                b.cmp(CmpOp::Lt, b.unary(UnaryOp::Fabs, s),
                      b.constant(std::numeric_limits<double>::infinity()));
            const ValueId e_safe = b.select(fin, e, b.constant(0.0));
            const ValueId nc = b.binary(BinaryOp::Add, carried[1], e_safe);
            return {s, nc};
          });
      b.target_add(b.binary(BinaryOp::Add, outs[0], outs[1]));
    });
    Prog after = before;
    const int n_part =
        pass_partition_data_select_loops(after.m, after.fn, PassOptions{});
    expect_true("partitioned TwoSum loop split", n_part >= 1);
    const double big = std::ldexp(1.0, 54);
    const std::vector<double> pt = {big, -big, 1.0, -1.0};
    for (bool jit : {false, true}) {
      auto compiled = compile(after, jit);
      const Outcome out = evaluate(*compiled, pt);
      const std::string tag = jit ? "partitioned TwoSum cancellation jit"
                                  : "partitioned TwoSum cancellation interp";
      expect_true(tag + " no throw", !out.threw);
      expect_true(tag + " exact 0.0", out.lp == 0.0);
      for (int k = 0; k < 4; ++k)
        expect_true(tag + " unit grad", out.grad[(size_t)k] == 1.0);
    }
  }
}

// Elementwise bernoulli_lpmf after pass_inline_stdlib_densities, held to
// Stan Math instead of to the program before the pass. pass_reroll_densities
// makes an elementwise call from a loop of scalar calls, so the reference is
// one scalar Stan Math call per lane, summed in lane order: the value, the
// gradient and the first error message must all match it.
struct StanBernoulli {
  bool threw = false;
  std::string error;
  double lp = 0;
  std::vector<double> grad;
};

template <bool Propto>
StanBernoulli stan_bernoulli_lanes(const std::vector<int32_t>& y,
                                   const std::vector<double>& p) {
  using stan::math::var;
  StanBernoulli o;
  o.grad.assign(p.size(), 0.0);
  try {
    std::vector<var> pv(p.begin(), p.end());
    var total = 0.0;
    for (size_t i = 0; i < y.size(); ++i)
      total += stan::math::bernoulli_lpmf<Propto>((int)y[i],
                                                  pv[p.size() == 1 ? 0 : i]);
    total.grad();
    o.lp = total.val();
    for (size_t k = 0; k < p.size(); ++k) o.grad[k] = pv[k].adj();
  } catch (const std::exception& e) {
    o.threw = true;
    o.error = e.what();
  }
  stan::math::recover_memory();
  return o;
}

StanBernoulli stan_bernoulli_lanes(bool propto, const std::vector<int32_t>& y,
                                   const std::vector<double>& p) {
  return propto ? stan_bernoulli_lanes<true>(y, p)
                : stan_bernoulli_lanes<false>(y, p);
}

// target += sum(bernoulli_lpmf elementwise(y | p)), with p a parameter of
// length p_len (1 broadcasts p to every lane).
Prog build_elementwise_bernoulli(const std::vector<int32_t>& y, int64_t p_len,
                                 bool propto) {
  const int64_t n = (int64_t)y.size();
  return build([&](Builder& b) {
    const ValueId p =
        b.param(p_len == 1 ? Type::scalar() : Type::vec(p_len), true, true);
    KernelSite site;
    if (!bind_kernel_site(OP_BERNOULLI_LPMF,
                          DensityMode{1, true, propto}.byte(), {p_len}, n, y,
                          nullptr, &site))
      throw std::logic_error("missing elementwise bernoulli_lpmf");
    site.adjoint_mask = 1u;
    const uint32_t sid = b.add_site(site);
    const ValueId ev = b.call_kernel(sid, {p}, {Type::vec(n)})[0];
    b.target_add(b.reduce(ReduceOp::Sum, ev));
  });
}

// The inlined program, interpreted and native, against Stan Math at each
// point.
void check_bernoulli_against_stan(const std::string& name,
                                  const std::vector<int32_t>& y, int64_t p_len,
                                  bool propto,
                                  const std::vector<std::vector<double>>& pts) {
  const Prog before = build_elementwise_bernoulli(y, p_len, propto);
  Prog after = before;
  expect_count(name + " inlined",
               pass_inline_stdlib_densities(after.m, after.fn, PassOptions{}),
               1);
  expect_count(name + " CallKernel removed", count(after, OpKind::CallKernel),
               0);
  for (bool jit : {false, true}) {
    bool ran = false;
    auto compiled = compile(after, jit, &ran);
    if (jit && jit_available()) expect_true(name + " runs generated code", ran);
    for (size_t k = 0; k < pts.size(); ++k) {
      const std::string at =
          name + (jit ? " jit" : " interp") + " point " + std::to_string(k);
      const StanBernoulli want = stan_bernoulli_lanes(propto, y, pts[k]);
      const Outcome got = evaluate(*compiled, pts[k]);
      expect_true(at + " throws as Stan does", got.threw == want.threw);
      expect_true(at + " double throws as Stan does",
                  got.threw_double == want.threw);
      if (want.threw) {
        if (got.error.find(want.error) == std::string::npos ||
            got.error_double.find(want.error) == std::string::npos) {
          ++failures;
          std::printf("FAIL %s error: '%s' / '%s', want '%s'\n", at.c_str(),
                      got.error.c_str(), got.error_double.c_str(),
                      want.error.c_str());
        }
        continue;
      }
      if (got.threw || got.threw_double) {
        std::printf("note: %s: %s / %s\n", at.c_str(), got.error.c_str(),
                    got.error_double.c_str());
        continue;
      }
      expect_match(at + " lp", got.lp, want.lp, 1e-12);
      expect_match(at + " lp_double", got.lp_double, want.lp, 1e-12);
      if (std::isinf(want.lp))
        expect_true(at + " lp is -inf",
                    got.lp == -kInf && got.lp_double == -kInf);
      for (size_t i = 0; i < want.grad.size(); ++i)
        expect_match(at + " grad[" + std::to_string(i) + "]", got.grad[i],
                     want.grad[i], 1e-12);
    }
  }
}

void test_inline_elementwise_bernoulli_stan_oracle() {
  constexpr int N = 64;
  // Mixed outcomes. Lanes 0-3 hold the endpoint cases: p[0] = 0 with y = 0
  // and p[1] = 1 with y = 1 are finite; p[2] = 0 with y = 1 and p[3] = 1
  // with y = 0 are -inf (point 1 only).
  std::vector<int32_t> y(N);
  for (int i = 0; i < N; ++i) y[(size_t)i] = (i % 3 == 0) ? 1 : 0;
  y[0] = 0;
  y[1] = 1;
  y[2] = 1;
  y[3] = 0;
  std::vector<double> interior(N);
  for (int i = 0; i < N; ++i)
    interior[(size_t)i] = 0.05 + 0.9 * ((double)i / (N - 1));
  std::vector<double> endpoints = interior;
  endpoints[0] = 0.0;
  endpoints[1] = 1.0;
  std::vector<double> neg_inf = endpoints;
  neg_inf[2] = 0.0;
  neg_inf[3] = 1.0;

  // The -inf points are -inf in Stan Math too, so the checks above pin them.
  for (bool propto : {false, true}) {
    expect_true("stan elem bernoulli oracle: vec p endpoints are -inf",
                stan_bernoulli_lanes(propto, y, neg_inf).lp == -kInf);
    expect_true("stan elem bernoulli oracle: scalar p = 0 is -inf",
                stan_bernoulli_lanes(propto, y, {0.0}).lp == -kInf);
    expect_true("stan elem bernoulli oracle: scalar p = 1 is -inf",
                stan_bernoulli_lanes(propto, y, {1.0}).lp == -kInf);
  }

  const std::vector<int32_t> zeros(N, 0), ones(N, 1);
  for (bool propto : {false, true}) {
    const std::string pt = propto ? " propto" : "";
    check_bernoulli_against_stan("stan elem bernoulli N=64 vec p" + pt, y, N,
                                 propto, {interior, endpoints, neg_inf});
    // Broadcast: one p for all 64 lanes, interior and at both endpoints
    // (mixed y makes both endpoints -inf).
    check_bernoulli_against_stan("stan elem bernoulli N=64 scalar p" + pt, y, 1,
                                 propto, {{0.3}, {0.0}, {1.0}});
    check_bernoulli_against_stan("stan elem bernoulli N=64 y=0 scalar p" + pt,
                                 zeros, 1, propto, {{0.0}, {0.4}, {1.0}});
    check_bernoulli_against_stan("stan elem bernoulli N=64 y=1 scalar p" + pt,
                                 ones, 1, propto, {{1.0}, {0.4}, {0.0}});
  }

  // Both y and p invalid. Each lane checks y before p, and the lanes run in
  // order, so the first lane with either error names it: y[10] = 2 wins
  // over p[10] = 1.5 or NaN, and over a bad p in a later lane, but a bad p
  // in an earlier lane wins over it.
  std::vector<int32_t> y_bad = y;
  y_bad[10] = 2;
  std::vector<double> same_lane = interior, same_lane_nan = interior,
                      p_later = interior, p_earlier = interior;
  same_lane[10] = 1.5;
  same_lane_nan[10] = kNaN;
  p_later[20] = 1.5;
  p_earlier[4] = 1.5;
  for (bool propto : {false, true})
    check_bernoulli_against_stan(
        std::string("stan elem bernoulli reject") + (propto ? " propto" : ""),
        y_bad, N, propto,
        {interior, same_lane, same_lane_nan, p_later, p_earlier});
  // Pin the messages themselves, so that a change to the oracle's order
  // cannot hide a change to ours.
  for (bool jit : {false, true}) {
    Prog prog = build_elementwise_bernoulli(y_bad, N, false);
    pass_inline_stdlib_densities(prog.m, prog.fn, PassOptions{});
    auto compiled = compile(prog, jit);
    const std::string tag =
        std::string("stan elem bernoulli reject") + (jit ? " jit" : "");
    for (const auto* pts : {&same_lane, &same_lane_nan, &p_later}) {
      const Outcome o = evaluate(*compiled, *pts);
      expect_true(
          tag + " y wins: names n",
          o.threw && o.error.find("n is 2") != std::string::npos &&
              o.error.find("Probability parameter") == std::string::npos);
    }
    const Outcome o = evaluate(*compiled, p_earlier);
    expect_true(
        tag + " earlier p wins: names Probability parameter",
        o.threw &&
            o.error.find("Probability parameter is 1.5") != std::string::npos &&
            o.error.find("n is") == std::string::npos);
  }
}

void test_grad_densities_codex_r1() {
  // 1. P1 #1: pass_hoist_loop_inv_div must NOT rewrite x / d when the quotient
  //    feeds a comparison / rejection check (e.g. 49.0 / 49.0 == 1.0 vs
  //    49.0 * (1 / 49.0) == 0.9999999999999999 < 1.0), while smooth
  //    TargetAdd-only uses ARE hoisted.
  {
    Prog cmp_prog = build([&](Builder& b) {
      const ValueId x = b.param(Type::vec(4), true, true);
      const ValueId d = b.param(Type::scalar(), true, true);
      b.for_loop(b.constant_i32(0), b.constant_i32(3), {},
                 [&](ValueId iv, const std::vector<ValueId>&) {
                   Type et = Type::scalar(Elem::F64);
                   et.flags = kStaticVar;
                   const ValueId xi =
                       b.emit1(OpKind::Extract, 0, {x, iv}, et, 0u, 0u, 0u);
                   const ValueId q = b.binary(BinaryOp::Div, xi, d);
                   const ValueId lt = b.cmp(CmpOp::Lt, q, b.constant(1.0));
                   b.if_else(
                       lt,
                       [&]() -> std::vector<ValueId> {
                         MessageSpec spec;
                         spec.error = MessageError::Domain;
                         spec.chunks = {"quotient < 1"};
                         b.message(OpKind::Reject, spec, {});
                         return {};
                       },
                       [&]() -> std::vector<ValueId> { return {}; });
                   b.target_add(q);
                   return std::vector<ValueId>{};
                 });
      const OpId loop_oi = b.module().region(b.current_region()).ops.back();
      b.module().or_op_law(loop_oi, kForBlock);
    });
    Prog after = cmp_prog;
    const int n = pass_hoist_loop_inv_div(after.m, after.fn);
    expect_count("codex r1 #1: cmp-used div NOT hoisted", n, 0);
    auto comp = compile(after, true);
    const Outcome out = evaluate(*comp, {49.0, 49.0, 49.0, 49.0, 49.0});
    expect_true("codex r1 #1: 49/49 does not reject", !out.threw);
    expect_true("codex r1 #1: 49/49 lp == 4", std::fabs(out.lp - 4.0) < 1e-12);
  }
  // 1b. Codex R2 P1: target += log(1 - x[i] / d) at x[i] = d = 49 must keep
  //     exact -inf (not rewrite to 49 * (1/49) = 0.9999999999999999 -> -36.74).
  {
    Prog log_pole = build([&](Builder& b) {
      const ValueId x = b.param(Type::vec(4), true, true);
      const ValueId d = b.param(Type::scalar(), true, true);
      b.for_loop(b.constant_i32(0), b.constant_i32(3), {},
                 [&](ValueId iv, const std::vector<ValueId>&) {
                   Type et = Type::scalar(Elem::F64);
                   et.flags = kStaticVar;
                   const ValueId xi =
                       b.emit1(OpKind::Extract, 0, {x, iv}, et, 0u, 0u, 0u);
                   const ValueId q = b.binary(BinaryOp::Div, xi, d);
                   const ValueId one_m_q =
                       b.binary(BinaryOp::Sub, b.constant(1.0), q);
                   b.target_add(b.unary(UnaryOp::Log, one_m_q));
                   return std::vector<ValueId>{};
                 });
      const OpId loop_oi = b.module().region(b.current_region()).ops.back();
      b.module().or_op_law(loop_oi, kForBlock);
    });
    Prog after = log_pole;
    const int n = pass_hoist_loop_inv_div(after.m, after.fn);
    expect_count("codex r2 #1: log(1 - x/d) NOT hoisted", n, 0);
    auto comp = compile(after, true);
    const Outcome out = evaluate(*comp, {49.0, 49.0, 49.0, 49.0, 49.0});
    expect_true("codex r2 #1: log(1 - 49/49) stays -inf",
                !out.threw && std::isinf(out.lp) && out.lp < 0.0);
  }
  {
    // exp overflows near 710: y / d and y * (1 / d) differ by one ULP at
    // this point, and only the quotient keeps 1e-308 * exp(.) finite.
    Prog exp_cliff = build([&](Builder& b) {
      const ValueId x = b.param(Type::vec(2), true, true);
      const ValueId d = b.param(Type::scalar(), true, true);
      b.for_loop(b.constant_i32(0), b.constant_i32(1), {},
                 [&](ValueId iv, const std::vector<ValueId>&) {
                   Type et = Type::scalar(Elem::F64);
                   et.flags = kStaticVar;
                   const ValueId xi =
                       b.emit1(OpKind::Extract, 0, {x, iv}, et, 0u, 0u, 0u);
                   const ValueId e =
                       b.unary(UnaryOp::Exp, b.binary(BinaryOp::Div, xi, d));
                   b.target_add(b.binary(BinaryOp::Mul, b.constant(1e-308), e));
                   return std::vector<ValueId>{};
                 });
      const OpId loop_oi = b.module().region(b.current_region()).ops.back();
      b.module().or_op_law(loop_oi, kForBlock);
    });
    Prog after = exp_cliff;
    const int n = pass_hoist_loop_inv_div(after.m, after.fn);
    expect_count("exp(x/d) NOT hoisted", n, 0);
    auto comp = compile(after, true);
    const Outcome out =
        evaluate(*comp, {1.0, 408.42642439962145, 0.575424586962251});
    expect_true("exp(x/d) at the overflow edge stays finite",
                !out.threw && std::isfinite(out.lp));
  }
  {
    Prog smooth_prog = build([&](Builder& b) {
      const ValueId y = b.param(Type::vec(4), true, true);
      const ValueId mu = b.param(Type::scalar(), true, true);
      const ValueId sigma = b.param(Type::scalar(), true, true);
      b.for_loop(b.constant_i32(0), b.constant_i32(3), {},
                 [&](ValueId iv, const std::vector<ValueId>&) {
                   Type et = Type::scalar(Elem::F64);
                   et.flags = kStaticVar;
                   const ValueId yi =
                       b.emit1(OpKind::Extract, 0, {y, iv}, et, 0u, 0u, 0u);
                   const ValueId z = b.binary(
                       BinaryOp::Div, b.binary(BinaryOp::Sub, yi, mu), sigma);
                   const ValueId z2 = b.unary(UnaryOp::Square, z);
                   b.target_add(b.binary(BinaryOp::Mul, b.constant(-0.5), z2));
                   return std::vector<ValueId>{};
                 });
      const OpId loop_oi = b.module().region(b.current_region()).ops.back();
      b.module().or_op_law(loop_oi, kForBlock);
    });
    Prog after = smooth_prog;
    const int n = pass_hoist_loop_inv_div(after.m, after.fn);
    expect_count("codex r1 #1: smooth TargetAdd div hoisted", n, 1);
    check_parity("codex r1 #1: smooth div parity", smooth_prog, after,
                 {{1.0, 2.0, 3.0, 4.0, 1.5, 2.5}}, 1e-12, true);
  }

  // 1c. A loop inside an If arm (the shape that unswitching leaves): the
  //     guard and the reciprocal go before the If, in the function's body,
  //     where ReverseAd lets the loop read them in a fused FwdBwd loop, so
  //     the joint gradient pushes nothing on the tape.
  {
    std::vector<double> y;
    for (int k = 0; k < 96; ++k) y.push_back(0.25 * k - 7.0);
    const Prog arm_prog = build(
        [&](Builder& b) {
          const ValueId th = b.param(Type::vec(2));
          const ValueId mu = b.extract(th, {i32(b, 0)});
          const ValueId sigma = b.extract(th, {i32(b, 1)});
          const ValueId yv = b.data(Type::vec(96), 0);
          b.if_else(
              b.cmp(CmpOp::Gt, sigma, b.constant(0.0)),
              [&]() -> std::vector<ValueId> {
                b.for_loop(
                    i32(b, 0), i32(b, 95), {},
                    [&](ValueId iv, const std::vector<ValueId>&) {
                      const ValueId z = b.binary(
                          BinaryOp::Div,
                          b.binary(BinaryOp::Sub, b.extract(yv, {iv}), mu),
                          sigma);
                      b.target_add(b.binary(BinaryOp::Mul, b.constant(-0.5),
                                            b.unary(UnaryOp::Square, z)));
                      return std::vector<ValueId>{};
                    });
                const OpId loop_oi =
                    b.module().region(b.current_region()).ops.back();
                b.module().or_op_law(loop_oi, kForBlock);
                return {};
              },
              [&]() -> std::vector<ValueId> { return {}; });
        },
        y);
    Prog after = arm_prog;
    const int n = pass_hoist_loop_inv_div(after.m, after.fn);
    expect_count("hoist in an If arm: hoisted", n, 1);
    const RegionId body = after.m.functions[after.fn].body;
    expect_count(
        "hoist in an If arm: reciprocal in the body",
        count_in(after.m, body, OpKind::Binary, (int)BinaryOp::Div, false), 1);
    expect_count(
        "hoist in an If arm: guard in the body",
        count_in(after.m, body, OpKind::Unary, (int)UnaryOp::Fabs, false), 1);
    check_parity("hoist in an If arm: parity", arm_prog, after,
                 {{0.3, 1.7}, {-1.0, 3.0}, {0.5, -1.0}}, 1e-12, true);
    Module joint = after.m;
    AdOptions jopt;
    jopt.joint = true;
    const AdResult ad = build_reverse_ad(joint, after.fn, jopt);
    expect_true("hoist in an If arm: joint gradient", ad.fwdbwd_fn != kNone);
    if (ad.fwdbwd_fn != kNone)
      expect_count("hoist in an If arm: fused loop tapes nothing",
                   count_in(joint, joint.functions[ad.fwdbwd_fn].body,
                            OpKind::TapePushF64, -1, true),
                   0);
  }

  // 2. P1 #2: BinaryOp::Lbeta with kMayThrow inside a potentially empty loop
  //    guarded by an in-loop reject must NOT hoist above the loop (even after
  //    prove_no_throw clears kMayThrow inside the loop body).
  {
    Prog lbeta_prog = build([&](Builder& b) {
      const ValueId r = b.param(Type::scalar(), true, true);
      const ValueId alpha = b.param(Type::scalar(), true, true);
      const ValueId pos = b.cmp(CmpOp::Gt, alpha, b.constant(0.0));
      const ValueId hi = b.select(pos, b.constant_i32(7), b.constant_i32(-1));
      b.for_loop(b.constant_i32(0), hi, {},
                 [&](ValueId /*iv*/, const std::vector<ValueId>&) {
                   const ValueId bad_r = b.cmp(CmpOp::Le, r, b.constant(0.0));
                   b.if_else(
                       bad_r,
                       [&]() -> std::vector<ValueId> {
                         MessageSpec spec;
                         spec.error = MessageError::Domain;
                         spec.chunks = {"r <= 0"};
                         b.message(OpKind::Reject, spec, {});
                         return {};
                       },
                       [&]() -> std::vector<ValueId> { return {}; });
                   const ValueId bad_a =
                       b.cmp(CmpOp::Le, alpha, b.constant(0.0));
                   b.if_else(
                       bad_a,
                       [&]() -> std::vector<ValueId> {
                         MessageSpec spec;
                         spec.error = MessageError::Domain;
                         spec.chunks = {"alpha <= 0"};
                         b.message(OpKind::Reject, spec, {});
                         return {};
                       },
                       [&]() -> std::vector<ValueId> { return {}; });
                   Type lt = Type::scalar(Elem::F64);
                   lt.flags = kStaticVar;
                   const ValueId lb =
                       b.emit1(OpKind::Binary, (uint16_t)BinaryOp::Lbeta,
                               {r, alpha}, lt, 0u, 0u, kMayThrow);
                   b.target_add(lb);
                   return std::vector<ValueId>{};
                 });
    });
    Prog after = lbeta_prog;
    run_stanlir_passes(after.m, after.fn, PassOptions{});
    for (bool jit : {false, true}) {
      auto comp = compile(after, jit);
      // alpha = -1 -> loop has 0 trips, must NOT throw!
      const Outcome empty = evaluate(*comp, {2.0, -1.0});
      expect_true("codex r1 #2: empty loop does not throw", !empty.threw);
      expect_true("codex r1 #2: empty loop lp == 0",
                  std::fabs(empty.lp) < 1e-12);
      // alpha = 3 -> loop runs 8 trips, finite result matching before.
      const Outcome ran = evaluate(*comp, {2.0, 3.0});
      expect_true("codex r1 #2: nonempty loop succeeds", !ran.threw);
      expect_true("codex r1 #2: nonempty loop lp",
                  std::fabs(ran.lp - 8.0 * std::log(1.0 / 12.0)) < 1e-12);
    }
  }

  // 2b. UnaryOp::Log1m with kMayThrow inside a loop guarded by an in-loop
  //     reject must NOT hoist above the loop/guard even after prove_no_throw
  //     clears kMayThrow inside the body (exercises both inactive 0-trip and
  //     active known-nonempty hoist paths, direct and nested inside an If),
  //     while a self-contained invariant If(x <= 1) { Log1m(x) } MAY hoist.
  {
    // (i) Inactive data `x` in a potentially empty loop: without
    // op_may_throw_at
    //     re-checking Log1m at the loop header, LICM hoists Log1m (and the
    //     nested If) out of the 0-trip loop and throws when x = 2.0, flag = -1.
    for (bool nested_if : {false, true}) {
      Prog log1m_prog = build([&](Builder& b) {
        b.module().data_pool.push_back(2.0);
        const ValueId x = b.data(Type::scalar(), 0);
        const ValueId flag = b.param(Type::scalar(), true, true);
        const ValueId run = b.cmp(CmpOp::Gt, flag, b.constant(0.0));
        const ValueId hi = b.select(run, b.constant_i32(3), b.constant_i32(-1));
        b.for_loop(
            b.constant_i32(0), hi, {},
            [&](ValueId /*iv*/, const std::vector<ValueId>&) {
              const ValueId bad_x = b.cmp(CmpOp::Gt, x, b.constant(1.0));
              b.if_else(
                  bad_x,
                  [&]() -> std::vector<ValueId> {
                    MessageSpec spec;
                    spec.error = MessageError::Domain;
                    spec.chunks = {"x > 1"};
                    b.message(OpKind::Reject, spec, {});
                    return {};
                  },
                  [&]() -> std::vector<ValueId> { return {}; });
              auto emit_log1m = [&]() {
                return b.emit1(OpKind::Unary, (uint16_t)UnaryOp::Log1m, {x},
                               Type::scalar(Elem::F64), 0u, 0u, kMayThrow);
              };
              if (nested_if) {
                const ValueId c = b.cmp(CmpOp::Gt, flag, b.constant(0.5));
                const ValueId r = b.if_else(
                    c, [&]() -> std::vector<ValueId> { return {emit_log1m()}; },
                    [&]() -> std::vector<ValueId> {
                      return {b.constant(0.0)};
                    })[0];
                b.target_add(r);
              } else {
                b.target_add(emit_log1m());
              }
              return std::vector<ValueId>{};
            });
      });
      Prog after = log1m_prog;
      run_stanlir_passes(after.m, after.fn, PassOptions{});
      const auto loop = find_op(after, OpKind::For);
      const std::string tag =
          nested_if ? "licm_log1m_inactive_nested" : "licm_log1m_inactive";
      expect_true(tag + ": loop exists", loop.has_value());
      if (loop) {
        const int in_loop = count_in(after.m, loop->region_id(0), OpKind::Unary,
                                     (int)UnaryOp::Log1m, true);
        const int total = count(after, OpKind::Unary, (int)UnaryOp::Log1m);
        expect_count(tag + ": zero Log1m outside loop", total - in_loop, 0);
      }
      for (bool jit : {false, true}) {
        auto comp = compile(after, jit);
        // x = 2.0 (data), flag = -1.0 -> 0-trip loop must NOT throw!
        const Outcome empty = evaluate(*comp, {-1.0});
        expect_true(tag + ": empty loop does not throw", !empty.threw);
        expect_true(tag + ": empty loop lp == 0", std::fabs(empty.lp) < 1e-12);
        // x = 2.0 (data), flag = 1.0 -> guarded 4-trip loop must throw!
        const Outcome rej = evaluate(*comp, {1.0});
        expect_true(tag + ": guarded loop rejects x = 2.0", rej.threw);
      }
    }

    // (ii) Active param `x` in a known-nonempty loop (runs_once == true) with
    //      a Print + Reject barrier before Log1m: must NOT hoist Log1m ahead
    //      of the Print/Reject guard (must throw "guard", not log1m's error).
    for (bool nested_if : {false, true}) {
      Prog log1m_prog = build([&](Builder& b) {
        const ValueId x = b.param(Type::scalar(), true, true);
        const ValueId flag = b.param(Type::scalar(), true, true);
        b.for_loop(
            b.constant_i32(0), b.constant_i32(3), {},
            [&](ValueId /*iv*/, const std::vector<ValueId>&) {
              b.print("step", {x});
              const ValueId bad_x = b.cmp(CmpOp::Gt, x, b.constant(1.0));
              b.if_else(
                  bad_x,
                  [&]() -> std::vector<ValueId> {
                    b.reject("guard_x_gt_1");
                    return {};
                  },
                  [&]() -> std::vector<ValueId> { return {}; });
              auto emit_log1m = [&]() {
                Type lt = Type::scalar(Elem::F64);
                lt.flags = kStaticVar;
                return b.emit1(OpKind::Unary, (uint16_t)UnaryOp::Log1m, {x}, lt,
                               0u, 0u, kMayThrow);
              };
              if (nested_if) {
                const ValueId c = b.cmp(CmpOp::Gt, flag, b.constant(0.5));
                const ValueId r = b.if_else(
                    c, [&]() -> std::vector<ValueId> { return {emit_log1m()}; },
                    [&]() -> std::vector<ValueId> {
                      return {b.constant(0.0)};
                    })[0];
                b.target_add(r);
              } else {
                b.target_add(emit_log1m());
              }
              return std::vector<ValueId>{};
            });
      });
      Prog after_licm = log1m_prog;
      // Directly exercise prove_no_throw -> Licm (before loop peeling) to
      // verify Licm itself never hoists Log1m past the in-loop Print/Reject
      // barrier even when runs_once == true and prove_no_throw clears
      // kMayThrow.
      pass_const_fold_and_licm(after_licm.m, after_licm.fn, PassOptions{});
      const auto loop = find_op(after_licm, OpKind::For);
      const std::string tag =
          nested_if ? "licm_log1m_active_nested" : "licm_log1m_active";
      expect_true(tag + ": loop exists", loop.has_value());
      if (loop) {
        const int in_loop = count_in(after_licm.m, loop->region_id(0),
                                     OpKind::Unary, (int)UnaryOp::Log1m, true);
        const int total = count(after_licm, OpKind::Unary, (int)UnaryOp::Log1m);
        expect_count(tag + ": zero Log1m outside loop", total - in_loop, 0);
      }
      Prog after = log1m_prog;
      run_stanlir_passes(after.m, after.fn, PassOptions{});
      for (bool jit : {false, true}) {
        auto comp = compile(after, jit);
        const Outcome rej = evaluate(*comp, {2.0, 1.0});
        expect_true(
            tag + ": throws guard message",
            rej.threw && rej.error.find("guard_x_gt_1") != std::string::npos);
        const Outcome ok = evaluate(*comp, {0.25, 1.0});
        expect_true(tag + ": valid loop succeeds", !ok.threw);
        expect_true(tag + ": valid loop lp",
                    std::fabs(ok.lp - 4.0 * std::log(0.75)) < 1e-12);
        expect_true(tag + ": valid loop grad[0]",
                    ok.grad.size() == 2 &&
                        std::fabs(ok.grad[0] - (-4.0 / 0.75)) < 1e-12);
      }
    }

    // (iii) Self-contained invariant If(x <= 1.0) { Log1m(x) } inside a known
    //       nonempty loop MAY hoist with its own guard intact.
    {
      Prog self_guarded = build([&](Builder& b) {
        const ValueId x = b.param(Type::scalar(), true, true);
        b.for_loop(
            b.constant_i32(0), b.constant_i32(3), {},
            [&](ValueId /*iv*/, const std::vector<ValueId>&) {
              const ValueId ok_x = b.cmp(CmpOp::Le, x, b.constant(1.0));
              const ValueId r = b.if_else(
                  ok_x,
                  [&]() -> std::vector<ValueId> {
                    Type lt = Type::scalar(Elem::F64);
                    lt.flags = kStaticVar;
                    return {b.emit1(OpKind::Unary, (uint16_t)UnaryOp::Log1m,
                                    {x}, lt, 0u, 0u, kMayThrow)};
                  },
                  [&]() -> std::vector<ValueId> {
                    return {b.constant(0.0)};
                  })[0];
              b.target_add(r);
              return std::vector<ValueId>{};
            });
      });
      Prog after = self_guarded;
      run_stanlir_passes(after.m, after.fn, PassOptions{});
      const auto loop = find_op(after, OpKind::For);
      if (loop) {
        const int in_loop = count_in(after.m, loop->region_id(0), OpKind::Unary,
                                     (int)UnaryOp::Log1m, true);
        expect_count("licm_log1m_self_guarded: hoisted out of loop", in_loop,
                     0);
      }
      for (bool jit : {false, true}) {
        auto comp = compile(after, jit);
        const Outcome oob = evaluate(*comp, {2.0});
        expect_true("licm_log1m_self_guarded: x=2.0 does not throw",
                    !oob.threw && std::fabs(oob.lp) < 1e-12);
        const Outcome ok = evaluate(*comp, {0.25});
        expect_true(
            "licm_log1m_self_guarded: x=0.25 matches",
            !ok.threw && std::fabs(ok.lp - 4.0 * std::log(0.75)) < 1e-12);
      }
    }

    // (iv) Codex R2 #2: Compound operand Log1m(exp(a)) inside a hoisted If
    //      whose recursive bound proof (exp(a) <= 1 <- a <= 0) must NOT reuse
    //      an earlier in-loop reject guard `if (a > 0) reject("guard")`.
    {
      Prog rec_prog = build([&](Builder& b) {
        const ValueId a = b.param(Type::scalar(), true, true);
        const ValueId flag = b.param(Type::scalar(), true, true);
        b.for_loop(
            b.constant_i32(0), b.constant_i32(3), {},
            [&](ValueId /*iv*/, const std::vector<ValueId>&) {
              b.print("step", {a});
              const ValueId bad_a = b.cmp(CmpOp::Gt, a, b.constant(0.0));
              b.if_else(
                  bad_a,
                  [&]() -> std::vector<ValueId> {
                    b.reject("guard_a_gt_0");
                    return {};
                  },
                  [&]() -> std::vector<ValueId> { return {}; });
              const ValueId c = b.cmp(CmpOp::Gt, flag, b.constant(0.5));
              const ValueId r = b.if_else(
                  c,
                  [&]() -> std::vector<ValueId> {
                    const ValueId ea = b.unary(UnaryOp::Exp, a);
                    Type lt = Type::scalar(Elem::F64);
                    lt.flags = kStaticVar;
                    return {b.emit1(OpKind::Unary, (uint16_t)UnaryOp::Log1m,
                                    {ea}, lt, 0u, 0u, kMayThrow)};
                  },
                  [&]() -> std::vector<ValueId> {
                    return {b.constant(0.0)};
                  })[0];
              b.target_add(r);
              return std::vector<ValueId>{};
            });
      });
      Prog after_licm = rec_prog;
      pass_const_fold_and_licm(after_licm.m, after_licm.fn, PassOptions{});
      const auto loop = find_op(after_licm, OpKind::For);
      expect_true("licm_log1m_exp_rec: loop exists", loop.has_value());
      if (loop) {
        const int in_loop = count_in(after_licm.m, loop->region_id(0),
                                     OpKind::Unary, (int)UnaryOp::Log1m, true);
        const int total = count(after_licm, OpKind::Unary, (int)UnaryOp::Log1m);
        expect_count("licm_log1m_exp_rec: zero Log1m outside loop",
                     total - in_loop, 0);
      }
      Prog after = rec_prog;
      run_stanlir_passes(after.m, after.fn, PassOptions{});
      for (bool jit : {false, true}) {
        auto comp = compile(after, jit);
        const Outcome rej = evaluate(*comp, {1.0, 1.0});
        expect_true(
            "licm_log1m_exp_rec: throws guard message",
            rej.threw && rej.error.find("guard_a_gt_0") != std::string::npos);
        const Outcome ok = evaluate(*comp, {-1.0, 1.0});
        expect_true(
            "licm_log1m_exp_rec: valid loop succeeds",
            !ok.threw &&
                std::fabs(ok.lp - 4.0 * std::log1p(-std::exp(-1.0))) < 1e-12);
      }
    }
  }

  // 3. Verify vectorized neg_binomial_2_log_lpmf emits Lgamma (post-Faulhaber
  //    phi_lg_diff = lgamma(y_safe + phi_hi) - lgamma(phi_hi)) and clears
  //    kMayThrow on Lgamma / Lbeta so block dispatch and hoisting remain
  //    active.
  {
    Prog nb = build([&](Builder& b) {
      const ValueId eta = b.param(Type::vec(8), true, true);
      const ValueId phi = b.param(Type::scalar(), true, true);
      KernelSite s;
      const std::vector<int32_t> y{0, 1, 2, 3, 4, 5, 0, 2};
      if (!bind_kernel_site(OP_NEG_BINOMIAL_2_LOG_LPMF,
                            DensityMode{3, false, true}.byte(), {8, 1}, 1, y,
                            nullptr, &s))
        throw std::logic_error("bind OP_NEG_BINOMIAL_2_LOG_LPMF failed");
      s.adjoint_mask = 3u;
      s.may_throw = true;
      const uint32_t sid = b.add_site(std::move(s));
      const ValueId lp = b.call_kernel(sid, {eta, phi}, {Type::scalar()})[0];
      b.target_add(lp);
    });
    pass_inline_stdlib_densities(nb.m, nb.fn, PassOptions{});
    int n_lgamma = 0, n_throw = 0;
    std::function<void(RegionId)> scan = [&](RegionId r) {
      for (OpId oi : nb.m.region(r).ops) {
        const stanli::ir::Op op = nb.m.op(oi);
        if ((op.kind == OpKind::Unary && (UnaryOp)op.sub == UnaryOp::Lgamma) ||
            (op.kind == OpKind::Binary &&
             (BinaryOp)op.sub == BinaryOp::Lbeta)) {
          if (op.kind == OpKind::Unary) ++n_lgamma;
          if (op.flags & kMayThrow) ++n_throw;
        }
        for (int k = 0; k < op.n_regions; ++k) scan(op.region_id(k));
      }
    };
    scan(nb.m.functions[nb.fn].body);
    if (n_throw != 0) {
      std::string out;
      dump_region(nb.m, nb.m.functions[nb.fn].body, 0, out);
      std::fprintf(stderr, "%s\n", out.c_str());
    }
    expect_true("codex r1 #2: nb2_log_lpmf emits Lgamma", n_lgamma > 0);
    expect_count("codex r1 #2: nb2_log_lpmf clears Lgamma/Lbeta kMayThrow",
                 n_throw, 0);
  }
}

void test_trackb_compiler_perf() {
  // 1. Vectorized poisson_lpmf fast path handles both propto and !propto with
  //    per-lane lgamma lookup, compensated reduction, and exact y / lam - 1.0
  //    partials: verify parity on normal, OOS, negative, large-y cancellation,
  //    exact 49/49 - 1 == 0.0 gradient, and compensated tiny-rate sums.
  {
    auto make_pois = [&](const std::vector<int32_t>& ys, bool scalar_lam) {
      return build([&](Builder& b) {
        const int n = (int)ys.size();
        ValueId rate{};
        if (scalar_lam) {
          rate = b.param(Type::scalar());
        } else {
          ValueId th = b.param(Type::vec(2));
          ValueId e = b.extract(th, {i32(b, 0)});
          ValueId l = b.extract(th, {i32(b, 1)});
          std::vector<ValueId> lanes((size_t)n);
          for (int i = 0; i < n; ++i) lanes[(size_t)i] = (i < n / 2) ? e : l;
          rate = b.concat(lanes);
        }
        KernelSite site;
        if (!bind_kernel_site(OP_POISSON_LPMF,
                              DensityMode{1, false, false}.byte(),
                              {scalar_lam ? 1 : n}, 1, ys, nullptr, &site))
          throw std::runtime_error("no poisson_lpmf kernel");
        site.adjoint_mask = 1;
        ValueId lp = b.call_kernel(b.add_site(std::move(site)), {rate},
                                   {Type::scalar()})[0];
        b.target_add(lp);
      });
    };
    const std::vector<int32_t> y_vals = {0, 1, 2, 4, 0, 3, 5, 2};
    Prog p = make_pois(y_vals, /*scalar_lam=*/false);
    Prog opt = p;
    run_stanlir_passes(opt.m, opt.fn);
    check_parity("vectorized poisson_lpmf normal/oos/throw", p, opt,
                 {{1.2, 3.5}, {0.5, 0.5}, {0.0, 2.0}, {-1.0, 2.0}}, 1e-12);

    // Exact y/lam - 1 == 0.0 at y=[49,49], lam=49.
    {
      Prog p49 = make_pois({49, 49}, /*scalar_lam=*/true);
      auto c49 = compile(p49);
      const Outcome r = evaluate(*c49, {49.0});
      expect_true("poisson_lpmf y=[49,49] lam=49 exact zero grad",
                  !r.threw && r.grad[0] == 0.0);
    }

    // Large-y cancellation at y=[1e6, 1e6], lam=[1e6, 1e6]: lp must stay
    // accurate near -2 * 0.5 * log(2*pi*1e6) ~= -15.667, not lose 10+ digits.
    {
      Prog pbig = make_pois({1000000, 1000000}, /*scalar_lam=*/true);
      auto cbig = compile(pbig);
      const Outcome r = evaluate(*cbig, {1000000.0});
      const double ref = 2.0 * (1000000.0 * std::log(1000000.0) - 1000000.0 -
                                std::lgamma(1000001.0));
      expect_true(
          "poisson_lpmf y=1e6 lam=1e6 lane-level cancellation",
          !r.threw && std::abs(r.lp - ref) <= 1e-11 && r.grad[0] == 0.0);
    }

    // Compensated reduction across 64-lane blocks: large first term plus many
    // tiny terms must not lose the tiny terms.
    {
      std::vector<int32_t> y_comp(1000, 0);
      y_comp[0] = 1000000;
      Prog pcomp = build([&](Builder& b) {
        ValueId th = b.param(Type::vec(2));
        ValueId big = b.extract(th, {i32(b, 0)});
        ValueId tiny = b.extract(th, {i32(b, 1)});
        std::vector<ValueId> lanes(1000, tiny);
        lanes[0] = big;
        ValueId rate = b.concat(lanes);
        KernelSite site;
        if (!bind_kernel_site(OP_POISSON_LPMF,
                              DensityMode{1, false, false}.byte(), {1000}, 1,
                              y_comp, nullptr, &site))
          throw std::runtime_error("no poisson_lpmf kernel");
        site.adjoint_mask = 1;
        b.target_add(b.call_kernel(b.add_site(std::move(site)), {rate},
                                   {Type::scalar()})[0]);
      });
      auto ccomp = compile(pcomp);
      const Outcome r = evaluate(*ccomp, {1000000.0, 1e-10});
      const double ref = (1000000.0 * std::log(1000000.0) - 1000000.0 -
                          std::lgamma(1000001.0)) -
                         999.0 * 1e-10;
      expect_true("poisson_lpmf compensated sum preserves tiny middle rates",
                  !r.threw && std::abs(r.lp - ref) <= 1e-12);
    }

    // Negative integer count must still reject identically.
    Prog neg_y = make_pois({0, -1, 2, 4, 0, 3, 5, 2}, /*scalar_lam=*/false);
    auto cneg = compile(neg_y);
    expect_true("poisson_lpmf negative y rejects",
                evaluate(*cneg, {1.2, 3.5}).threw);
  }

  // 2. Elementwise log_mix (scalar/broadcast theta) + elementwise scalar-sigma
  //    normal_lpdf fast paths match scalar loop semantics including boundaries
  //    theta=0, theta=1, out-of-range theta, and sigma<=0.
  {
    const int N = 16;
    std::vector<double> y_data((size_t)N);
    for (int i = 0; i < N; ++i) y_data[(size_t)i] = -2.0 + 0.3 * i;
    Prog scalar_loop = build([&](Builder& b) {
      ValueId p = b.param(Type::vec(5));
      ValueId mu1 = b.extract(p, {i32(b, 0)});
      ValueId mu2 = b.extract(p, {i32(b, 1)});
      ValueId s1 = b.extract(p, {i32(b, 2)});
      ValueId s2 = b.extract(p, {i32(b, 3)});
      ValueId th = b.extract(p, {i32(b, 4)});
      ValueId yv = b.constant_vec(y_data);
      b.for_loop(
          i32(b, 0), i32(b, N - 1), {},
          [&](ValueId iv, const std::vector<ValueId>&) -> std::vector<ValueId> {
            ValueId yn = b.extract(yv, {iv});
            KernelSite ks1, ks2;
            if (!bind_kernel_site(OP_NORMAL_LPDF,
                                  DensityMode{6, false, false}.byte(),
                                  {1, 1, 1}, 1, {}, nullptr, &ks1) ||
                !bind_kernel_site(OP_NORMAL_LPDF,
                                  DensityMode{6, false, false}.byte(),
                                  {1, 1, 1}, 1, {}, nullptr, &ks2))
              throw std::runtime_error("no normal_lpdf kernel");
            ks1.adjoint_mask = 6;
            ks2.adjoint_mask = 6;
            ValueId l1 = b.call_kernel(b.add_site(std::move(ks1)),
                                       {yn, mu1, s1}, {Type::scalar()})[0];
            ValueId l2 = b.call_kernel(b.add_site(std::move(ks2)),
                                       {yn, mu2, s2}, {Type::scalar()})[0];
            ValueId mix =
                b.emit1(OpKind::Ternary, (uint16_t)TernaryOp::LogMix,
                        {th, l1, l2}, Type::scalar(), 0, 0, kMayThrow);
            b.target_add(mix);
            return {};
          });
    });
    Prog vec = scalar_loop;
    run_stanlir_passes(vec.m, vec.fn);
    check_parity("elementwise log_mix + scalar-sigma normal_lpdf parity",
                 scalar_loop, vec,
                 {{-1.0, 1.5, 0.8, 1.2, 0.35},
                  {-1.0, 1.5, 0.8, 1.2, 0.0},
                  {-1.0, 1.5, 0.8, 1.2, 1.0},
                  {-1.0, 1.5, 0.8, 1.2, -0.1},
                  {-1.0, 1.5, 0.8, 1.2, 1.1},
                  {-1.0, 1.5, -0.5, 1.2, 0.5}},
                 1e-12);
  }

  // 3. pass_fuse_elementwise_into_loops fuses multi-use BinaryOp::Div across a
  //    check loop and a body loop when the denominator is statically proven
  //    strictly non-zero, and refuses when the denominator may be zero so
  //    partial-lane loops preserve 0/0 = NaN singular pullbacks.
  {
    const int N = 16;
    std::vector<double> a_data((size_t)N), d_data((size_t)N);
    for (int i = 0; i < N; ++i) {
      a_data[(size_t)i] = 1.0 + 0.5 * i;
      d_data[(size_t)i] = 0.25 * (i + 1);
    }
    Prog before = build([&](Builder& b) {
      ValueId raw_k = b.param(Type::scalar());
      ValueId k =
          b.unary(UnaryOp::InvLogit, raw_k);  // in [0,1] -> 1 + k*d >= 1 > 0
      ValueId av = b.constant_vec(a_data);
      ValueId dv = b.constant_vec(d_data);
      ValueId kv = b.broadcast(k, Type::vec(N));
      ValueId one = b.broadcast(b.constant(1.0), Type::vec(N));
      ValueId denom =
          b.binary(BinaryOp::Add, one, b.binary(BinaryOp::Mul, kv, dv));
      ValueId ev = b.binary(BinaryOp::Div, av, denom);
      // Check loop (use 1)
      b.for_loop(
          i32(b, 0), i32(b, N - 1), {},
          [&](ValueId iv, const std::vector<ValueId>&) -> std::vector<ValueId> {
            ValueId x = b.extract(ev, {iv});
            b.if_else(
                b.cmp(CmpOp::Ne, x, x),
                [&]() -> std::vector<ValueId> {
                  b.reject("nan");
                  return {};
                },
                []() -> std::vector<ValueId> { return {}; });
            return {};
          });
      // Body loop (use 2)
      b.for_loop(
          i32(b, 0), i32(b, N - 1), {},
          [&](ValueId iv, const std::vector<ValueId>&) -> std::vector<ValueId> {
            ValueId x = b.extract(ev, {iv});
            b.target_add(b.unary(UnaryOp::Log1pExp, x));
            return {};
          });
    });
    Prog after = before;
    PassOptions po;
    const int fused = pass_fuse_elementwise_into_loops(after.m, after.fn, po);
    expect_true("multi-use Div with proven nonzero denom fused", fused > 0);
    expect_count("top-level vector Div eliminated",
                 count_in(after.m, after.m.functions[after.fn].body,
                          OpKind::Binary, (int)BinaryOp::Div, /*nested=*/false),
                 0);
    check_parity("multi-use Div loop fusion parity", before, after,
                 {{0.5}, {-1.0}, {0.0}}, 1e-12);

    // Negative control: active 4-lane a / [1, 1, 0, 0] with partial 2-lane
    // loop extracts must NOT fuse, preserving 0/0 = NaN adjoints on lanes 2-3.
    Prog partial = build([&](Builder& b) {
      ValueId a = b.param(Type::vec(4));
      ValueId den = b.constant_vec({1.0, 1.0, 0.0, 0.0});
      ValueId q = b.binary(BinaryOp::Div, a, den);
      b.for_loop(
          i32(b, 0), i32(b, 1), {},
          [&](ValueId iv, const std::vector<ValueId>&) -> std::vector<ValueId> {
            b.target_add(b.extract(q, {iv}));
            return {};
          });
    });
    Prog partial_after = partial;
    pass_fuse_elementwise_into_loops(partial_after.m, partial_after.fn, po);
    expect_count("partial-lane Div with zero denom NOT fused",
                 count_in(partial_after.m,
                          partial_after.m.functions[partial_after.fn].body,
                          OpKind::Binary, (int)BinaryOp::Div, /*nested=*/false),
                 1);
    auto c0 = compile(partial);
    auto c1 = compile(partial_after);
    const Outcome r0 = evaluate(*c0, {1.0, 2.0, 3.0, 4.0});
    const Outcome r1 = evaluate(*c1, {1.0, 2.0, 3.0, 4.0});
    expect_true("partial-lane Div preserves NaN adjoint on zero-denom lanes",
                !r0.threw && !r1.threw && std::isnan(r0.grad[2]) &&
                    std::isnan(r1.grad[2]) && std::isnan(r0.grad[3]) &&
                    std::isnan(r1.grad[3]));
  }

  // 4. Value-returning vectorized calls (e.g. stanguide_changepoint's
  //    poisson_lpmf) inline to a carried two-sum loop, as every stdlib call
  //    does.
  {
    const std::vector<int32_t> y(16, 3);
    Prog pois = build([&](Builder& b) {
      ValueId rate = b.param(Type::vec(16), true, true);
      KernelSite site;
      if (!bind_kernel_site(OP_POISSON_LPMF,
                            DensityMode{1, false, false}.byte(), {16}, 1, y,
                            nullptr, &site))
        throw std::logic_error("missing poisson_lpmf");
      site.adjoint_mask = 1u;
      const uint32_t sid = b.add_site(site);
      ValueId lp = b.call_kernel(sid, {rate}, {Type::scalar()})[0];
      b.target_add(b.binary(BinaryOp::Add, lp, b.constant(1.0)));
    });
    PassOptions po;
    const int n_pois = pass_inline_stdlib_densities(pois.m, pois.fn, po);
    expect_count("val-vec poisson_lpmf inlined", n_pois, 1);
    expect_count("val-vec poisson_lpmf CallKernel removed",
                 count(pois, OpKind::CallKernel), 0);

    const std::vector<int32_t> yb = {1, 0, 1, 0, 0, 1, 0, 1};
    Prog val_norm = build([&](Builder& b) {
      ValueId p = b.param(Type::vec(8), true, true);
      KernelSite site;
      if (!bind_kernel_site(OP_BERNOULLI_LPMF,
                            DensityMode{1, false, false}.byte(), {8}, 1, yb,
                            nullptr, &site))
        throw std::logic_error("missing bernoulli_lpmf");
      site.adjoint_mask = 1u;
      const uint32_t sid = b.add_site(site);
      ValueId lp = b.call_kernel(sid, {p}, {Type::scalar()})[0];
      b.target_add(b.binary(BinaryOp::Add, lp, b.constant(1.0)));
    });
    expect_count(
        "val-vec bernoulli inlined",
        pass_inline_stdlib_densities(val_norm.m, val_norm.fn, PassOptions{}),
        1);
    expect_count("val-vec bernoulli CallKernel removed",
                 count(val_norm, OpKind::CallKernel), 0);
  }
}

void test_custom_vjp_pullback_activity() {
  Module m;
  Builder b(m);
  const Type tf = Type::scalar(Elem::F64);
  const uint32_t fn = b.begin_function(FunctionRole::LogProb);
  // x: active differentiable input; z: active parameter feeding only the
  // primal values; c: inactive differentiable input paired with active primal.
  const ValueId x = b.param(tf, /*static_var=*/true, /*active=*/true);
  const ValueId z = b.param(tf, /*static_var=*/true, /*active=*/true);
  const ValueId c = b.param(tf, /*static_var=*/true, /*active=*/false);
  const ValueId primal = b.binary(BinaryOp::Mul, z, z);
  const ValueId primal2 = b.binary(BinaryOp::Add, z, b.constant(1.0));

  const RegionId pb{(uint32_t)m.regions.size()};
  m.regions.emplace_back();
  const ValueId dy = b.new_value(tf);
  m.region(pb).args.push_back(dy);
  ValueId pb_mul{};
  ValueId pb_nested{};
  RegionId pb_then{};
  RegionId pb_else{};
  {
    const RegionId saved = b.current_region();
    b.set_region(pb);
    pb_mul = b.binary(BinaryOp::Mul, x, dy);
    const ValueId cond = b.cmp(CmpOp::Gt, x, b.constant(0.0));
    const ValueId two = b.constant(2.0);
    const std::vector<ValueId> if_out = b.if_else(
        cond,
        [&]() {
          pb_then = b.current_region();
          pb_nested = b.binary(BinaryOp::Mul, pb_mul, two);
          return std::vector<ValueId>{pb_nested};
        },
        [&]() {
          pb_else = b.current_region();
          return std::vector<ValueId>{pb_mul};
        });
    b.emit(OpKind::Yield, 0, {if_out[0]}, {});
    b.set_region(saved);
  }

  const RegionId pb2{(uint32_t)m.regions.size()};
  m.regions.emplace_back();
  const ValueId dy2 = b.new_value(tf);
  m.region(pb2).args.push_back(dy2);
  {
    const RegionId saved = b.current_region();
    b.set_region(pb2);
    b.emit(OpKind::Yield, 0, {dy2}, {});
    b.set_region(saved);
  }

  Type out_t = tf;
  out_t.flags = kStaticVar;
  const ValueId y = b.new_value(out_t);
  b.emit(OpKind::CustomVjp, 0, {x, primal}, {y}, /*aux=*/1, 0, 0, 1, pb);
  const ValueId y2 = b.new_value(out_t);
  b.emit(OpKind::CustomVjp, 0, {c, primal2}, {y2}, /*aux=*/1, 0, 0, 1, pb2);
  b.target_add(y);
  b.target_add(y2);
  assert_function_valid(m, FuncId{fn}, IrStage::High,
                        "test_custom_vjp_pullback_activity");

  const pass_detail::FnInfo info =
      pass_detail::analyze(m, fn, /*activity=*/true);
  expect_true("body not in_pullback",
              !info.in_pullback[m.functions[fn].body.v]);
  expect_true("pb in_pullback", info.in_pullback[pb.v] != 0);
  expect_true("pb_then in_pullback", info.in_pullback[pb_then.v] != 0);
  expect_true("pb_else in_pullback", info.in_pullback[pb_else.v] != 0);
  expect_true("pb2 in_pullback", info.in_pullback[pb2.v] != 0);
  expect_true("x active", info.act(x));
  expect_true("z active", info.act(z));
  expect_true("c not active", !info.act(c));
  expect_true("primal active", info.act(primal));
  expect_true("primal2 active", info.act(primal2));
  expect_true("y active via diff input x", info.act(y));
  expect_true("y2 not active despite active primal2", !info.act(y2));
  expect_true("dy not active", !info.act(dy));
  expect_true("pb_mul not active", !info.act(pb_mul));
  expect_true("pb_nested not active", !info.act(pb_nested));

  compute_activity(m, fn);
  expect_true("x needs adjoint", m.type(x).has(kNeedsAdjoint));
  expect_true("y needs adjoint", m.type(y).has(kNeedsAdjoint));
  expect_true("z does not need adjoint", !m.type(z).has(kNeedsAdjoint));
  expect_true("primal does not need adjoint",
              !m.type(primal).has(kNeedsAdjoint));
  expect_true("primal2 does not need adjoint",
              !m.type(primal2).has(kNeedsAdjoint));
  expect_true("c does not need adjoint", !m.type(c).has(kNeedsAdjoint));
  expect_true("y2 does not need adjoint", !m.type(y2).has(kNeedsAdjoint));
  expect_true("dy does not need adjoint", !m.type(dy).has(kNeedsAdjoint));
  expect_true("pb_mul does not need adjoint",
              !m.type(pb_mul).has(kNeedsAdjoint));
  expect_true("pb_nested does not need adjoint",
              !m.type(pb_nested).has(kNeedsAdjoint));
}

}  // namespace

int main() {
  return run_pass_cases(
      "test_stanlir_passes_inline",
      {
          {"inline_stdlib_scalar_and_vector",
           test_inline_stdlib_scalar_and_vector},
          {"inline_stdlib_lpmf_dispatch", test_inline_stdlib_lpmf_dispatch},
          {"inline_stdlib_constant_folding",
           test_inline_stdlib_constant_folding},
          {"inline_stdlib_loop_hoisting", test_inline_stdlib_loop_hoisting},
          {"inline_stdlib_subnormal_grad", test_inline_stdlib_subnormal_grad},
          {"pending_recip_no_overflow", test_pending_recip_no_overflow},
          {"inline_stdlib_support_boundary",
           test_inline_stdlib_support_boundary},
          {"inline_stdlib_domain_errors", test_inline_stdlib_domain_errors},
          {"inline_int_error_messages", test_inline_int_error_messages},
          {"m4_vec_stdlib_semantics", test_m4_vec_stdlib_semantics},
          {"inline_value_returning_vec_stdlib",
           test_inline_value_returning_vec_stdlib},
          {"inline_elementwise_bernoulli_stan_oracle",
           test_inline_elementwise_bernoulli_stan_oracle},
          {"grad_densities_codex_r1", test_grad_densities_codex_r1},
          {"custom_vjp_pullback_activity", test_custom_vjp_pullback_activity},
          {"trackb_compiler_perf", test_trackb_compiler_perf},
      });
}
