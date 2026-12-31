// pass_reroll_densities (stanlir_reroll.cpp): runs of scalar density terms
// that an unrolled loop leaves become one vector call. Each case builds a
// function, rerolls a copy, checks the shape of the result (op counts) and
// compares the two programs' log density and gradient with the reverse-mode
// AD of both. The vector call sums its terms in another order than the
// scalar TargetAdds, so the lp may move by rounding; each element's adjoint
// keeps its bits unless a case says otherwise.
#include "expect.hpp"

#include <stanli/density_registry.hpp>
#include <stanli/kernel_types.hpp>
#include <stanli/optable.hpp>
#include <stanli/stanlir.hpp>
#include <stanli/stanlir_core.hpp>
#include <stanli/stanlir_cost_model.hpp>
#include <stanli/stanlir_fuse_glm.hpp>
#include <stanli/stanlir_passes.hpp>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <typeinfo>
#include <vector>

using namespace stanli;
using namespace stanli::ir;

namespace {

struct Prog {
  Module m;
  uint32_t fn = kNone;
};

Prog build(const std::function<void(Builder&)>& body,
           const std::vector<double>& data = {}) {
  Prog p;
  p.m.data_pool = data;
  Builder b(p.m);
  p.fn = b.begin_function(FunctionRole::LogProb);
  body(b);
  return p;
}

ValueId i32(Builder& b, int32_t k) { return b.constant_i32(k); }

int count_in(const Module& m, RegionId region, OpKind kind) {
  int n = 0;
  for (OpId oi : m.region(region).ops) {
    const ir::Op op = m.op(oi);
    if (op.kind == kind) ++n;
    for (int r = 0; r < op.n_regions; ++r)
      n += count_in(m, op.region_id(r), kind);
  }
  return n;
}
int count(const Prog& p, OpKind kind) {
  return count_in(p.m, p.m.functions[p.fn].body, kind);
}

void expect_count(const std::string& what, int got, int want) {
  if (got != want) {
    ++failures;
    std::printf("FAIL %s: %d, want %d\n", what.c_str(), got, want);
  }
}

struct Compiled {
  std::unique_ptr<Module> m;
  AdResult ad;
  std::unique_ptr<InterpRunner> r;
};

std::unique_ptr<Compiled> compile(const Prog& p) {
  auto c = std::make_unique<Compiled>();
  c->m = std::make_unique<Module>(p.m);
  c->ad = build_reverse_ad(*c->m, p.fn);
  lower_to_core(*c->m);
  c->r = std::make_unique<InterpRunner>(*c->m, c->ad, p.fn);
  return c;
}

struct Outcome {
  bool threw = false;
  std::string type;
  double lp = 0;
  std::vector<double> grad;
};

Outcome evaluate(Compiled& c, const std::vector<double>& x) {
  Outcome o;
  try {
    o.lp = c.r->forward(x.data());
    o.grad.assign(x.size(), 0.0);
    c.r->backward(o.grad.data());
  } catch (const std::exception& e) {
    o.threw = true;
    o.type = typeid(e).name();
  }
  return o;
}

// `after` against `before` at each point: the lp within `rtol` relative
// (0: the same bits), each gradient element within `grad_rtol`, and an
// exception of the same type where `before` throws. A vector call reports
// which element is out of its support, so the messages may differ.
void check_parity(const std::string& name, const Prog& before,
                  const Prog& after,
                  const std::vector<std::vector<double>>& points, double rtol,
                  double grad_rtol = 0.0) {
  auto a = compile(before);
  auto b = compile(after);
  for (size_t p = 0; p < points.size(); ++p) {
    const std::string at = name + " point " + std::to_string(p);
    const Outcome want = evaluate(*a, points[p]);
    const Outcome got = evaluate(*b, points[p]);
    expect_true(at + " throws alike", got.threw == want.threw);
    expect_true(at + " throws the same type", got.type == want.type);
    if (got.threw || want.threw) continue;
    const auto close = [](double x, double y, double tol) {
      if (tol == 0.0) return same_bits(x, y) || x == y;
      return std::fabs(x - y) <= tol * std::max(1.0, std::fabs(y));
    };
    if (!close(got.lp, want.lp, rtol))
      report_mismatch(at + " lp", got.lp, want.lp, "lp differs");
    for (size_t k = 0; k < want.grad.size(); ++k)
      if (!close(got.grad[k], want.grad[k], grad_rtol))
        report_mismatch(at + " grad[" + std::to_string(k) + "]", got.grad[k],
                        want.grad[k], "gradient differs");
  }
}

KernelSite site_for(uint16_t opcode, uint8_t variant,
                    const std::vector<int64_t>& lens,
                    std::vector<int32_t> idata) {
  KernelSite s;
  if (!bind_kernel_site(opcode, variant, lens, 1, std::move(idata), nullptr,
                        &s))
    throw std::logic_error("no kernel for opcode " + std::to_string(opcode));
  return s;
}

int kernel_calls(const Prog& p, uint16_t opcode, int64_t* out_len = nullptr) {
  int n = 0;
  for (OpId oi : p.m.region(p.m.functions[p.fn].body).ops) {
    const ir::Op op = p.m.op(oi);
    if (op.kind != OpKind::CallKernel || p.m.sites[op.aux].opcode != opcode)
      continue;
    ++n;
    if (out_len) *out_len = p.m.type(p.m.out(op, 0)).size();
  }
  return n;
}

std::vector<double> point(int n, double scale, double shift) {
  std::vector<double> x((size_t)n);
  for (int k = 0; k < n; ++k) x[(size_t)k] = scale * std::sin(0.7 * k + shift);
  return x;
}

// n poisson_log_lpmf(y_k | theta[k] * c_k) terms, one TargetAdd each, as an
// unrolled loop over integer outcomes leaves them. With `carried`, each
// rate also adds the one before it, as a recurrence does.
Prog poisson_run(int n, bool carried) {
  return build([&](Builder& b) {
    const ValueId th = b.param(Type::vec(n));
    const uint8_t variant = DensityMode{1, false, false}.byte();
    ValueId prev = b.constant(0.0);
    for (int k = 0; k < n; ++k) {
      const uint32_t s =
          b.add_site(site_for(OP_POISSON_LOG_LPMF, variant, {1}, {k % 5}));
      ValueId eta = b.binary(BinaryOp::Mul, b.extract(th, {i32(b, k)}),
                             b.constant(0.5 + 0.03125 * k));
      if (carried) {
        eta = b.binary(BinaryOp::Add, eta, prev);
        prev = eta;
      }
      b.target_add(b.call_kernel(s, {eta}, {Type::scalar()})[0]);
    }
  });
}

void test_run_becomes_vector_call() {
  const int n = 40;
  const std::vector<std::vector<double>> pts = {point(n, 0.5, 0.0),
                                                point(n, 1.5, 1.0)};
  {
    const std::string tag = "default ";
    const Prog before = poisson_run(n, false);
    Prog p = before;
    expect_count(tag + "runs rerolled", pass_reroll_densities(p.m, p.fn), 1);
    expect_count(tag + "kernel calls", count(p, OpKind::CallKernel), 1);
    expect_count(tag + "target adds", count(p, OpKind::TargetAdd), 1);
    // The outcomes, in lane order, are the vector call's idata.
    std::optional<ir::Op> call;
    for (OpId oi : p.m.region(p.m.functions[p.fn].body).ops) {
      const ir::Op op = p.m.op(oi);
      if (op.kind == OpKind::CallKernel) call = op;
    }
    expect_true(tag + "vector call found", call.has_value());
    if (call) {
      const KernelSite& s = p.m.sites[call->aux];
      expect_count(tag + "outcomes", (int)s.idata.size(), n);
      for (int k = 0; k < n && k < (int)s.idata.size(); ++k)
        expect_count(tag + "outcome " + std::to_string(k), s.idata[(size_t)k],
                     k % 5);
    }
    // The vector kernel computes exp(eta) for all lanes at once, which may
    // round an element's derivative a few ULP away from the scalar
    // kernel's (the graph engine's reroll made the same call).
    check_parity(tag + "poisson run", before, p, pts, 1e-14, 1e-15);
  }
}

void test_recurrence_and_short_runs_stay() {
  const int n = 40;
  {
    // Each term is one level deeper than the one before: CmdStan's order
    // stays, as pass_sum_density_runs keeps it.
    Prog p = poisson_run(n, true);
    expect_count("recurrence not rerolled", pass_reroll_densities(p.m, p.fn),
                 0);
    expect_count("recurrence target adds", count(p, OpKind::TargetAdd), n);
  }
  {
    // kPlainSumMax terms or fewer are added one by one, in CmdStan's order.
    Prog p = poisson_run(32, false);
    expect_count("short run not rerolled", pass_reroll_densities(p.m, p.fn), 0);
    expect_count("short run target adds", count(p, OpKind::TargetAdd), 32);
  }
}

void test_print_ends_run() {
  // A print between lanes 20 and 21: the lanes before it must be evaluated
  // (and may reject) before it prints, so each side is its own run, and
  // neither has more than kPlainSumMax terms.
  const int n = 40;
  Prog p = build([&](Builder& b) {
    const ValueId th = b.param(Type::vec(n));
    const uint8_t variant = DensityMode{1, false, false}.byte();
    for (int k = 0; k < n; ++k) {
      if (k == n / 2) b.print("halfway");
      const uint32_t s =
          b.add_site(site_for(OP_POISSON_LOG_LPMF, variant, {1}, {k % 3}));
      b.target_add(
          b.call_kernel(s, {b.extract(th, {i32(b, k)})}, {Type::scalar()})[0]);
    }
  });
  expect_count("print ends the run", pass_reroll_densities(p.m, p.fn), 0);
  expect_count("print target adds", count(p, OpKind::TargetAdd), n);
}

void test_vector_argument() {
  // normal_lpdf(y | theta[k], 1) with one vector y in every lane: each lane
  // adds 8 terms, which one call over the lanes' locations would not. It is
  // not a run but a compound term of width 8: the elementwise call over
  // the lanes' 8 elements each, then each lane's sum.
  const int n = 40, len = 8;
  std::vector<double> data;
  for (int k = 0; k < len; ++k) data.push_back(0.25 * k);
  Prog p = build(
      [&](Builder& b) {
        const ValueId th = b.param(Type::vec(n));
        const ValueId y = b.data(Type::vec(len), 0);
        const uint8_t variant = DensityMode{2, false, false}.byte();
        for (int k = 0; k < n; ++k) {
          const uint32_t s =
              b.add_site(site_for(OP_NORMAL_LPDF, variant, {len, 1, 1}, {}));
          b.target_add(
              b.call_kernel(s, {y, b.extract(th, {i32(b, k)}), b.constant(1.0)},
                            {Type::scalar()})[0]);
        }
      },
      data);
  const Prog before = p;
  expect_count("vector argument rerolled", pass_reroll_densities(p.m, p.fn), 1);
  expect_count("vector argument target adds", count(p, OpKind::TargetAdd), 1);
  int64_t elements = 0;
  expect_count("vector argument calls",
               kernel_calls(p, OP_NORMAL_LPDF, &elements), 1);
  expect_count("vector argument elements", (int)elements, n * len);
  expect_count("vector argument row sums", kernel_calls(p, OP_REDUCE_ROWS), 1);
  // y and the lanes' locations spread over the rows: Gathers at constant
  // indices in range, which cannot throw.
  int gathers = 0, throwing = 0;
  for (OpId oi : p.m.region(p.m.functions[p.fn].body).ops) {
    const ir::Op op = p.m.op(oi);
    gathers += op.kind == OpKind::Gather;
    throwing += op.kind == OpKind::Gather && (op.flags & kMayThrow);
  }
  expect_true("vector argument spreads", gathers > 0);
  expect_count("vector argument spreads that may throw", throwing, 0);
  check_parity("vector argument", before, p,
               {point(n, 0.5, 0.0), point(n, 1.5, 1.0)}, 1e-13, 1e-13);
}

// normal_lpdf(x_k | mu * w_k, sigma_k) with data x and w, a shared location
// parameter mu, and a scale parameter per lane.
Prog shared_parameter_run(int n) {
  std::vector<double> data;
  for (int k = 0; k < n; ++k) data.push_back(0.1 * k - 1.0);
  for (int k = 0; k < n; ++k) data.push_back(1.0 + 0.0625 * k);
  return build(
      [&](Builder& b) {
        const ValueId theta = b.param(Type::vec(n + 1));
        const ValueId x = b.data(Type::vec(n), 0);
        const ValueId w = b.data(Type::vec(n), n);
        const ValueId mu = b.extract(theta, {i32(b, n)});
        const uint8_t variant = DensityMode{6, false, false}.byte();
        for (int k = 0; k < n; ++k) {
          const uint32_t s =
              b.add_site(site_for(OP_NORMAL_LPDF, variant, {1, 1, 1}, {}));
          const ValueId loc =
              b.binary(BinaryOp::Mul, mu, b.extract(w, {i32(b, k)}));
          const ValueId scale = b.extract(theta, {i32(b, k)});
          b.target_add(b.call_kernel(s, {b.extract(x, {i32(b, k)}), loc, scale},
                                     {Type::scalar()})[0]);
        }
      },
      data);
}

void test_shared_parameter() {
  const int n = 40;
  std::vector<double> good = point(n + 1, 0.25, 0.5);
  for (int k = 0; k < n; ++k) good[(size_t)k] = 0.5 + 0.01 * k;
  std::vector<double> bad = good;
  bad[7] = -0.5;  // lane 7's scale is out of its support
  const std::vector<std::vector<double>> pts = {good, bad};
  {
    const Prog before = shared_parameter_run(n);
    Prog p = before;
    expect_count("default shared rerolled", pass_reroll_densities(p.m, p.fn),
                 1);
    // mu * w is one vector multiply.
    expect_count("default concats", count(p, OpKind::Concat), 0);
    expect_count("default target adds", count(p, OpKind::TargetAdd), 1);
    // mu's adjoint is a sum of n terms in another order.
    check_parity("default shared", before, p, pts, 1e-14, 1e-14);
  }
}

// A container filled one element at a time (an Insert per element), then
// read whole by a vector density.
Prog insert_chain(int n) {
  return build([&](Builder& b) {
    const ValueId theta = b.param(Type::vec(n));
    ValueId v = b.broadcast(b.constant(0.0), Type::vec(n));
    for (int k = n - 1; k >= 0; --k) {
      const ValueId e = b.unary(UnaryOp::Exp, b.extract(theta, {i32(b, k)}));
      v = b.insert(v, {i32(b, k)}, b.binary(BinaryOp::Mul, e, b.constant(2.0)));
    }
    const uint32_t s = b.add_site(site_for(
        OP_NORMAL_LPDF, DensityMode{1, false, false}.byte(), {n, 1, 1}, {}));
    b.target_add(b.call_kernel(s, {v, b.constant(1.0), b.constant(2.0)},
                               {Type::scalar()})[0]);
  });
}

void test_insert_chain() {
  const int n = 40;
  const std::vector<std::vector<double>> pts = {point(n, 0.75, 0.0)};
  {
    const std::string tag = "default ";
    const Prog before = insert_chain(n);
    Prog p = before;
    expect_count(tag + "chain rewritten", pass_reroll_densities(p.m, p.fn), 1);
    expect_count(tag + "inserts", count(p, OpKind::Insert), 0);
    // Each element is computed as before, and the density is the same call.
    check_parity(tag + "insert chain", before, p, pts, 0.0);
  }
}

void test_repeated_lanes_stay() {
  // Every lane reads theta[0] and has one of two outcomes: two distinct
  // terms. Default mode leaves them to pass_cse, which adds each once,
  // times its count.
  const int n = 40;
  const auto run = [&] {
    return build([&](Builder& b) {
      const ValueId th = b.param(Type::vec(2));
      const uint8_t variant = DensityMode{1, false, false}.byte();
      for (int k = 0; k < n; ++k) {
        const uint32_t s =
            b.add_site(site_for(OP_POISSON_LOG_LPMF, variant, {1}, {k % 2}));
        b.target_add(b.call_kernel(s, {b.extract(th, {i32(b, 0)})},
                                   {Type::scalar()})[0]);
      }
    });
  };
  {
    Prog p = run();
    expect_count("repeated lanes not rerolled",
                 pass_reroll_densities(p.m, p.fn), 0);
    expect_count("repeated lanes target adds", count(p, OpKind::TargetAdd), n);
  }
}

KernelSite vector_site(uint16_t opcode, int64_t len) {
  KernelSite s;
  if (!bind_kernel_site(opcode, 0, {len}, len, {}, nullptr, &s))
    throw std::logic_error("no kernel for opcode " + std::to_string(opcode));
  s.adjoint_mask = 1;
  return s;
}

// A partial credit model unrolled over n responses, as lowering leaves
// gpcm_latent_reg_irt's pcm: response k of person j = k % persons to item
// i = k % items adds categorical(y | softmax(cumsum(append_row(0,
// theta[j] * alpha[i] - beta[pos_i : pos_i + m_i - 1])))), or with `logit`
// categorical_logit of the cumsum. The items interleave; item i has
// widths[i] thresholds. With `print`, a print after the first half of the
// responses ends the lanes before it.
Prog partial_credit(int n, int persons, bool logit,
                    const std::vector<int>& widths, bool print = false) {
  const int items = (int)widths.size();
  std::vector<int> pos(1, 0);
  for (int w : widths) pos.push_back(pos.back() + w);
  return build([&](Builder& b) {
    const ValueId theta = b.param(Type::vec(persons));
    const ValueId alpha = b.param(Type::vec(items));
    const ValueId beta = b.param(Type::vec(pos.back()));
    const uint8_t variant =
        (uint8_t)(kCategoricalArgAutodiff | kCategoricalScalarOutcome |
                  (logit ? kCategoricalLogit : 0u));
    for (int k = 0; k < n; ++k) {
      if (print && k == n / 2) b.print("half");
      const int i = k % items, m = widths[(size_t)i];
      std::vector<int32_t> idx;
      for (int t = 0; t < m; ++t) idx.push_back(pos[(size_t)i] + t);
      const ValueId p =
          b.binary(BinaryOp::Mul, b.extract(theta, {i32(b, k % persons)}),
                   b.extract(alpha, {i32(b, i)}));
      const ValueId seg = b.gather(beta, b.constant_ivec(idx));
      const ValueId z =
          b.concat({b.constant_vec({0.0}), b.binary(BinaryOp::Sub, p, seg)});
      ValueId c = b.call_kernel(b.add_site(vector_site(OP_CUMSUM, m + 1)), {z},
                                {Type::vec(m + 1)})[0];
      if (!logit)
        c = b.call_kernel(b.add_site(vector_site(OP_SOFTMAX, m + 1)), {c},
                          {Type::vec(m + 1)})[0];
      KernelSite cat;
      if (!bind_kernel_site(OP_CATEGORICAL, variant, {1, m + 1}, 1, {}, nullptr,
                            &cat))
        throw std::logic_error("no categorical kernel");
      cat.adjoint_mask = 2;
      const double y = 1 + (k * 7) % (m + 1);
      b.target_add(b.call_kernel(b.add_site(std::move(cat)), {b.constant(y), c},
                                 {Type::scalar()})[0]);
    }
  });
}

int count_kernel(const Prog& p, uint16_t opcode, uint8_t variant_bit = 0) {
  int n = 0;
  for (OpId oi : p.m.region(p.m.functions[p.fn].body).ops) {
    const ir::Op op = p.m.op(oi);
    if (op.kind == OpKind::CallKernel && p.m.sites[op.aux].opcode == opcode &&
        (p.m.sites[op.aux].variant & variant_bit) == variant_bit)
      ++n;
  }
  return n;
}

// The reroller batches the lanes of each width, across the
// interleaving of items, into one call of the categorical's rows form over
// grouped cumsum (and softmax) calls. pass_fuse_categorical_glm then splits
// those rows by their thresholds into one categorical_logit_glm per item,
// whose rows are the item's persons. A print ends the lanes before it.
void test_partial_credit_items() {
  const int persons = 40;
  struct Shape {
    const char* name;
    std::vector<int> widths;
    bool print;
    int rows_calls, glms;
  };
  const Shape shapes[] = {{"two widths ", {2, 3}, false, 2, 2},
                          {"one width ", {2, 2}, false, 1, 2},
                          {"print ", {2, 3}, true, 4, 4}};
  for (const Shape& sh : shapes)
    for (bool logit : {false, true}) {
      const std::string tag =
          sh.name + std::string(logit ? "logit " : "softmax ");
      // More than kPlainSumMax lanes of each width on each side of the print.
      const int n = sh.print ? 160 : 80;
      const int params = persons + 2 + sh.widths[0] + sh.widths[1];
      const std::vector<std::vector<double>> pts = {point(params, 0.5, 0.0),
                                                    point(params, 1.5, 1.0)};
      const Prog before =
          partial_credit(n, persons, logit, sh.widths, sh.print);
      Prog p = before;
      expect_count(tag + "rerolled", pass_reroll_densities(p.m, p.fn),
                   sh.rows_calls);
      expect_count(tag + "rows calls",
                   count_kernel(p, OP_CATEGORICAL, kCategoricalRows),
                   sh.rows_calls);
      expect_count(tag + "scalar categoricals", count_kernel(p, OP_CATEGORICAL),
                   sh.rows_calls);
      expect_count(tag + "grouped cumsums", count_kernel(p, OP_CUMSUM),
                   sh.rows_calls);
      expect_count(tag + "target adds", count(p, OpKind::TargetAdd),
                   sh.rows_calls);
      // The rows call adds the rows' terms before the target does, and the
      // Gathers of shared values add their adjoints in their own order.
      check_parity(tag + "rows", before, p, pts, 1e-13, 1e-13);
      expect_count(tag + "fused", pass_fuse_categorical_glm(p.m, p.fn),
                   sh.rows_calls);
      expect_count(tag + "glm calls",
                   count_kernel(p, OP_CATEGORICAL_LOGIT_GLM_LPMF), sh.glms);
      expect_count(tag + "no categorical", count_kernel(p, OP_CATEGORICAL), 0);
      expect_count(tag + "no softmax", count_kernel(p, OP_SOFTMAX), 0);
      // The GLM computes each row's logits as alpha + x * beta and
      // normalizes them once, which rounds differently.
      check_parity(tag + "partial credit", before, p, pts, 1e-13, 1e-12);
    }
}

// Compound terms, as an unrolled occupancy model leaves them (Mh_model,
// Mth_model): lane k adds, by k % 2,
//
//   bernoulli(1 | omega) + binomial_logit(y_k | N_k, theta[j])
//   log_sum_exp(bernoulli(1 | omega)
//               + bernoulli_logit(z_k | theta[j .. j + 4]), bernoulli(0 |
//               omega))
//
// with omega = theta[0] (unconstrained, so a point may put it out of its
// support), j = 1 + (k / 2) % 21 for the binomial and the 5-element run
// gathered from `rows`, a copy of theta[1..25] * 0.5. With `distinct`
// lanes, lane k reads index k % distinct instead, so lanes repeat. With
// `bare_rows`, the copy is not a Stan var (kStaticVar), as a loop's
// output may not be. A print after lane `print_at` (-1: none) separates
// the lanes before it from those after.
Prog occupancy(int n, int distinct, bool bare_rows, int print_at) {
  const int n_sites = distinct > 0 ? 21 : std::max(21, n / 2);
  const int params = n_sites + 5;
  return build([&](Builder& b) {
    const ValueId theta = b.param(Type::vec(params));
    const ValueId omega = b.extract(theta, {i32(b, 0)});
    std::vector<int32_t> run;
    for (int k = 1; k < params; ++k) run.push_back(k);
    const ValueId rows = b.binary(
        BinaryOp::Mul, b.gather(theta, b.constant_ivec(run)), b.constant(0.5));
    if (bare_rows) b.module().types[rows.v].flags &= (uint8_t)~kStaticVar;
    const uint8_t one = DensityMode{1, false, false}.byte();
    const auto bern = [&](int32_t y) {
      return b.call_kernel(
          b.add_site(site_for(OP_BERNOULLI_LPMF, one, {1}, {y})), {omega},
          {Type::scalar()})[0];
    };
    for (int k = 0; k < n; ++k) {
      if (k == print_at) b.print("halfway");
      const int lane = distinct > 0 ? k % distinct : k;
      const int j = 1 + (lane / 2) % n_sites;
      if (k % 2 == 0) {
        const int32_t N = 3 + lane % 4, y = lane % (N + 1);
        const uint32_t s = b.add_site(
            site_for(OP_BINOMIAL_LOGIT_LPMF, one, {1}, {1, y, 1, N, 3}));
        const ValueId t = b.call_kernel(s, {b.extract(theta, {i32(b, j)})},
                                        {Type::scalar()})[0];
        b.target_add(b.binary(BinaryOp::Add, bern(1), t));
      } else {
        std::vector<int32_t> idx, z;
        for (int t = 0; t < 5; ++t) {
          idx.push_back(j - 1 + t);
          z.push_back((lane + t) % 3 == 0 ? 1 : 0);
        }
        const ValueId x = b.gather(rows, b.constant_ivec(idx));
        const uint32_t s =
            b.add_site(site_for(OP_BERNOULLI_LOGIT_LPMF, one, {5}, z));
        const ValueId t = b.call_kernel(s, {x}, {Type::scalar()})[0];
        b.target_add(b.binary(BinaryOp::LogSumExp,
                              b.binary(BinaryOp::Add, bern(1), t), bern(0)));
      }
    }
  });
}

std::vector<std::vector<double>> occupancy_points(int params = 26) {
  std::vector<double> good = point(params, 0.75, 0.25);
  good[0] = 0.375;
  std::vector<double> bad = good;
  bad[0] = 1.5;  // omega out of [0, 1]: every bernoulli call throws
  std::vector<double> nan = good;
  nan[4] = std::nan("");  // binomial_logit rejects a NaN logit
  return {good, point(params, 0.25, 1.0), bad, nan};
}

void test_compound_terms() {
  const int n = 140;  // 70 distinct lanes per shape (> kSmallCompoundMax).
  const auto pts = occupancy_points(n / 2 + 5);
  for (bool bare : {false, true}) {
    const std::string tag = bare ? "bare rows " : "";
    const Prog before = occupancy(n, 0, bare, -1);
    Prog p = before;
    expect_count(tag + "compound shapes rewritten",
                 pass_reroll_densities(p.m, p.fn), 2);
    expect_count(tag + "compound target adds", count(p, OpKind::TargetAdd), 2);
    // bernoulli(1 | omega) once per shape, bernoulli(0 | omega) once.
    expect_count(tag + "bernoulli calls", kernel_calls(p, OP_BERNOULLI_LPMF),
                 3);
    int64_t len = 0;
    expect_count(tag + "binomial calls",
                 kernel_calls(p, OP_BINOMIAL_LOGIT_LPMF, &len), 1);
    expect_count(tag + "binomial lanes", (int)len, n / 2);
    expect_count(tag + "bernoulli_logit calls",
                 kernel_calls(p, OP_BERNOULLI_LOGIT_LPMF, &len), 1);
    expect_count(tag + "bernoulli_logit elements", (int)len, 5 * n / 2);
    expect_count(tag + "row sums", kernel_calls(p, OP_REDUCE_ROWS, &len), 1);
    expect_count(tag + "row sum lanes", (int)len, n / 2);
    // The terms and the shared bernoulli's adjoint are summed in another
    // order.
    check_parity(tag + "compound", before, p, pts, 1e-13, 1e-13);
  }
  {
    // 40 lanes on each side of a print: no shape has more than
    // kPlainSumMax lanes between barriers.
    Prog p = occupancy(80, 0, false, 40);
    expect_count("print splits compound lanes",
                 pass_reroll_densities(p.m, p.fn), 0);
    expect_count("print compound target adds", count(p, OpKind::TargetAdd), 80);
  }
}

void test_compound_repeated_lanes() {
  // Lanes repeat with period 6: each shape has only 3 distinct terms, so
  // reroll leaves them scalar for pass_cse + pass_split_target_sums.
  const int n = 80;
  Prog p = occupancy(n, 6, false, -1);
  expect_count("repeated compound left to CSE",
               pass_reroll_densities(p.m, p.fn), 0);
  expect_count("repeated compound target adds", count(p, OpKind::TargetAdd), n);
}

void test_repeated_run_at_3x_stays() {
  // 72 lanes cycling over 24 distinct terms (3x average repetition) stay
  // scalar so pass_cse + pass_split_target_sums avoid redundant vector work.
  const int n = 72, distinct = 24;
  Prog p = build([&](Builder& b) {
    const ValueId th = b.param(Type::vec(distinct));
    const uint8_t variant = DensityMode{1, false, false}.byte();
    for (int k = 0; k < n; ++k) {
      const int idx = k % distinct;
      const uint32_t s =
          b.add_site(site_for(OP_BERNOULLI_LPMF, variant, {1}, {idx % 2}));
      b.target_add(b.call_kernel(s, {b.extract(th, {i32(b, idx)})},
                                 {Type::scalar()})[0]);
    }
  });
  expect_count("3x repeated run left to CSE", pass_reroll_densities(p.m, p.fn),
               0);
  expect_count("3x repeated run target adds", count(p, OpKind::TargetAdd), n);
}

void test_small_compound_narrowing() {
  // 1) 40 distinct lanes of bernoulli(1|w) + poisson_log(y_k|eta_k)
  //    (w==1, vector_ops==2): left scalar for straight-line JIT.
  const int n = 40;
  const uint8_t one = DensityMode{1, false, false}.byte();
  Prog zi_pois = build([&](Builder& b) {
    const ValueId th = b.param(Type::vec(n + 1));
    const ValueId w = b.extract(th, {i32(b, n)});
    for (int k = 0; k < n; ++k) {
      const ValueId b1 =
          b.call_kernel(b.add_site(site_for(OP_BERNOULLI_LPMF, one, {1}, {1})),
                        {w}, {Type::scalar()})[0];
      const ValueId p = b.call_kernel(
          b.add_site(site_for(OP_POISSON_LOG_LPMF, one, {1}, {k % 6})),
          {b.extract(th, {i32(b, k)})}, {Type::scalar()})[0];
      b.target_add(b.binary(BinaryOp::Add, b1, p));
    }
  });
  expect_count("small lightweight compound skipped",
               pass_reroll_densities(zi_pois.m, zi_pois.fn), 0);
  expect_count("small lightweight compound target adds",
               count(zi_pois, OpKind::TargetAdd), n);
  // 2) 40 lanes of log_sum_exp(bernoulli(1|w) +
  // neg_binomial_2_log(y_k|eta,phi),
  //    bernoulli(0|w)) with only 6 distinct y values: left scalar so pass_cse
  //    collapses lgamma(y + phi).
  const uint8_t two = DensityMode{3, false, false}.byte();
  Prog zi_nb = build([&](Builder& b) {
    const ValueId th = b.param(Type::vec(n + 2));
    const ValueId w = b.extract(th, {i32(b, n)});
    const ValueId phi = b.extract(th, {i32(b, n + 1)});
    for (int k = 0; k < n; ++k) {
      const ValueId b1 =
          b.call_kernel(b.add_site(site_for(OP_BERNOULLI_LPMF, one, {1}, {1})),
                        {w}, {Type::scalar()})[0];
      const ValueId b0 =
          b.call_kernel(b.add_site(site_for(OP_BERNOULLI_LPMF, one, {1}, {0})),
                        {w}, {Type::scalar()})[0];
      const ValueId nb =
          b.call_kernel(b.add_site(site_for(OP_NEG_BINOMIAL_2_LOG_LPMF, two,
                                            {1, 1}, {k % 6})),
                        {b.extract(th, {i32(b, k)}), phi}, {Type::scalar()})[0];
      b.target_add(
          b.binary(BinaryOp::LogSumExp, b.binary(BinaryOp::Add, b1, nb), b0));
    }
  });
  expect_count("small repeated-y lgamma compound skipped",
               pass_reroll_densities(zi_nb.m, zi_nb.fn), 0);
  expect_count("small repeated-y lgamma compound target adds",
               count(zi_nb, OpKind::TargetAdd), n);
}

void test_small_compound_l1i_guard() {
  auto build_zi_binom = [](int n) {
    const uint8_t one = DensityMode{1, false, false}.byte();
    return build([&](Builder& b) {
      const ValueId th = b.param(Type::vec(n + 1));
      const ValueId w = b.extract(th, {i32(b, n)});
      for (int k = 0; k < n; ++k) {
        const ValueId b1 = b.call_kernel(
            b.add_site(site_for(OP_BERNOULLI_LPMF, one, {1}, {1})), {w},
            {Type::scalar()})[0];
        const int32_t trials = 4 + (k % 5);
        const int32_t y = k % (trials + 1);
        const ValueId bn =
            b.call_kernel(b.add_site(site_for(OP_BINOMIAL_LOGIT_LPMF, one, {1},
                                              {1, y, 1, trials, 3})),
                          {b.extract(th, {i32(b, k)})}, {Type::scalar()})[0];
        b.target_add(b.binary(BinaryOp::Add, b1, bn));
      }
    });
  };
  // 40 distinct lanes of binomial_logit exceed small_compound_unroll_bytes
  // (40 * (40 + 480 + 8) = 21120 > 16384), so reroll keeps the loop rolled.
  Prog big = build_zi_binom(40);
  expect_count("large binomial_logit compound rerolled by L1I guard",
               pass_reroll_densities(big.m, big.fn), 1);
  expect_count("large binomial_logit compound target add",
               count(big, OpKind::TargetAdd), 1);
  // 24 distinct lanes stay under budget (24 * (40 + 480 + 8) = 12672 <= 16384),
  // so they stay unrolled for straight-line execution.
  Prog small = build_zi_binom(24);
  expect_count("small binomial_logit compound stays unrolled",
               pass_reroll_densities(small.m, small.fn), 0);
  expect_count("small binomial_logit compound target adds",
               count(small, OpKind::TargetAdd), 24);
}

void test_target_cost_model_and_code_bytes() {
  constexpr TargetCostModel cm = default_cost_model();
  expect_true("cost model unroll budget <= l1i_bytes",
              cm.small_compound_unroll_bytes > 0 &&
                  cm.small_compound_unroll_bytes <= cm.l1i_bytes);
  expect_true("cost model strip mine tile covers fold threshold",
              cm.strip_mine_tile >= 2 * kFoldMinTerms);
  expect_true("cost model min_block_trips >= min_tile_trips",
              cm.min_block_trips >= cm.min_tile_trips);
  expect_true("cost model simd width >= 2", cm.simd_f64_lanes >= 2);
  expect_true("grouped int density predicate matches binomial ops",
              is_grouped_int_density(OP_BINOMIAL_LPMF) &&
                  is_grouped_int_density(OP_BINOMIAL_LOGIT_LPMF) &&
                  is_grouped_int_density(OP_BETA_BINOMIAL_LPMF) &&
                  !is_grouped_int_density(OP_POISSON_LOG_LPMF) &&
                  !is_grouped_int_density(OP_NEG_BINOMIAL_2_LOG_LPMF));

  Prog p = build([&](Builder& b) {
    const ValueId x = b.param(Type::scalar());
    const ValueId c = b.constant(1.0);
    const ValueId a = b.binary(BinaryOp::Add, x, c);
    const ValueId pw = b.binary(BinaryOp::Pow, a, c);
    KernelSite s_direct;
    s_direct.opcode = OP_POISSON_LOG_LPMF;
    s_direct.noexcept_call = true;
    s_direct.may_throw = false;
    const ValueId k0 = b.call_kernel(b.add_site(std::move(s_direct)), {a},
                                     {Type::scalar()})[0];
    KernelSite s_throw;
    s_throw.opcode = OP_POISSON_LOG_LPMF;
    s_throw.may_throw = true;
    const ValueId k1 =
        b.call_kernel(b.add_site(std::move(s_throw)), {a}, {Type::scalar()})[0];
    KernelSite s_group;
    s_group.opcode = OP_BINOMIAL_LOGIT_LPMF;
    s_group.may_throw = true;
    const ValueId k2 =
        b.call_kernel(b.add_site(std::move(s_group)), {a}, {Type::scalar()})[0];
    (void)pw;
    const auto nested = b.for_loop(
        i32(b, 0), i32(b, 4), {k0},
        [&](ValueId, const std::vector<ValueId>& cur) {
          return std::vector<ValueId>{b.binary(BinaryOp::Add, cur[0], k1)};
        });
    b.target_add(b.binary(BinaryOp::Add, nested[0], k2));
  });

  int64_t b_const = 0, b_add = 0, b_pow = 0, b_direct = 0, b_throw = 0,
          b_group = 0, b_for = 0;
  const RegionId body = p.m.functions[p.fn].body;
  for (OpId oi : p.m.region(body).ops) {
    const Op op = p.m.op(oi);
    const int64_t eb = estimated_op_bytes(p.m, op);
    if (op.kind == OpKind::Const && b_const == 0) b_const = eb;
    if (op.kind == OpKind::Binary && (BinaryOp)op.sub == BinaryOp::Add &&
        b_add == 0)
      b_add = eb;
    if (op.kind == OpKind::Binary && (BinaryOp)op.sub == BinaryOp::Pow)
      b_pow = eb;
    if (op.kind == OpKind::CallKernel) {
      const KernelSite& s = p.m.sites[op.aux];
      if (s.opcode == OP_BINOMIAL_LOGIT_LPMF)
        b_group = eb;
      else if (s.noexcept_call && !s.may_throw)
        b_direct = eb;
      else
        b_throw = eb;
    }
    if (op.kind == OpKind::For) {
      b_for = eb + estimated_code_bytes(p.m, op.region_id(0));
    }
  }
  expect_true(
      "op byte ordering Const < Add < Pow < grouped density",
      b_const > 0 && b_const < b_add && b_add < b_pow && b_pow < b_group);
  expect_true("kernel byte ordering direct < may_throw < grouped density",
              b_direct > 0 && b_direct < b_throw && b_throw < b_group);
  const int64_t total_bytes = estimated_code_bytes(p.m, body);
  expect_true("region estimated_code_bytes includes nested loop body",
              total_bytes > b_for && b_for >= 16 + b_add + 4);
}

void test_compound_without_density_stays() {
  // Terms that are only arithmetic are not density lanes.
  const int n = 40;
  Prog p = build([&](Builder& b) {
    const ValueId th = b.param(Type::vec(n));
    for (int k = 0; k < n; ++k)
      b.target_add(b.binary(BinaryOp::Mul,
                            b.unary(UnaryOp::Exp, b.extract(th, {i32(b, k)})),
                            b.constant(2.0)));
  });
  expect_count("arithmetic terms not rerolled",
               pass_reroll_densities(p.m, p.fn), 0);
  expect_count("arithmetic target adds", count(p, OpKind::TargetAdd), n);
}

void test_insert_chain_density_reroll() {
  // 1) Partial contiguous Insert chain (Survey_model pattern):
  //    vec[60] initialized to -inf, indices 10..59 written with
  //    log(1/60) + binomial_lpmf(k | n, theta) (k has 5 elements).
  {
    constexpr int N = 60, Start = 10, M = N - Start;
    const std::vector<int32_t> ks = {2, 4, 6, 8, 9};
    const double neg_inf = -std::numeric_limits<double>::infinity();
    const double log_p = -std::log((double)N);
    const Prog before = build([&](Builder& b) {
      const ValueId th = b.param(Type::scalar());
      const ValueId theta = b.unary(UnaryOp::InvLogit, th);
      std::vector<double> init_vals((size_t)N, neg_inf);
      ValueId lp = b.constant_vec(init_vals);
      for (int idx = Start; idx < N; ++idx) {
        const int n_trials = idx + 1;
        std::vector<int32_t> idata;
        idata.push_back((int32_t)ks.size());
        idata.insert(idata.end(), ks.begin(), ks.end());
        idata.push_back(1);
        idata.push_back(n_trials);
        idata.push_back(2);  // second int group (n_trials) is scalar
        KernelSite site;
        if (!bind_kernel_site(OP_BINOMIAL_LPMF,
                              DensityMode{0x1, false, false}.byte(), {1}, 1,
                              std::move(idata), nullptr, &site))
          throw std::runtime_error("no binomial_lpmf kernel");
        site.adjoint_mask = 0x1;
        const ValueId term = b.call_kernel(b.add_site(std::move(site)), {theta},
                                           {Type::scalar()})[0];
        const ValueId sum = b.binary(BinaryOp::Add, b.constant(log_p), term);
        lp = b.insert(lp, {i32(b, idx)}, sum);
      }
      b.target_add(b.reduce(ReduceOp::LogSumExp, lp));
    });
    Prog after = before;
    expect_count("partial density chain rewritten",
                 pass_reroll_densities(after.m, after.fn), 1);
    int64_t len = 0;
    expect_count("partial density chain: one OP_BINOMIAL_LPMF",
                 kernel_calls(after, OP_BINOMIAL_LPMF, &len), 1);
    expect_count("partial density chain: elementwise len M*5", (int)len,
                 M * (int)ks.size());
    expect_count("partial density chain: one OP_REDUCE_ROWS",
                 kernel_calls(after, OP_REDUCE_ROWS, &len), 1);
    expect_count("partial density chain: one Insert (kInsertRun)",
                 count(after, OpKind::Insert), 1);
    check_parity("partial density insert chain", before, after,
                 {{-1.2}, {0.0}, {0.8}}, 1e-12, 1e-12);
  }
  // 2) Full Insert chain of base_i + poisson_lpmf(y_i | rate_i):
  //    collapses to 1 elementwise OP_POISSON_LPMF + 1 vector Add, 0 Inserts.
  {
    constexpr int N = 45;
    const Prog before = build([&](Builder& b) {
      const ValueId th = b.param(Type::vec(N));
      const ValueId rates = b.unary(UnaryOp::Exp, th);
      ValueId lp = b.broadcast(b.constant(0.0), Type::vec(N));
      for (int i = 0; i < N; ++i) {
        KernelSite site;
        if (!bind_kernel_site(OP_POISSON_LPMF,
                              DensityMode{0x1, false, false}.byte(), {1}, 1,
                              {(i * 3) % 7}, nullptr, &site))
          throw std::runtime_error("no poisson_lpmf kernel");
        site.adjoint_mask = 0x1;
        const ValueId term =
            b.call_kernel(b.add_site(std::move(site)),
                          {b.extract(rates, {i32(b, i)})}, {Type::scalar()})[0];
        const ValueId v = b.binary(BinaryOp::Add, b.constant(-0.1 * i), term);
        lp = b.insert(lp, {i32(b, i)}, v);
      }
      b.target_add(b.reduce(ReduceOp::LogSumExp, lp));
    });
    Prog after = before;
    expect_count("full density chain rewritten",
                 pass_reroll_densities(after.m, after.fn), 1);
    int64_t len = 0;
    expect_count("full density chain: one OP_POISSON_LPMF",
                 kernel_calls(after, OP_POISSON_LPMF, &len), 1);
    expect_count("full density chain: elementwise len N", (int)len, N);
    expect_count("full density chain: zero Inserts",
                 count(after, OpKind::Insert), 0);
    std::vector<double> pt((size_t)N);
    for (int i = 0; i < N; ++i) pt[(size_t)i] = -0.5 + 0.04 * i;
    check_parity("full density insert chain", before, after, {pt}, 1e-12,
                 1e-12);
  }
}

void test_sequential_chains_rewritten_value() {
  // Two sequential Insert chains in the same phase where the first emits a new
  // ValueId and calls replace_uses, and the second inspects that rewritten
  // ValueId through lanes() -> compute() -> leaf() -> number() -> def().
  // 1) Full Insert chain followed by a full Insert chain reading it.
  {
    constexpr int N = 40;
    const Prog before = build([&](Builder& b) {
      const ValueId th1 = b.param(Type::vec(N));
      const ValueId th2 = b.param(Type::vec(N));
      ValueId a = b.broadcast(b.constant(0.0), Type::vec(N));
      for (int i = 0; i < N; ++i)
        a = b.insert(a, {i32(b, i)},
                     b.unary(UnaryOp::Exp, b.extract(th1, {i32(b, i)})));
      ValueId c = b.broadcast(b.constant(0.0), Type::vec(N));
      for (int i = 0; i < N; ++i) {
        const ValueId lhs = b.extract(th2, {i32(b, i)});
        // Alternate reading the rewritten chain result and an original param
        // so extract_lanes declines and leaf() -> number() -> def() runs on it.
        const ValueId rhs = (i % 2 == 0) ? b.extract(a, {i32(b, i % 4)})
                                         : b.extract(th1, {i32(b, i)});
        c = b.insert(c, {i32(b, i)}, b.binary(BinaryOp::Add, lhs, rhs));
      }
      b.target_add(b.reduce(ReduceOp::Sum, c));
    });
    Prog after = before;
    expect_count("two full chains rewritten",
                 pass_reroll_densities(after.m, after.fn), 2);
    expect_count("two full chains: zero Inserts", count(after, OpKind::Insert),
                 0);
    std::vector<double> pt((size_t)(2 * N));
    for (int i = 0; i < N; ++i) {
      pt[(size_t)i] = -0.5 + 0.02 * i;
      pt[(size_t)(N + i)] = 0.25 - 0.015 * i;
    }
    check_parity("sequential full insert chains", before, after, {pt}, 1e-12,
                 1e-12);
  }
  // 2) Partial density slice chain (emits insert_run) followed by a full
  //    Insert chain reading the new insert_run ValueId.
  {
    constexpr int N = 50, Start = 5, M = N - Start;
    const Prog before = build([&](Builder& b) {
      const ValueId th1 = b.param(Type::vec(M));
      const ValueId th2 = b.param(Type::vec(M));
      ValueId lp = b.broadcast(b.constant(-1.0), Type::vec(N));
      for (int i = 0; i < M; ++i) {
        KernelSite site;
        if (!bind_kernel_site(OP_POISSON_LPMF,
                              DensityMode{0x1, false, false}.byte(), {1}, 1,
                              {(i * 2) % 5}, nullptr, &site))
          throw std::runtime_error("no poisson_lpmf kernel");
        site.adjoint_mask = 0x1;
        const ValueId rate = b.unary(UnaryOp::Exp, b.extract(th1, {i32(b, i)}));
        const ValueId term = b.call_kernel(b.add_site(std::move(site)), {rate},
                                           {Type::scalar()})[0];
        lp = b.insert(lp, {i32(b, Start + i)},
                      b.binary(BinaryOp::Add, b.constant(-0.1), term));
      }
      ValueId out = b.broadcast(b.constant(0.0), Type::vec(M));
      for (int i = 0; i < M; ++i) {
        const ValueId lhs = b.extract(th2, {i32(b, i)});
        const ValueId rhs = (i % 2 == 0)
                                ? b.extract(lp, {i32(b, Start + (i % 4))})
                                : b.extract(th1, {i32(b, i)});
        out = b.insert(out, {i32(b, i)}, b.binary(BinaryOp::Add, lhs, rhs));
      }
      b.target_add(b.reduce(ReduceOp::Sum, out));
    });
    Prog after = before;
    expect_count("density slice + full chain rewritten",
                 pass_reroll_densities(after.m, after.fn), 2);
    expect_count("density slice + full chain: one Insert (kInsertRun)",
                 count(after, OpKind::Insert), 1);
    std::vector<double> pt((size_t)(2 * M));
    for (int i = 0; i < M; ++i) {
      pt[(size_t)i] = -0.3 + 0.015 * i;
      pt[(size_t)(M + i)] = 0.4 - 0.02 * i;
    }
    check_parity("density slice then full chain", before, after, {pt}, 1e-12,
                 1e-12);
  }
}

void test_mixed_static_and_dyn() {
  constexpr int N = 40;
  Prog p = build([&](Builder& b) {
    const ValueId th = b.param(Type::vec(N));
    // Unrelated dynamic local allocation + write so has_dyn_types is true.
    const ValueId n_dyn = b.constant_i32(4);
    const ValueId buf = b.dyn_alloc({n_dyn}, Elem::F64, DynInitKind::Zero);
    const ValueId zero = b.constant(0.0);
    (void)b.dyn_store(buf, {b.constant_i32(0)}, zero);
    // Rerollable static insert chain unrelated to `buf`.
    ValueId acc = b.broadcast(zero, Type::vec(N));
    for (int i = 0; i < N; ++i) {
      acc = b.insert(acc, {i32(b, i)},
                     b.unary(UnaryOp::Exp, b.extract(th, {i32(b, i)})));
    }
    b.target_add(b.reduce(ReduceOp::Sum, acc));
  });
  expect_true("mixed static+dyn fixture has dyn types",
              has_dyn_types(p.m, p.fn));
  const int before_ins = count(p, OpKind::Insert);
  expect_count("mixed static+dyn: rerolled static chain",
               pass_reroll_densities(p.m, p.fn), 1);
  expect_true("mixed static+dyn: static Inserts eliminated",
              count(p, OpKind::Insert) < before_ins);
}

void test_dyn_narrow_wide_density_no_crash() {
  constexpr int N = 40;
  Prog p = build([&](Builder& b) {
    const ValueId mu = b.param(Type::vec(2));
    const ValueId n_dyn = b.constant_i32(2);
    const ValueId sig = b.constant(1.0);
    for (int i = 0; i < N; ++i) {
      const ValueId buf = b.dyn_alloc({n_dyn}, Elem::F64, DynInitKind::Zero);
      const ValueId filled =
          b.dyn_store(buf, {b.constant_i32(0)}, b.constant(0.1 * i));
      const ValueId y = b.dyn_narrow_to_static(filled, Type::vec(2));
      KernelSite site;
      if (!bind_kernel_site(OP_NORMAL_LPDF,
                            DensityMode{0x2, false, false}.byte(), {2, 2, 1}, 1,
                            {}, nullptr, &site))
        throw std::runtime_error("no normal_lpdf kernel");
      site.adjoint_mask = 0x2;
      const ValueId term = b.call_kernel(b.add_site(std::move(site)),
                                         {y, mu, sig}, {Type::scalar()})[0];
      b.target_add(term);
    }
  });
  expect_true("dyn_narrow wide density has dyn types",
              has_dyn_types(p.m, p.fn));
  Prog after = p;
  // Must not throw Type::size() inside lanes_match_op when producers are
  // DynNarrowToStatic; falls back to concat or skips cleanly.
  const int runs = pass_reroll_densities(after.m, after.fn);
  (void)runs;
  check_parity("dyn_narrow wide density", p, after, {{0.2, -0.3}}, 1e-12,
               1e-12);
}

}  // namespace

int main() {
  const std::pair<const char*, void (*)()> cases[] = {
      {"run_becomes_vector_call", test_run_becomes_vector_call},
      {"recurrence_and_short_runs_stay", test_recurrence_and_short_runs_stay},
      {"print_ends_run", test_print_ends_run},
      {"vector_argument", test_vector_argument},
      {"shared_parameter", test_shared_parameter},
      {"insert_chain", test_insert_chain},
      {"repeated_lanes_stay", test_repeated_lanes_stay},
      {"partial_credit_items", test_partial_credit_items},
      {"compound_terms", test_compound_terms},
      {"compound_repeated_lanes", test_compound_repeated_lanes},
      {"repeated_run_at_3x_stays", test_repeated_run_at_3x_stays},
      {"small_compound_narrowing", test_small_compound_narrowing},
      {"small_compound_l1i_guard", test_small_compound_l1i_guard},
      {"target_cost_model_and_code_bytes",
       test_target_cost_model_and_code_bytes},
      {"compound_without_density_stays", test_compound_without_density_stays},
      {"insert_chain_density_reroll", test_insert_chain_density_reroll},
      {"sequential_chains_rewritten_value",
       test_sequential_chains_rewritten_value},
      {"mixed_static_and_dyn", test_mixed_static_and_dyn},
      {"dyn_narrow_wide_density_no_crash",
       test_dyn_narrow_wide_density_no_crash},
  };
  for (const auto& c : cases) {
    const int before = failures;
    try {
      c.second();
    } catch (const std::exception& e) {
      ++failures;
      std::printf("FAIL %s threw: %s\n", c.first, e.what());
    }
    std::printf("%s %s\n", failures == before ? "ok" : "FAILED", c.first);
  }
  return finish("test_stanlir_reroll");
}
