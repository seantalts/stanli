// pass_inline_small_matrix (stanlir_small_matrix.hpp).
//
// The oracle of each case is the same program with the kernel call: the
// pass's program must throw what it throws, with the same message, and
// otherwise give its log density and gradient within 1e-11 of the kernel's
// value relative to that value's magnitude (a zero must be zero), with NaN
// and infinity where the kernel has them. Each case
// runs the inlined program on the region interpreter against the kernel
// program, then on generated code against the interpreter, where the two
// engines must agree in every bit. The end-to-end cases compile Stan source
// through the whole pipeline and compare it with Stan Math's reverse mode.
#include "expect.hpp"

#include <stanli/optable.hpp>
#include <stanli/stanlir.hpp>
#include <stanli/stanlir_core.hpp>
#include <stanli/stanlir_jit_runner.hpp>
#include <stanli/stanlir_passes.hpp>
#include <stanli/stanlir_small_matrix.hpp>
#include <stan/math.hpp>
#if defined(STANLI_EMBED_STANC) || defined(STANLI_HAS_TEST_STANC)
#include <stanli/compile.hpp>
#include <stanli/data.hpp>
#include <stanli/stanc_result.hpp>
#include <stanli/stanlir_model_runner.hpp>
#include "stanlir_census.hpp"
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <typeinfo>
#include <utility>
#include <vector>

using namespace stanli;
using namespace stanli::ir;

namespace {

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr double kRtol = 1e-11;

using Vec = std::vector<double>;

struct Prog {
  Module m;
  uint32_t fn = kNone;
};

// ---------------------------------------------------------------------------
// The differential oracle (as in test_stanlir_passes.cpp)

struct Compiled {
  std::unique_ptr<Module> m;
  AdResult ad;
  std::unique_ptr<InterpRunner> r;
  std::shared_ptr<const JitRunner> jit;
  std::string sink;
};

std::unique_ptr<Compiled> compile(const Prog& p, bool native,
                                  bool* native_ran) {
  auto c = std::make_unique<Compiled>();
  c->m = std::make_unique<Module>(p.m);
  c->ad = build_reverse_ad(*c->m, p.fn);
  lower_to_core(*c->m);
  c->r = std::make_unique<InterpRunner>(*c->m, c->ad, p.fn);
  c->r->set_print_sink(&c->sink);
  *native_ran = false;
  if (native && jit_available()) {
    JitPolicy policy;
    policy.mode = JitMode::Force;
    JitEntries e;
    e.fwd = c->ad.fwd_fn;
    e.bwd = c->ad.bwd_fn;
    auto code = JitRunner::compile(*c->m, e, policy, "test");
    if (code && code->compiled()) {
      c->r->set_jit(code);
      c->jit = code;
      *native_ran = true;
    } else if (code) {
      std::printf("note: JIT fallback: %s\n", code->fallback().c_str());
    }
  }
  return c;
}

struct Outcome {
  bool threw = false, threw_double = false;
  std::string error, error_double;
  double lp = 0, lp_double = 0;
  Vec grad;
};

Outcome evaluate(Compiled& c, const Vec& x) {
  Outcome o;
  try {
    o.lp = c.r->forward(x.data());
    o.grad.assign(x.size(), 0.0);
    c.r->backward(o.grad.data());
  } catch (const std::exception& e) {
    o.threw = true;
    o.error = std::string(typeid(e).name()) + ": " + e.what();
  }
  try {
    o.lp_double = c.r->forward_double(x.data());
  } catch (const std::exception& e) {
    o.threw_double = true;
    o.error_double = std::string(typeid(e).name()) + ": " + e.what();
  }
  return o;
}

// Equal, or both NaN; with rtol > 0, within rtol * |want|, so that a zero
// or an infinity matches only itself (a zero of either sign). With rtol 0
// the bits must agree, the sign of a zero included.
bool matches(double got, double want, double rtol) {
  if (std::isnan(got) || std::isnan(want))
    return std::isnan(got) && std::isnan(want);
  if (got == want)
    return rtol > 0 || got != 0 || std::signbit(got) == std::signbit(want);
  if (rtol <= 0 || std::isinf(got) || std::isinf(want)) return false;
  return std::fabs(got - want) <= rtol * std::fabs(want);
}

void expect_match(const std::string& what, double got, double want,
                  double rtol) {
  if (!matches(got, want, rtol))
    report_mismatch(what, got, want,
                    rtol > 0 ? "not within tolerance" : "bits differ");
}

void expect_text(const std::string& what, const std::string& got,
                 const std::string& want) {
  if (got == want) return;
  ++failures;
  std::printf("FAIL %s: '%s' want '%s'\n", what.c_str(), got.c_str(),
              want.c_str());
}

// `after` on engine `native` against `before` on the interpreter.
void check_parity(const std::string& name, const Prog& before,
                  const Prog& after, const std::vector<Vec>& points,
                  double rtol, bool native) {
  bool ran = false, unused = false;
  auto a = compile(before, false, &unused);
  auto b = compile(after, native, &ran);
  if (native && jit_available())
    expect_true(name + " runs generated code", ran);
  for (size_t p = 0; p < points.size(); ++p) {
    const std::string at = name + " point " + std::to_string(p);
    const Outcome want = evaluate(*a, points[p]);
    const Outcome got = evaluate(*b, points[p]);
    expect_true(at + " throws alike", got.threw == want.threw);
    expect_text(at + " error", got.error, want.error);
    if (!got.threw && !want.threw) {
      expect_match(at + " lp", got.lp, want.lp, rtol);
      // Where the log density is not finite the sampler rejects the point
      // without reading the gradient, and the order of the operations
      // decides whether a partial is infinite or NaN.
      if (std::isfinite(want.lp))
        for (size_t k = 0; k < want.grad.size(); ++k)
          expect_match(at + " grad[" + std::to_string(k) + "]", got.grad[k],
                       want.grad[k], rtol);
    }
    expect_true(at + " double throws alike",
                got.threw_double == want.threw_double);
    expect_text(at + " double error", got.error_double, want.error_double);
    if (!got.threw_double && !want.threw_double)
      expect_match(at + " lp_double", got.lp_double, want.lp_double, rtol);
  }
}

// ---------------------------------------------------------------------------
// Kernel call programs

// One kernel call. Input k is a slice of the parameter vector when bit k of
// `param` is set, else the data in `data[k]`. The log density is the sum of
// the result's elements times distinct weights, or only its first element's
// with `partial`.
struct Call {
  uint16_t opcode = 0;
  uint8_t variant = 0;
  std::vector<int32_t> idata;
  std::vector<int64_t> in_len;
  int64_t out_len = 0;
  uint8_t param = 0;
  std::vector<Vec> data;
  bool partial = false;
};

Prog program(const Call& c) {
  Prog p;
  Vec pool;
  std::vector<int64_t> at(c.in_len.size(), -1);
  int64_t n_param = 0;
  for (size_t k = 0; k < c.in_len.size(); ++k) {
    if ((c.param >> k) & 1u) {
      n_param += c.in_len[k];
      continue;
    }
    at[k] = (int64_t)pool.size();
    pool.insert(pool.end(), c.data.at(k).begin(), c.data.at(k).end());
  }
  p.m.data_pool = pool;
  Builder b(p.m);
  p.fn = b.begin_function(FunctionRole::LogProb);
  const ValueId th = b.param(Type::vec((int32_t)n_param));
  std::vector<ValueId> ins;
  int64_t off = 0;
  for (size_t k = 0; k < c.in_len.size(); ++k) {
    const int32_t n = (int32_t)c.in_len[k];
    if ((c.param >> k) & 1u) {
      ins.push_back(b.gather_run(th, b.constant_i32((int32_t)off), n));
      off += n;
    } else {
      ins.push_back(b.data(Type::vec(n), at[k]));
    }
  }
  KernelSite site;
  if (!bind_kernel_site(c.opcode, c.variant, c.in_len, c.out_len, c.idata,
                        nullptr, &site))
    throw std::logic_error("no kernel for opcode " + std::to_string(c.opcode));
  site.adjoint_mask = c.param;
  const uint32_t s = b.add_site(std::move(site));
  const ValueId y = b.call_kernel(s, ins, {Type::vec((int32_t)c.out_len)})[0];
  if (c.partial) {
    b.target_add(b.binary(BinaryOp::Mul, b.extract(y, {b.constant_i32(0)}),
                          b.constant(0.75)));
  } else {
    Vec w((size_t)c.out_len);
    for (size_t k = 0; k < w.size(); ++k)
      w[k] = 0.25 + 0.375 * (double)k * (k % 2 ? -1.0 : 1.0);
    b.target_add(
        b.reduce(ReduceOp::Sum, b.binary(BinaryOp::Mul, y, b.constant_vec(w))));
  }
  return p;
}

void count_calls(const Module& m, RegionId r, uint16_t opcode, bool in_if,
                 int* top, int* cold) {
  for (OpId oi : m.region(r).ops) {
    const Op op = m.op(oi);
    if (op.kind == OpKind::CallKernel && m.site(op.site_id()).opcode == opcode)
      ++*(in_if ? cold : top);
    for (int k = 0; k < op.n_regions; ++k)
      count_calls(m, op.region_id(k), opcode, in_if || op.kind == OpKind::If,
                  top, cold);
  }
}

Prog inlined(const Prog& before) {
  Prog after = before;
  pass_inline_small_matrix(after.m, after.fn, PassOptions{});
  return after;
}

// The pass replaces the call (`cold`: a guarded copy of it stays in an If
// arm; `kept`: a guard on data fails, so the call stays as it was), and
// both programs agree at every point on both engines.
void check_call(const std::string& name, const Call& c,
                const std::vector<Vec>& points, bool cold, bool kept = false) {
  const Prog before = program(c);
  const Prog after = inlined(before);
  int top = 0, in_if = 0;
  count_calls(after.m, after.m.functions[after.fn].body, c.opcode, false, &top,
              &in_if);
  expect_true(name + ": the call is inlined", top == (kept ? 1 : 0));
  expect_true(name + ": guarded kernel calls", in_if == (cold ? 1 : 0));
  check_parity(name + " (interpreter)", before, after, points, kRtol, false);
  check_parity(name + " (native)", after, after, points, 0.0, true);
}

// A deterministic stream in [-1, 1].
struct Stream {
  uint64_t s;
  explicit Stream(uint64_t seed) : s(seed * 2654435761u + 12345u) {}
  double next() {
    s = s * 6364136223846793005ull + 1442695040888963407ull;
    return (double)(s >> 11) / (double)(1ull << 53) * 2.0 - 1.0;
  }
  Vec take(int64_t n) {
    Vec v((size_t)n);
    for (double& x : v) x = next();
    return v;
  }
};

// A symmetric positive definite n x n matrix, column-major: M M' + n I.
Vec spd(int64_t n, Stream& r) {
  const Vec m = r.take(n * n);
  Vec a((size_t)(n * n));
  for (int64_t i = 0; i < n; ++i)
    for (int64_t j = 0; j < n; ++j) {
      double s = i == j ? (double)n : 0.0;
      for (int64_t k = 0; k < n; ++k) s += m[i + k * n] * m[j + k * n];
      a[(size_t)(i + j * n)] = s;
    }
  return a;
}

// A lower triangular n x n matrix with diagonal entries of magnitude in
// [0.5, 1.5]; the strict upper triangle holds `upper`.
Vec lower(int64_t n, Stream& r, double upper) {
  Vec l = r.take(n * n);
  for (int64_t i = 0; i < n; ++i) {
    for (int64_t j = i + 1; j < n; ++j) l[(size_t)(i + j * n)] = upper;
    const double d = l[(size_t)(i + i * n)];
    l[(size_t)(i + i * n)] = (d < 0 ? -1.0 : 1.0) * (1.0 + 0.5 * d);
  }
  return l;
}

Vec cat(Vec a, const Vec& b) {
  a.insert(a.end(), b.begin(), b.end());
  return a;
}

// ---------------------------------------------------------------------------
// Cases

void test_products() {
  for (int64_t m = 1; m <= 6; ++m)
    for (int64_t k = 1; k <= 6; ++k)
      for (int64_t n : {int64_t{1}, int64_t{2}, int64_t{6}}) {
        if (m > 3 && k > 3 && n == 2) continue;
        const std::string name = "multiply " + std::to_string(m) + "x" +
                                 std::to_string(k) + " by " +
                                 std::to_string(k) + "x" + std::to_string(n);
        Stream r((uint64_t)(m * 100 + k * 10 + n));
        for (uint8_t param : {uint8_t{3}, uint8_t{2}, uint8_t{1}}) {
          Call c;
          c.opcode = OP_GEMM;
          c.idata = {(int32_t)m, (int32_t)k, (int32_t)n};
          c.in_len = {m * k, k * n};
          c.out_len = m * n;
          c.param = param;
          c.data = {r.take(m * k), r.take(k * n)};
          const int64_t np = (param & 1 ? m * k : 0) + (param & 2 ? k * n : 0);
          Vec edge = r.take(np);
          edge[0] = kInf;
          if (np > 2) edge[np - 1] = kNaN;
          check_call(name + " mask " + std::to_string(param), c,
                     {r.take(np), r.take(np), edge}, false);
        }
      }
  // A matrix times a vector of data, as the lowering calls OP_MATVEC.
  for (int64_t m = 1; m <= 6; ++m)
    for (int64_t k = 1; k <= 6; ++k) {
      Stream r((uint64_t)(m * 7 + k));
      Call c;
      c.opcode = OP_MATVEC;
      c.idata = {(int32_t)m, (int32_t)k};
      c.in_len = {m * k, k};
      c.out_len = m;
      c.param = 2;
      c.data = {r.take(m * k), {}};
      c.data[0][0] = kInf;
      check_call("matvec " + std::to_string(m) + "x" + std::to_string(k), c,
                 {r.take(k), r.take(k)}, false);
    }
}

void test_cholesky() {
  for (int64_t n = 1; n <= 6; ++n) {
    Stream r((uint64_t)(n + 40));
    Call c;
    c.opcode = OP_CHOLESKY;
    c.idata = {(int32_t)n};
    c.in_len = {n * n};
    c.out_len = n * n;
    c.param = 1;
    std::vector<Vec> pts = {spd(n, r), spd(n, r)};
    Vec indefinite = spd(n, r);
    indefinite[(size_t)((n - 1) * (n + 1))] = -1.0;  // the last pivot
    pts.push_back(indefinite);
    Vec nan_diag = spd(n, r);
    nan_diag[0] = kNaN;
    pts.push_back(nan_diag);
    Vec inf_diag = spd(n, r);
    inf_diag[(size_t)((n - 1) * (n + 1))] = kInf;
    pts.push_back(inf_diag);
    if (n > 1) {
      // Off the tolerance of check_symmetric, then inside it, then a NaN
      // and an infinity off the diagonal (which fail the test).
      for (double eps : {1e-3, 1e-9}) {
        Vec a = spd(n, r);
        a[(size_t)(n * (n - 1))] += eps;  // a(0, n-1)
        pts.push_back(a);
      }
      Vec nan_off = spd(n, r);
      nan_off[1] = kNaN;  // a(1, 0) only
      pts.push_back(nan_off);
      Vec inf_off = spd(n, r);
      inf_off[1] = inf_off[(size_t)n] = kInf;
      pts.push_back(inf_off);
      // A zero pivot after the first.
      Vec zero_pivot((size_t)(n * n), 0.0);
      for (int64_t i = 0; i < n; ++i)
        for (int64_t j = 0; j < n; ++j) zero_pivot[(size_t)(i + j * n)] = 1.0;
      pts.push_back(zero_pivot);
    }
    check_call("cholesky " + std::to_string(n), c, pts, true);
  }
}

// Two matrices whose last pivot, 0.0325 - (0.01^2 + 0.18^2) and
// 0.0122 - (0.01^2 + 0.11^2), is zero in exact arithmetic. Rounding makes
// Eigen's kernel reject the first and accept the second. The scalar ops
// hand both to the kernel, which decides, and the second takes the kernel's
// factor and gradient.
void test_cholesky_boundary() {
  Call c;
  c.opcode = OP_CHOLESKY;
  c.idata = {3};
  c.in_len = {9};
  c.out_len = 9;
  c.param = 1;
  const auto matrix = [](double a13, double a23, double a33) {
    return Vec{1, 0, a13, 0, 1, a23, a13, a23, a33};
  };
  const Vec rejected = matrix(0.01, 0.18, 0.0325);
  const Vec accepted = matrix(0.01, 0.11, 0.0122);
  bool unused = false;
  auto kernel = compile(program(c), false, &unused);
  expect_true("cholesky boundary: the kernel rejects the first",
              evaluate(*kernel, rejected).threw);
  expect_true("cholesky boundary: the kernel accepts the second",
              !evaluate(*kernel, accepted).threw);
  check_call("cholesky boundary", c, {rejected, accepted}, true);

  // A 4 x 4 L L' whose last pivot is `ratio` times its diagonal entry:
  // just above kPivotMargin (the scalar factor) and below it (the kernel's).
  for (double ratio : {1.2e-4, 1e-3, 5e-5, 3e-8, 5e-9}) {
    Stream r(77);
    const int64_t n = 4;
    Vec l((size_t)(n * n), 0.0);
    for (int64_t j = 0; j < n; ++j)
      for (int64_t i = j; i < n; ++i)
        l[(size_t)(i + j * n)] = i == j ? 1.0 + 0.25 * r.next() : r.next();
    double tail = 0;
    for (int64_t j = 0; j + 1 < n; ++j)
      tail += l[(size_t)(n - 1 + j * n)] * l[(size_t)(n - 1 + j * n)];
    l[(size_t)(n * n - 1)] = std::sqrt(ratio * tail / (1 - ratio));
    Vec a((size_t)(n * n), 0.0);
    for (int64_t i = 0; i < n; ++i)
      for (int64_t j = 0; j < n; ++j)
        for (int64_t k = 0; k <= std::min(i, j); ++k)
          a[(size_t)(i + j * n)] +=
              l[(size_t)(i + k * n)] * l[(size_t)(j + k * n)];
    Call c4 = c;
    c4.idata = {(int32_t)n};
    c4.in_len = {n * n};
    c4.out_len = n * n;
    check_call("cholesky near the margin " + std::to_string(ratio), c4, {a},
               true);
  }

  // A 3 x 3 matrix whose last pivot is `ratio` of its diagonal entry. At
  // 1.2e-8 and 1.2e-5 (below kPivotMargin) the scalar factor differed from
  // the kernel's in the last entry by about 2e-16 / ratio relative, more
  // than the 1e-11 bound; at 1.2e-4 (above it) the scalar factor is within.
  // The first matrix is the one given in review.
  const double tail = 0.09 + 0.27 * 0.27 / 1.99;  // |L(2,0:2)|^2
  for (double a33 :
       {0.12663316734874375, tail / (1 - 1.2e-5), tail / (1 - 1.2e-4)}) {
    const Vec near = {1, 0.1, 0.3, 0.1, 2, 0.3, 0.3, 0.3, a33};
    const std::string name = "cholesky near pivot " + std::to_string(a33);
    expect_true(name + ": the kernel accepts it",
                !evaluate(*kernel, near).threw);
    check_call(name, c, {near}, true);
  }
}

void test_tri_low() {
  for (int64_t n = 1; n <= 6; ++n)
    for (int64_t k : {int64_t{1}, int64_t{2}, int64_t{6}})
      for (bool vec : {true, false}) {
        if (vec && k != 1) continue;
        // Variant bits: 0 a var result, 1 a vector dividend, 2 a var
        // divisor, 3 a var dividend.
        for (uint8_t param : {uint8_t{3}, uint8_t{1}, uint8_t{2}}) {
          Stream r((uint64_t)(n * 31 + k * 3 + param));
          Call c;
          c.opcode = OP_MDIVIDE_LEFT_TRI_LOW;
          c.variant = (uint8_t)(1u | (vec ? 2u : 0u) | (param & 1 ? 4u : 0u) |
                                (param & 2 ? 8u : 0u));
          c.idata = {(int32_t)n, (int32_t)k};
          c.in_len = {n * n, n * k};
          c.out_len = n * k;
          c.param = param;
          // The strict upper triangle is never read: NaN there changes
          // nothing.
          const Vec l = lower(n, r, kNaN), bb = r.take(n * k);
          c.data = {l, bb};
          const auto point = [&](Vec lv, Vec bv) {
            Vec x;
            if (param & 1) x = cat(x, lv);
            if (param & 2) x = cat(x, bv);
            return x;
          };
          std::vector<Vec> pts = {point(lower(n, r, kNaN), r.take(n * k)),
                                  point(lower(n, r, 0.5), r.take(n * k))};
          // A zero diagonal entry over a zero right-hand side, and over a
          // nonzero one; a NaN and an infinite diagonal entry; an infinity
          // below the diagonal; an infinite right-hand side.
          Vec z = lower(n, r, 0.0), zb = r.take(n * k);
          z[0] = 0.0;
          zb[0] = 0.0;
          pts.push_back(point(z, zb));
          pts.push_back(point(z, r.take(n * k)));
          Vec nd = lower(n, r, 0.0);
          nd[(size_t)((n - 1) * (n + 1))] = kNaN;
          pts.push_back(point(nd, r.take(n * k)));
          Vec id = lower(n, r, 0.0);
          id[0] = kInf;
          pts.push_back(point(id, r.take(n * k)));
          if (n > 1) {
            Vec il = lower(n, r, 0.0);
            il[1] = kInf;
            pts.push_back(point(il, r.take(n * k)));
          }
          Vec ib = r.take(n * k);
          ib[0] = kInf;
          pts.push_back(point(lower(n, r, 0.0), ib));
          // A var divisor keeps the kernel in an If arm for a zero or
          // subnormal diagonal entry.
          const std::string name = "mdivide_left_tri_low " + std::to_string(n) +
                                   "x" + std::to_string(k) +
                                   (vec ? " vector" : "") + " mask " +
                                   std::to_string(param);
          check_call(name, c, pts, param & 1);
          if (!(param & 1)) {
            // A data divisor with a zero diagonal entry: the guard fails
            // when the pass runs, and the kernel call stays.
            c.data[0][0] = 0.0;
            Vec zero_b = r.take(n * k);
            zero_b[0] = 0.0;
            check_call(name + " zero data diagonal", c, {zero_b, r.take(n * k)},
                       false, true);
          }
        }
      }
}

// Solves whose kernel result is NaN or infinite because of a zero or a
// subnormal L(i,i), each run for every activity mask.
//
// L = [[1, 0], [0.1, 0]] and b = [0.1, 0.010000000000000002]: the residual
// b(1) - x(0) * L(1,0) is zero when the product is rounded before the
// subtraction, so x(1) is 0 / 0 = NaN. A fused multiply-add leaves a positive
// residual and gives +inf.
//
// L = [[0.1, 0], [0.1, 0]] and b = [0.3, 0.30000000000000004]: direct division
// 0.3 / 0.1 = 3.0 leaves residual 5.55e-17, so x(1) = +inf.
//
// L = diag(1, 1e-310) and b = [1, 1e-310]: direct division 1e-310 / 1e-310 = 1
// (no reciprocal overflow), so the kernel gives finite x = [1, 1] (lp = 2).
void test_tri_low_zero_pivot() {
  enum class Expected { NaN, Inf, Finite };
  struct Case {
    const char* name;
    Vec l, b;
    Expected kind;
  };
  const Case cases[] = {
      {"zero pivot",
       {1, 0.1, 0, 0},
       {0.1, 0.010000000000000002},
       Expected::NaN},
      {"zero pivot reciprocal",
       {0.1, 0.1, 0, 0},
       {0.3, 0.30000000000000004},
       Expected::Inf},
      {"subnormal pivot", {1, 0, 0, 1e-310}, {1, 1e-310}, Expected::Finite},
  };
  for (const Case& t : cases)
    for (uint8_t param : {uint8_t{3}, uint8_t{1}, uint8_t{2}}) {
      Call c;
      c.opcode = OP_MDIVIDE_LEFT_TRI_LOW;
      c.variant =
          (uint8_t)(1u | 2u | (param & 1 ? 4u : 0u) | (param & 2 ? 8u : 0u));
      c.idata = {2, 1};
      c.in_len = {4, 2};
      c.out_len = 2;
      c.param = param;
      c.data = {t.l, t.b};
      Vec x;
      if (param & 1) x = cat(x, t.l);
      if (param & 2) x = cat(x, t.b);
      bool unused = false;
      auto kernel = compile(program(c), false, &unused);
      const Outcome o = evaluate(*kernel, x);
      const std::string name =
          std::string("tri_low ") + t.name + " mask " + std::to_string(param);
      const bool ok =
          !o.threw && (t.kind == Expected::NaN
                           ? std::isnan(o.lp)
                           : (t.kind == Expected::Inf ? std::isinf(o.lp)
                                                      : std::isfinite(o.lp)));
      expect_true(name + ": kernel boundary matches IEEE division", ok);
      check_call(name, c, {x}, param & 1, !(param & 1));
    }

  // A data L(0,0) of 1e-200 is above kTriDiagFloor: the guard passes when
  // the pass runs, and no kernel call stays.
  Call c;
  c.opcode = OP_MDIVIDE_LEFT_TRI_LOW;
  c.variant = (uint8_t)(1u | 2u | 8u);
  c.idata = {1, 1};
  c.in_len = {1, 1};
  c.out_len = 1;
  c.param = 2;
  c.data = {{1e-200}, {1e-200}};
  check_call("tri_low tiny data pivot", c, {{1e-200}, {3e-200}}, false);
}

void test_quad_forms() {
  for (bool sym : {false, true})
    for (int64_t n = 1; n <= 6; ++n)
      for (int64_t m : {int64_t{1}, int64_t{2}, int64_t{5}})
        for (bool vec : {true, false}) {
          if (vec && m != 1) continue;
          for (uint8_t param : {uint8_t{3}, uint8_t{1}, uint8_t{2}}) {
            Stream r((uint64_t)(n * 13 + m + param + (sym ? 100 : 0)));
            Call c;
            c.opcode = sym ? OP_QUAD_FORM_SYM : OP_QUAD_FORM;
            // Bit 0 a vector, bit 1 a var result (the reverse-mode
            // vector overload's association).
            c.variant = (uint8_t)((vec ? 1u : 0u) | 2u);
            c.idata = {(int32_t)n, (int32_t)m};
            c.in_len = {n * n, n * m};
            c.out_len = vec ? 1 : m * m;
            c.param = param;
            c.data = {spd(n, r), r.take(n * m)};
            const auto point = [&](Vec av, Vec bv) {
              Vec x;
              if (param & 1) x = cat(x, av);
              if (param & 2) x = cat(x, bv);
              return x;
            };
            std::vector<Vec> pts = {point(spd(n, r), r.take(n * m)),
                                    point(spd(n, r), r.take(n * m))};
            // Overflow in the products, then infinities and NaN.
            Vec big = spd(n, r);
            for (double& x : big) x *= 1e300;
            pts.push_back(point(big, r.take(n * m)));
            Vec ib = r.take(n * m);
            ib[0] = kInf;
            pts.push_back(point(spd(n, r), ib));
            Vec na = spd(n, r);
            na[0] = kNaN;
            pts.push_back(point(na, r.take(n * m)));
            if (n > 1 && (param & 1)) {
              // An asymmetric A: quad_form_sym rejects it.
              Vec as = spd(n, r);
              as[(size_t)n] += 0.5;
              pts.push_back(point(as, r.take(n * m)));
            }
            check_call(std::string(sym ? "quad_form_sym " : "quad_form ") +
                           std::to_string(n) + "x" + std::to_string(m) +
                           (vec ? " vector" : "") + " mask " +
                           std::to_string(param),
                       c, pts, sym && n > 1 && (param & 1));
          }
        }
}

// quad_form_sym with B = I and asymmetric weights on the result, at an A
// that is exactly symmetric: Stan Math sends the adjoint of C(i,j) to A(i,j)
// alone, so the partials of A(i,j) and A(j,i) are the weights of C(i,j) and
// C(j,i), not their average.
void test_quad_form_sym_identity() {
  for (int64_t n = 2; n <= 6; ++n) {
    Vec eye((size_t)(n * n), 0.0);
    for (int64_t i = 0; i < n; ++i) eye[(size_t)(i * (n + 1))] = 1.0;
    Call c;
    c.opcode = OP_QUAD_FORM_SYM;
    c.variant = 2;
    c.idata = {(int32_t)n, (int32_t)n};
    c.in_len = {n * n, n * n};
    c.out_len = n * n;
    c.param = 1;
    c.data = {{}, eye};
    Stream r((uint64_t)(n + 500));
    const Prog before = program(c);
    const Prog after = inlined(before);
    const std::string name = "quad_form_sym identity " + std::to_string(n);
    int top = 0, cold = 0;
    count_calls(after.m, after.m.functions[after.fn].body, OP_QUAD_FORM_SYM,
                false, &top, &cold);
    expect_true(name + ": the call is inlined", top == 0);
    bool unused = false;
    auto a = compile(before, false, &unused);
    auto b = compile(after, false, &unused);
    const Vec x = spd(n, r);
    const Outcome want = evaluate(*a, x), got = evaluate(*b, x);
    expect_true(name + " runs", !want.threw && !got.threw);
    if (want.threw || got.threw) continue;
    for (size_t k = 0; k < x.size(); ++k) {
      // The weight of C's element k (program()), which is A's partial.
      const double w = 0.25 + 0.375 * (double)k * (k % 2 ? -1.0 : 1.0);
      expect_match(name + " kernel grad[" + std::to_string(k) + "]",
                   want.grad[k], w, 0.0);
      expect_match(name + " grad[" + std::to_string(k) + "]", got.grad[k], w,
                   0.0);
    }
  }
}

// The double vector overload of quad_form_sym, b . (A b), with no
// symmetrization (variant bit 1 clear). The pass checks the symmetry of a
// data A when it runs, so no guarded call stays.
void test_quad_form_double_vector() {
  for (bool sym : {false, true})
    for (int64_t n = 1; n <= 6; ++n) {
      Stream r((uint64_t)(n * 3 + (sym ? 1 : 0)));
      Call c;
      c.opcode = sym ? OP_QUAD_FORM_SYM : OP_QUAD_FORM;
      c.variant = 1;
      c.idata = {(int32_t)n, 1};
      c.in_len = {n * n, n};
      c.out_len = 1;
      c.param = 2;
      c.data = {spd(n, r), {}};
      Vec ib = r.take(n);
      ib[n - 1] = kInf;
      check_call(std::string(sym ? "quad_form_sym" : "quad_form") +
                     " double vector " + std::to_string(n),
                 c, {r.take(n), r.take(n), ib}, false);
    }
}

// An asymmetric data A: the kernel call that the guard keeps rejects.
void test_quad_form_sym_asymmetric_data() {
  for (bool vec : {true, false}) {
    Call c;
    c.opcode = OP_QUAD_FORM_SYM;
    c.variant = vec ? 1 : 2;
    c.idata = {3, vec ? 1 : 2};
    c.in_len = {9, vec ? 3 : 6};
    c.out_len = vec ? 1 : 4;
    c.param = 2;
    c.data = {{2, 0.5, 0, 0.25, 2, 0, 0, 0, 2}, {}};
    const Prog before = program(c);
    const Prog after = inlined(before);
    const Vec x = vec ? Vec{1, 2, 3} : Vec{1, 2, 3, 4, 5, 6};
    bool unused = false;
    auto compiled = compile(after, false, &unused);
    const Outcome o = evaluate(*compiled, x);
    expect_true(
        "quad_form_sym asymmetric data rejects: " + o.error,
        o.threw && o.error.find("is not symmetric") != std::string::npos);
    check_parity(
        std::string("quad_form_sym asymmetric data") + (vec ? " vector" : ""),
        before, after, {x}, kRtol, true);
  }
}

// diag_pre_multiply(v, M) and diag_post_multiply(M, v) as the lowering
// calls them for quad_form_diag (variant 2 or 3), which the pass inlines.
// A model's own call (variant 0 or 1) keeps its kernel.
void test_diag_multiply() {
  for (bool post : {false, true}) {
    Stream r(post ? 60 : 61);
    Call c;
    c.opcode = OP_DIAG_MULTIPLY;
    c.variant = post ? 1 : 0;
    c.idata = {3, 3};
    c.in_len = {9, 3};
    if (!post) std::swap(c.in_len[0], c.in_len[1]);
    c.out_len = 9;
    c.param = 3;
    c.data = {r.take(c.in_len[0]), r.take(c.in_len[1])};
    check_call(std::string(post ? "diag_post_multiply" : "diag_pre_multiply") +
                   " of the model",
               c, {r.take(12)}, false, true);
  }
  for (bool post : {false, true})
    for (int64_t rows = 1; rows <= 6; ++rows)
      for (int64_t cols : {int64_t{1}, int64_t{3}, int64_t{6}})
        for (uint8_t param : {uint8_t{3}, uint8_t{1}, uint8_t{2}}) {
          Stream r((uint64_t)(rows * 17 + cols + param + (post ? 50 : 0)));
          const int64_t nv = post ? cols : rows;
          Call c;
          c.opcode = OP_DIAG_MULTIPLY;
          c.variant = post ? 3 : 2;
          c.idata = {(int32_t)rows, (int32_t)cols};
          c.in_len = post ? std::vector<int64_t>{rows * cols, nv}
                          : std::vector<int64_t>{nv, rows * cols};
          c.out_len = rows * cols;
          c.param = param;
          c.data = {r.take(c.in_len[0]), r.take(c.in_len[1])};
          int64_t np = 0;
          for (int k = 0; k < 2; ++k)
            if ((param >> k) & 1) np += c.in_len[(size_t)k];
          Vec edge = r.take(np);
          edge[0] = kInf;
          if (np > 2) edge[(size_t)(np - 1)] = kNaN;
          check_call(
              std::string(post ? "diag_post_multiply " : "diag_pre_multiply ") +
                  std::to_string(rows) + "x" + std::to_string(cols) + " mask " +
                  std::to_string(param),
              c, {r.take(np), r.take(np), edge}, false);
        }
}

// A result that the model reads in part keeps its kernel call: Stan Math
// runs the pullback of every element, and with an infinite input the
// unread elements' partials make the gradient NaN.
void test_partial_read_keeps_kernel() {
  Call c;
  c.opcode = OP_GEMM;
  c.idata = {2, 2, 2};
  c.in_len = {4, 4};
  c.out_len = 4;
  c.param = 3;
  c.partial = true;
  const Prog before = program(c);
  const Prog after = inlined(before);
  int top = 0, cold = 0;
  count_calls(after.m, after.m.functions[after.fn].body, OP_GEMM, false, &top,
              &cold);
  expect_true("partial read: the call stays", top == 1);
  check_parity("partial read", before, after,
               {{0.5, 1, 2, 3, 4, 5, 6, 7}, {1, 2, 3, 4, kInf, 1, 2, 3}}, kRtol,
               true);
}

// Once the multiply-adds of the inlined calls reach kSmallMatrixFlopBudget,
// the rest keep their kernels. A chained product reads the scalars of the
// one before it.
void test_budget_and_chains() {
  const int32_t n = 6;
  const int calls = (int)(kSmallMatrixFlopBudget / (n * n * n)) + 2;
  KernelSite gemm;
  if (!bind_kernel_site(OP_GEMM, 0, {n * n, n * n}, n * n, {n, n, n}, nullptr,
                        &gemm))
    throw std::logic_error("no OP_GEMM kernel");
  Prog before;
  Builder b(before.m);
  before.fn = b.begin_function(FunctionRole::LogProb);
  const ValueId th = b.param(Type::vec(n * n));
  ValueId x = th;
  for (int k = 0; k < calls; ++k) {
    const ValueId scaled =
        b.binary(BinaryOp::Mul, th, b.constant(1.0 / (n + k)));
    x = b.call_kernel(b.add_site(gemm), {x, scaled}, {Type::vec(n * n)})[0];
  }
  b.target_add(b.reduce(ReduceOp::Sum, x));
  const Prog after = inlined(before);
  int top = 0, cold = 0;
  count_calls(after.m, after.m.functions[after.fn].body, OP_GEMM, false, &top,
              &cold);
  expect_true("budget: the calls past it stay",
              top == calls - (int)(kSmallMatrixFlopBudget / (n * n * n)));
  Stream r(7);
  Vec a = r.take(n * n);
  for (double& v : a) v *= 0.5;
  check_parity("budget and chains", before, after, {a}, 1e-10, false);
  check_parity("budget and chains (native)", after, after, {a}, 0.0, true);
}

// The calls of diag_multiply, which quad_form_diag lowers to, count
// against the same budget.
void test_diag_multiply_budget() {
  const int32_t n = 6;
  const int64_t fit = kSmallMatrixFlopBudget / (n * n);
  const int calls = (int)fit + 3;
  KernelSite post;
  if (!bind_kernel_site(OP_DIAG_MULTIPLY, 3, {n * n, n}, n * n, {n, n}, nullptr,
                        &post))
    throw std::logic_error("no OP_DIAG_MULTIPLY kernel");
  post.adjoint_mask = 3;
  Prog before;
  Builder b(before.m);
  before.fn = b.begin_function(FunctionRole::LogProb);
  const ValueId th = b.param(Type::vec(n * n + n));
  ValueId x = b.gather_run(th, b.constant_i32(0), n * n);
  const ValueId v = b.gather_run(th, b.constant_i32(n * n), n);
  for (int k = 0; k < calls; ++k)
    x = b.call_kernel(b.add_site(post), {x, v}, {Type::vec(n * n)})[0];
  b.target_add(b.reduce(ReduceOp::Sum, x));
  const Prog after = inlined(before);
  int top = 0, cold = 0;
  count_calls(after.m, after.m.functions[after.fn].body, OP_DIAG_MULTIPLY,
              false, &top, &cold);
  expect_true("diag budget: the calls past it stay", top == calls - (int)fit);
  Stream r(8);
  Vec a = r.take(n * n + n);
  for (size_t k = (size_t)(n * n); k < a.size(); ++k) a[k] = 1.0 + 0.01 * a[k];
  check_parity("diag budget", before, after, {a}, kRtol, false);
}

void test_dot_scalarization() {
  const auto check_dot = [&](const std::string& tag, int64_t n, uint8_t variant,
                             bool expect_inlined, const Vec& a,
                             const Vec& b_in) {
    Prog before;
    Builder b(before.m);
    before.fn = b.begin_function(FunctionRole::LogProb);
    const int64_t total_n = variant == 1 ? n : 2 * n;
    const ValueId th = b.param(Type::vec(total_n));
    const ValueId pa = b.gather_run(th, b.constant_i32(0), n);
    const ValueId pb =
        variant == 1 ? pa : b.gather_run(th, b.constant_i32((int32_t)n), n);
    KernelSite site;
    expect_true(tag + ": bind OP_DOT", bind_kernel_site(OP_DOT, variant, {n, n},
                                                        1, {}, nullptr, &site));
    site.adjoint_mask = variant == 1 ? 0x1 : 0x3;
    const ValueId d = b.call_kernel(b.add_site(std::move(site)), {pa, pb},
                                    {Type::scalar()})[0];
    b.target_add(d);
    const Prog after = inlined(before);
    int top = 0, cold = 0;
    count_calls(after.m, after.m.functions[after.fn].body, OP_DOT, false, &top,
                &cold);
    expect_true(tag + ": OP_DOT count",
                expect_inlined ? (top == 0 && cold == 0) : (top == 1));
    Vec q = a;
    if (variant != 1) q.insert(q.end(), b_in.begin(), b_in.end());
    check_parity(tag, before, after, {q}, kRtol, true);
  };

  check_dot("dot len=0 v0", 0, 0, true, {}, {});
  check_dot("dot len=1 v0", 1, 0, true, {2.5}, {-3.0});
  check_dot("dot len=2 v0", 2, 0, true, {1.25, -0.5}, {3.0, 4.0});
  check_dot("dot len=3 v0", 3, 0, true, {1.5, -2.0, 0.75}, {0.25, 3.0, -4.0});
  check_dot("dot len=3 signed-zero", 3, 0, true, {-0.0, 0.0, -0.0},
            {0.0, -0.0, 1.0});
  check_dot("dot len=3 nan", 3, 0, true, {1.0, kNaN, 2.0}, {3.0, 4.0, 5.0});
  check_dot("dot len=3 inf", 3, 0, true, {1.0, kInf, 2.0}, {3.0, 0.0, 5.0});
  check_dot("dot_self len=1", 1, 1, true, {-2.5}, {});
  check_dot("dot_self len=3", 3, 1, true, {1.5, -2.0, 0.75}, {});
  // len=4 stays on the kernel so Eigen's packet reduction order is preserved
  // (e.g. {1e16, 1, -1e16, 1} and {1e308, 1e308, -1e308, -1e308}).
  check_dot("dot len=4 kept cancellation", 4, 0, false, {1e16, 1.0, -1e16, 1.0},
            {1.0, 1.0, 1.0, 1.0});
  check_dot("dot len=4 kept overflow", 4, 0, false,
            {1e308, 1e308, -1e308, -1e308}, {1.0, 1.0, 1.0, 1.0});
  check_dot("dot len=5 kept", 5, 0, false, {1.0, 2.0, 3.0, 4.0, 5.0},
            {5.0, 4.0, 3.0, 2.0, 1.0});

  // Subnormal seed regression for dot_self (variant 1): differentiating
  // UnaryOp::Square computes (2 * seed) * x = denorm_min at x = 0.5, whereas
  // Mul(x, x) would compute seed * x + seed * x = 0.
  {
    const std::string tag = "dot_self subnormal seed";
    const double denorm = std::numeric_limits<double>::denorm_min();
    Prog before;
    Builder b(before.m);
    before.fn = b.begin_function(FunctionRole::LogProb);
    const ValueId pa = b.param(Type::vec(1));
    KernelSite site;
    expect_true(tag + ": bind OP_DOT",
                bind_kernel_site(OP_DOT, 1, {1, 1}, 1, {}, nullptr, &site));
    site.adjoint_mask = 0x1;
    const ValueId d = b.call_kernel(b.add_site(std::move(site)), {pa, pa},
                                    {Type::scalar()})[0];
    b.target_add(b.binary(BinaryOp::Mul, d, b.constant(denorm)));
    const Prog after = inlined(before);
    int top = 0, cold = 0;
    count_calls(after.m, after.m.functions[after.fn].body, OP_DOT, false, &top,
                &cold);
    expect_true(tag + ": OP_DOT inlined", top == 0 && cold == 0);
    check_parity(tag, before, after, {{0.5}}, kRtol, true);
  }

  // Ranged OP_DOT (n_in == 6) with constant bounds in range (len 0..3 inlined,
  // len 4 kept on the kernel).
  for (int64_t len_sub :
       {int64_t{0}, int64_t{1}, int64_t{2}, int64_t{3}, int64_t{4}}) {
    const std::string tag = "ranged dot len=" + std::to_string(len_sub);
    Prog before;
    Builder b(before.m);
    before.fn = b.begin_function(FunctionRole::LogProb);
    const ValueId th = b.param(Type::vec(12));
    const ValueId pa = b.gather_run(th, b.constant_i32(0), 6);
    const ValueId pb = b.gather_run(th, b.constant_i32(6), 6);
    KernelSite site;
    expect_true(
        tag + ": bind OP_DOT",
        bind_kernel_site(OP_DOT, 0, {6, 6, 1, 1, 1, 1}, 1, {}, nullptr, &site));
    site.adjoint_mask = 0x3;
    const double lo0 = 2.0, hi0 = lo0 + (double)len_sub - 1.0;
    const double lo1 = 3.0, hi1 = lo1 + (double)len_sub - 1.0;
    const ValueId d = b.call_kernel(b.add_site(std::move(site)),
                                    {pa, pb, b.constant(lo0), b.constant(hi0),
                                     b.constant(lo1), b.constant(hi1)},
                                    {Type::scalar()})[0];
    b.target_add(d);
    const Prog after = inlined(before);
    int top = 0, cold = 0;
    count_calls(after.m, after.m.functions[after.fn].body, OP_DOT, false, &top,
                &cold);
    expect_true(tag + ": OP_DOT count",
                len_sub <= 3 ? (top == 0 && cold == 0) : (top == 1));
    check_parity(
        tag, before, after,
        {{1.0, 2.0, -3.0, 4.0, -5.0, 6.0, 0.5, -1.5, 2.5, -3.5, 4.5, -5.5}},
        kRtol, true);
  }
}

#if defined(STANLI_EMBED_STANC) || defined(STANLI_HAS_TEST_STANC)
struct ModelRun {
  double lp = 0;
  Vec grad;
};

ModelRun run_model(const std::string& name, const char* code,
                   const std::string& data, const Vec& q,
                   std::vector<uint16_t> absent) {
  const StancResult sr =
      embedded_stanc_compile(code, (name + ".stan").c_str(), nullptr, 0, 0);
  if (!sr.mir) throw std::runtime_error(name + ": stanc3: " + sr.error);
  CompiledModel cm = compile_model(*sr.mir, DataMap::from_json(data), 1);
  for (const KernelSite* s : testutil::direct_sites(cm.program))
    for (uint16_t op : absent)
      expect_true(name + ": no call of opcode " + std::to_string(op),
                  s->opcode != op);
  Executor ex(std::move(cm.program));
  if (ex.n_params() != (int64_t)q.size())
    throw std::runtime_error(name + ": parameter count");
  for (size_t k = 0; k < q.size(); ++k) ex.params_data()[k] = q[k];
  ModelRun out;
  out.grad.assign(q.size(), 0.0);
  out.lp = ex.gradient(out.grad.data());
  return out;
}

void expect_model(const std::string& name, const ModelRun& got,
                  const stan::math::var& lp,
                  const std::vector<stan::math::var>& xs) {
  stan::math::grad(lp.vi_);
  expect_match(name + " lp", got.lp, lp.val(), kRtol);
  for (size_t k = 0; k < xs.size(); ++k)
    expect_match(name + " grad[" + std::to_string(k) + "]", got.grad[k],
                 xs[k].adj(), kRtol);
  stan::math::recover_memory();
}

// A chain of every inlined family through the whole pipeline, against
// Stan Math's reverse mode on the same expression.
void test_model_chain() {
  const char* code = R"(
parameters {
  vector[3] v;
  matrix[3, 3] M;
  matrix[3, 2] S;
  vector[3] b;
}
model {
  matrix[3, 3] Q = quad_form_diag(M, v);
  matrix[3, 3] A = multiply(S, S') + diag_matrix(rep_vector(2.0, 3));
  matrix[3, 3] L = cholesky_decompose(A);
  vector[3] y = mdivide_left_tri_low(L, b);
  target += sum(Q) + dot_self(y) + quad_form_sym(A, b) + sum(M * b)
            + quad_form(M, b);
}
)";
  Stream r(99);
  const Vec q = r.take(3 + 9 + 6 + 3);
  const ModelRun got =
      run_model("chain", code, "{}", q,
                {OP_GEMM, OP_MATVEC, OP_DIAG_MATRIX, OP_QUAD_FORM});
  using stan::math::var;
  std::vector<var> xs(q.begin(), q.end());
  Eigen::Matrix<var, -1, 1> v(3), b(3);
  Eigen::Matrix<var, -1, -1> M(3, 3), S(3, 2);
  size_t at = 0;
  for (int i = 0; i < 3; ++i) v(i) = xs[at++];
  for (int j = 0; j < 3; ++j)
    for (int i = 0; i < 3; ++i) M(i, j) = xs[at++];
  for (int j = 0; j < 2; ++j)
    for (int i = 0; i < 3; ++i) S(i, j) = xs[at++];
  for (int i = 0; i < 3; ++i) b(i) = xs[at++];
  using stan::math::multiply;
  const Eigen::Matrix<var, -1, -1> Q = stan::math::quad_form_diag(M, v);
  const Eigen::Matrix<var, -1, -1> A =
      stan::math::add(multiply(S, stan::math::transpose(S)),
                      stan::math::diag_matrix(Eigen::VectorXd::Constant(3, 2)));
  const Eigen::Matrix<var, -1, -1> L = stan::math::cholesky_decompose(A);
  const Eigen::Matrix<var, -1, 1> y = stan::math::mdivide_left_tri_low(L, b);
  const var lp = stan::math::sum(Q) + stan::math::dot_self(y) +
                 stan::math::quad_form_sym(A, b) +
                 stan::math::sum(multiply(M, b)) + stan::math::quad_form(M, b);
  expect_model("chain", got, lp, xs);
}

// quad_form_diag multiplies no structural zero, as Stan Math's
// v.asDiagonal() * M * v.asDiagonal() does not: an infinite M(0,0) makes
// one infinite element, and the sum is infinite, not NaN.
void test_quad_form_diag_infinity() {
  const char* code = R"(
data { matrix[2, 2] M; }
parameters { vector[2] v; }
model { target += sum(quad_form_diag(M, v)); }
)";
  const ModelRun got = run_model(
      "quad_form_diag", code, "{\"M\": [[Infinity, 1.0], [2.0, 3.0]]}",
      {0.5, -1.5}, {OP_GEMM, OP_DIAG_MATRIX, OP_DIAG_MULTIPLY});
  expect_true("quad_form_diag of an infinite element: lp is +inf",
              std::isinf(got.lp) && got.lp > 0);
}

// A 1 x 1 solve x = b / L with L = (1 + t) * 1e-200, b = 1e-200 and the
// weight 1e-150 on x. The partial of L, -(1e-150 / L) * x, is about
// -8.26e-151 at t = 0.1; the product 1e-150 * b underflows to zero.
void test_tri_low_underflow() {
  const char* code = R"(
parameters { real t; }
model {
  matrix[1, 1] L = [[(1 + t) * 1e-200]];
  vector[1] b = [1e-200]';
  target += 1e-150 * mdivide_left_tri_low(L, b)[1];
}
)";
  const ModelRun got = run_model("tri_low underflow", code, "{}", {0.1}, {});
  using stan::math::var;
  std::vector<var> xs = {var(0.1)};
  Eigen::Matrix<var, -1, -1> L(1, 1);
  L(0, 0) = (1 + xs[0]) * 1e-200;
  const Eigen::VectorXd b = Eigen::VectorXd::Constant(1, 1e-200);
  const var lp = 1e-150 * stan::math::mdivide_left_tri_low(L, b)(0);
  expect_model("tri_low underflow", got, lp, xs);
  expect_true("tri_low underflow: the gradient is not zero",
              got.grad[0] < -8e-151 && got.grad[0] > -8.5e-151);
}

// The zero pivot of test_tri_low_zero_pivot and the Cholesky boundary
// matrices of test_cholesky_boundary through the whole pipeline, whose
// later passes and contract_fma must leave the products rounded on their
// own.
void test_boundaries_model() {
  const char* solve = R"(
data { vector[2] b; }
parameters { real u; real t; }
model { target += sum(mdivide_left_tri_low([[1, 0], [u, t]], b)); }
)";
  const ModelRun zero =
      run_model("tri_low zero pivot", solve,
                "{\"b\": [0.1, 0.010000000000000002]}", {0.1, 0.0}, {});
  expect_true("tri_low zero pivot model: lp is NaN", std::isnan(zero.lp));

  const char* chol = R"(
parameters { real a13; real a23; real a33; }
model {
  matrix[3, 3] A = [[1, 0, a13], [0, 1, a23], [a13, a23, a33]];
  target += sum(cholesky_decompose(A));
}
)";
  std::string error;
  try {
    run_model("cholesky boundary", chol, "{}", {0.01, 0.18, 0.0325}, {});
  } catch (const std::exception& e) {
    error = e.what();
  }
  expect_true("cholesky boundary model rejects: " + error,
              error.find("is not positive definite") != std::string::npos);
  const Vec q = {0.01, 0.11, 0.0122};
  const ModelRun got = run_model("cholesky boundary", chol, "{}", q, {});
  using stan::math::var;
  std::vector<var> xs(q.begin(), q.end());
  Eigen::Matrix<var, -1, -1> A(3, 3);
  A << 1, 0, xs[0], 0, 1, xs[1], xs[0], xs[1], xs[2];
  const var lp = stan::math::sum(stan::math::cholesky_decompose(A));
  expect_model("cholesky boundary model", got, lp, xs);
}

// quad_form_sym(A, I) with A = [[2, t], [0.5, 2]] at t = 0.5, where A is
// symmetric, and the weights 3e-9 on C[1, 2] and 1e-9 on C[2, 1] (and
// others on the diagonal, so that the model reads every element and the
// pass inlines the call; the guarded kernel call stays in an If arm).
// Stan Math's partial of t is 3e-9, the weight of C[1, 2] alone.
void test_quad_form_sym_model() {
  const char* code = R"(
data { matrix[2, 2] B; }
parameters { real t; }
model {
  matrix[2, 2] A = [[2, t], [0.5, 2]];
  matrix[2, 2] C = quad_form_sym(A, B);
  target += 3e-9 * C[1, 2] + 1e-9 * C[2, 1] + 5e-9 * C[1, 1]
            + 7e-9 * C[2, 2];
}
)";
  const ModelRun got =
      run_model("quad_form_sym weights", code,
                "{\"B\": [[1.0, 0.0], [0.0, 1.0]]}", {0.5}, {});
  using stan::math::var;
  std::vector<var> xs = {var(0.5)};
  Eigen::Matrix<var, -1, -1> A(2, 2);
  A << 2, xs[0], 0.5, 2;
  const Eigen::MatrixXd B = Eigen::MatrixXd::Identity(2, 2);
  const Eigen::Matrix<var, -1, -1> C = stan::math::quad_form_sym(A, B);
  const var lp =
      3e-9 * C(0, 1) + 1e-9 * C(1, 0) + 5e-9 * C(0, 0) + 7e-9 * C(1, 1);
  expect_model("quad_form_sym weights", got, lp, xs);
  expect_match("quad_form_sym weights: the partial of t", got.grad[0], 3e-9,
               0.0);
}

// A non-positive-definite matrix and an asymmetric one reject with Stan
// Math's messages through the whole pipeline.
void test_model_rejects() {
  const char* code = R"(
parameters { matrix[2, 2] A; }
model { target += sum(cholesky_decompose(A)); }
)";
  const auto message = [&](const Vec& q) -> std::string {
    try {
      run_model("reject", code, "{}", q, {});
    } catch (const std::exception& e) {
      return e.what();
    }
    return "";
  };
  const std::string indefinite = message({1.0, 2.0, 2.0, 1.0});
  expect_true("cholesky of an indefinite matrix rejects: " + indefinite,
              indefinite.find("is not positive definite") != std::string::npos);
  const std::string asym = message({2.0, 0.5, 0.25, 2.0});
  expect_true("cholesky of an asymmetric matrix rejects: " + asym,
              asym.find("is not symmetric") != std::string::npos);
}
#endif

}  // namespace

int main() {
  const std::vector<std::pair<const char*, void (*)()>> cases = {
      {"products", test_products},
      {"cholesky", test_cholesky},
      {"cholesky_boundary", test_cholesky_boundary},
      {"tri_low", test_tri_low},
      {"tri_low_zero_pivot", test_tri_low_zero_pivot},
      {"quad_forms", test_quad_forms},
      {"quad_form_double_vector", test_quad_form_double_vector},
      {"quad_form_sym_identity", test_quad_form_sym_identity},
      {"quad_form_sym_asymmetric_data", test_quad_form_sym_asymmetric_data},
      {"partial_read_keeps_kernel", test_partial_read_keeps_kernel},
      {"diag_multiply", test_diag_multiply},
      {"budget_and_chains", test_budget_and_chains},
      {"diag_multiply_budget", test_diag_multiply_budget},
      {"dot_scalarization", test_dot_scalarization},
#if defined(STANLI_EMBED_STANC) || defined(STANLI_HAS_TEST_STANC)
      {"model_chain", test_model_chain},
      {"quad_form_diag_infinity", test_quad_form_diag_infinity},
      {"tri_low_underflow", test_tri_low_underflow},
      {"boundaries_model", test_boundaries_model},
      {"quad_form_sym_model", test_quad_form_sym_model},
      {"model_rejects", test_model_rejects},
#endif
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
  return finish("test_stanlir_small_matrix");
}
