#ifndef STANLI_TESTS_STANLIR_PASS_TEST_HELPERS_HPP
#define STANLI_TESTS_STANLIR_PASS_TEST_HELPERS_HPP

// StanLIR optimization passes (stanli/stanlir_passes.hpp). Each case builds
// a function, runs passes on a copy, and checks two things: the passes did
// the work they claim (op counts), and the program still computes the same
// results. The oracle differentiates both versions with build_reverse_ad
// and compares, at several points, the log density, the full gradient,
// log_prob<double>, the printed text and any exception. Comparisons are
// bitwise (+0 equal to -0, NaN equal to NaN) where the pass promises the
// same bits (the value-preserving passes), and within a
// stated relative tolerance where it may regroup sums or fuse into an FMA.
#include "expect.hpp"

#include <stanli/density_registry.hpp>
#include <stanli/kernel_types.hpp>
#include <stanli/optable.hpp>
#include <stanli/stanlir.hpp>
#include <stanli/stanlir_core.hpp>
#include <stanli/packet_unary.hpp>
#include <stanli/pairwise_sum.hpp>
#include <stanli/stanlir_block_plan.hpp>
#include <stanli/stanlir_fuse_glm.hpp>
#include <stanli/stanlir_jit_runner.hpp>
#include <stanli/stanlir_lower_mir.hpp>
#include <stanli/stanlir_passes.hpp>
#include <stanli/stanlir_verify.hpp>
#include "../runtime/src/stanlir_passes_internal.hpp"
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
#include <cstring>
#include <functional>
#include <initializer_list>
#include <limits>
#include <memory>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <typeinfo>
#include <utility>
#include <vector>

namespace stanli_pass_tests {

using namespace stanli;
using namespace stanli::ir;

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr double kInf = std::numeric_limits<double>::infinity();

struct Prog {
  Module m;
  uint32_t fn = kNone;
};

inline Prog build(const std::function<void(Builder&)>& body,
                  const std::vector<double>& data = {}) {
  Prog p;
  p.m.data_pool = data;
  Builder b(p.m);
  p.fn = b.begin_function(FunctionRole::LogProb);
  body(b);
  return p;
}

// A boolean constant (Builder has integer and real ones).
inline ValueId const_i1(Builder& b, bool x) {
  Module& m = b.module();
  const uint32_t at = (uint32_t)m.pool.size();
  m.pool.push_back(x ? 1.0 : 0.0);
  Type t = Type::scalar(Elem::I1);
  t.flags = kData;
  return b.emit1(OpKind::Const, 0, {}, t, at);
}

inline ValueId add(Builder& b, ValueId x, ValueId y) {
  return b.binary(BinaryOp::Add, x, y);
}
inline ValueId mul(Builder& b, ValueId x, ValueId y) {
  return b.binary(BinaryOp::Mul, x, y);
}
inline ValueId i32(Builder& b, int32_t k) { return b.constant_i32(k); }

inline int count_in(const Module& m, RegionId region, OpKind kind, int sub,
                    bool nested) {
  int n = 0;
  for (OpId oi : m.region(region).ops) {
    const ir::Op op = m.op(oi);
    if (op.kind == kind && (sub < 0 || op.sub == sub)) ++n;
    if (nested)
      for (int r = 0; r < op.n_regions; ++r)
        n += count_in(m, op.region_id(r), kind, sub, true);
  }
  return n;
}

inline int count(const Prog& p, OpKind kind, int sub = -1) {
  return count_in(p.m, p.m.functions[p.fn].body, kind, sub, true);
}
template <typename E>
inline int count(const Prog& p, OpKind kind, E sub) {
  return count(p, kind, (int)sub);
}

inline int total_ops(const Module& m, RegionId region) {
  int n = 0;
  for (OpId oi : m.region(region).ops) {
    const ir::Op op = m.op(oi);
    if (op.kind != OpKind::Yield) ++n;
    for (int r = 0; r < op.n_regions; ++r) n += total_ops(m, op.region_id(r));
  }
  return n;
}
inline int total_ops(const Prog& p) {
  return total_ops(p.m, p.m.functions[p.fn].body);
}

// The first op of `kind` in pre-order, or empty.
inline std::optional<ir::Op> find_op(const Module& m, RegionId region,
                                     OpKind kind) {
  for (OpId oi : m.region(region).ops) {
    const ir::Op op = m.op(oi);
    if (op.kind == kind) return op;
    for (int r = 0; r < op.n_regions; ++r)
      if (const auto x = find_op(m, op.region_id(r), kind)) return x;
  }
  return std::nullopt;
}
inline std::optional<ir::Op> find_op(const Prog& p, OpKind kind) {
  return find_op(p.m, p.m.functions[p.fn].body, kind);
}

inline void expect_count(const std::string& what, int got, int want) {
  if (got != want) {
    ++failures;
    std::printf("FAIL %s: %d, want %d\n", what.c_str(), got, want);
  }
}

// A readable listing of a function, for diagnosing a failing case.
inline void dump_region(const Module& m, RegionId r, int depth,
                        std::string& out) {
  for (OpId oi : m.region(r).ops) {
    const ir::Op op = m.op(oi);
    out += std::string((size_t)depth * 2, ' ') + "op" + std::to_string(oi.v) +
           " kind=" + std::to_string((int)op.kind) +
           " sub=" + std::to_string(op.sub) +
           " flags=" + std::to_string(op.flags) + " in:";
    for (int k = 0; k < op.n_in; ++k)
      out += " v" + std::to_string(m.in(op, k).v);
    out += " out:";
    for (int k = 0; k < op.n_out; ++k)
      out += " v" + std::to_string(m.out(op, k).v);
    out += "\n";
    for (int k = 0; k < op.n_regions; ++k) {
      const Region& reg = m.region(op, k);
      out += std::string((size_t)depth * 2 + 2, ' ') + "region args:";
      for (ValueId a : reg.args) out += " v" + std::to_string(a.v);
      out += "\n";
      dump_region(m, op.region_id(k), depth + 2, out);
    }
  }
}
[[maybe_unused]] inline void dump(const Prog& p) {
  std::string s;
  dump_region(p.m, p.m.functions[p.fn].body, 0, s);
  std::printf("%s", s.c_str());
}

// ---------------------------------------------------------------------------
// The differential oracle

struct Compiled {
  std::unique_ptr<Module> m;
  AdResult ad;
  std::unique_ptr<InterpRunner> r;
  std::shared_ptr<const JitRunner> jit;
  std::string sink;
};

// With `native`, the runner runs generated code (when the JIT is built and
// can compile the module; *native_ran says whether it did).
inline std::unique_ptr<Compiled> compile(const Prog& p, bool native = false,
                                         bool* native_ran = nullptr) {
  auto c = std::make_unique<Compiled>();
  c->m = std::make_unique<Module>(p.m);
  // A stdlib density has no kernel: every program inlines its calls before
  // AD. Here that runs with every optimization off, so that a program
  // written with density calls is the reference for its optimized form.
  {
    PassOptions none;
    none.const_fold = none.licm = none.cse = none.dce = false;
    pass_inline_stdlib_densities(*c->m, p.fn, none);
  }
  c->ad = build_reverse_ad(*c->m, p.fn);
  lower_to_core(*c->m);
  c->r = std::make_unique<InterpRunner>(*c->m, c->ad, p.fn);
  c->r->set_print_sink(&c->sink);
  if (native_ran) *native_ran = false;
  if (native && jit_available()) {
    JitPolicy policy;
    policy.mode = JitMode::Force;
    policy.count_runs = true;
    JitEntries e;
    e.fwd = c->ad.fwd_fn;
    e.bwd = c->ad.bwd_fn;
    auto code = JitRunner::compile(*c->m, e, policy, "test");
    if (code && code->compiled()) {
      c->r->set_jit(code);
      c->jit = code;
      if (native_ran) *native_ran = true;
    } else if (code) {
      std::printf("note: JIT fallback: %s\n", code->fallback().c_str());
    }
  }
  return c;
}

struct Outcome {
  bool threw = false;
  std::string error, prints;
  double lp = 0;
  std::vector<double> grad;
  bool threw_double = false;
  std::string error_double, prints_double;
  double lp_double = 0;
};

inline std::string describe(const std::exception& e) {
  return std::string(typeid(e).name()) + ": " + e.what();
}

inline Outcome evaluate(Compiled& c, const std::vector<double>& x) {
  Outcome o;
  c.sink.clear();
  try {
    o.lp = c.r->forward(x.data());
    o.grad.assign(x.size(), 0.0);
    c.r->backward(o.grad.data());
  } catch (const std::exception& e) {
    o.threw = true;
    o.error = describe(e);
  }
  o.prints = c.sink;
  c.sink.clear();
  try {
    o.lp_double = c.r->forward_double(x.data());
  } catch (const std::exception& e) {
    o.threw_double = true;
    o.error_double = describe(e);
  }
  o.prints_double = c.sink;
  return o;
}

// Equal as numbers, or both NaN; with rtol > 0, within rtol relative to
// max(1, |want|). With rtol 0 (the same bits), a zero also needs want's
// sign.
inline bool matches(double got, double want, double rtol) {
  if (std::isnan(got) || std::isnan(want))
    return std::isnan(got) && std::isnan(want);
  if (got == want)
    return rtol > 0 || got != 0 || std::signbit(got) == std::signbit(want);
  if (rtol <= 0 || std::isinf(got) || std::isinf(want)) return false;
  return std::fabs(got - want) <= rtol * std::max(1.0, std::fabs(want));
}

inline void expect_match(const std::string& what, double got, double want,
                         double rtol) {
  if (!matches(got, want, rtol))
    report_mismatch(what, got, want,
                    rtol > 0 ? "not within tolerance" : "bits differ");
}

// The optimized program `after` against `before` at every point; rtol 0
// asks for the same bits.
inline void check_parity(const std::string& name, const Prog& before,
                         const Prog& after,
                         const std::vector<std::vector<double>>& points,
                         double rtol = 0.0, bool native = false) {
  auto a = compile(before);
  bool ran = false;
  auto b = compile(after, native, &ran);
  if (native && jit_available())
    expect_true(name + " runs generated code", ran);
  for (size_t p = 0; p < points.size(); ++p) {
    const std::string at = name + " point " + std::to_string(p);
    const Outcome want = evaluate(*a, points[p]);
    const Outcome got = evaluate(*b, points[p]);
    expect_true(at + " throws alike", got.threw == want.threw);
    if (got.error != want.error) {
      ++failures;
      std::printf("FAIL %s error: '%s' want '%s'\n", at.c_str(),
                  got.error.c_str(), want.error.c_str());
    }
    if (got.prints != want.prints) {
      ++failures;
      std::printf("FAIL %s prints: '%s' want '%s'\n", at.c_str(),
                  got.prints.c_str(), want.prints.c_str());
    }
    if (!got.threw && !want.threw) {
      expect_match(at + " lp", got.lp, want.lp, rtol);
      for (size_t k = 0; k < want.grad.size(); ++k)
        expect_match(at + " grad[" + std::to_string(k) + "]", got.grad[k],
                     want.grad[k], rtol);
    }
    expect_true(at + " double throws alike",
                got.threw_double == want.threw_double);
    if (got.error_double != want.error_double) {
      ++failures;
      std::printf("FAIL %s double error: '%s' want '%s'\n", at.c_str(),
                  got.error_double.c_str(), want.error_double.c_str());
    }
    expect_true(at + " double prints alike",
                got.prints_double == want.prints_double);
    if (!got.threw_double && !want.threw_double)
      expect_match(at + " lp_double", got.lp_double, want.lp_double, rtol);
  }
}

// A block loop adds its trips' terms in another order than the scalar loop:
// `got` must be as close to the true value as the scalar loop's `want`, or
// within one ULP of the true value more. The true values come from mpmath
// at 60 digits, from the doubles that the program reads.
inline void expect_as_accurate(const std::string& what, double got, double want,
                               double truth) {
  const double ulp =
      std::nextafter(std::fabs(truth), INFINITY) - std::fabs(truth);
  if (std::fabs(got - truth) <= std::fabs(want - truth) + ulp) return;
  ++failures;
  std::printf(
      "FAIL %s: %.17g is %.1f ULP from the true %.17g, the scalar "
      "loop's %.17g %.1f ULP\n",
      what.c_str(), got, std::fabs(got - truth) / ulp, truth, want,
      std::fabs(want - truth) / ulp);
}

// expect_as_accurate for the log density and gradient of `after` against
// `before` at each point, with truth[p] = {lp, grad...}.
inline void check_accuracy(const std::string& name, const Prog& before,
                           const Prog& after,
                           const std::vector<std::vector<double>>& points,
                           const std::vector<std::vector<double>>& truth) {
  auto a = compile(before);
  auto b = compile(after);
  for (size_t p = 0; p < points.size(); ++p) {
    const std::string at = name + " point " + std::to_string(p);
    const Outcome want = evaluate(*a, points[p]);
    const Outcome got = evaluate(*b, points[p]);
    expect_true(at + " runs", !got.threw && !want.threw);
    if (got.threw || want.threw) continue;
    expect_as_accurate(at + " lp", got.lp, want.lp, truth[p][0]);
    for (size_t k = 0; k < want.grad.size(); ++k)
      expect_as_accurate(at + " grad[" + std::to_string(k) + "]", got.grad[k],
                         want.grad[k], truth[p][k + 1]);
  }
}

// ---------------------------------------------------------------------------
// Shared helpers used across multiple pass test files

inline std::optional<ir::Op> nth_loop(const Prog& p, OpKind kind, int k) {
  int seen = 0;
  for (OpId oi : p.m.region(p.m.functions[p.fn].body).ops) {
    const ir::Op op = p.m.op(oi);
    if (op.kind == kind && seen++ == k) return op;
  }
  return std::nullopt;
}

inline int count_kernel(const Prog& p, uint16_t opcode,
                        int* elementwise = nullptr) {
  int n = 0;
  if (elementwise) *elementwise = 0;
  std::vector<RegionId> stack{p.m.functions[p.fn].body};
  while (!stack.empty()) {
    const Region& r = p.m.region(stack.back());
    stack.pop_back();
    for (OpId oi : r.ops) {
      const ir::Op op = p.m.op(oi);
      for (int k = 0; k < op.n_regions; ++k) stack.push_back(op.region_id(k));
      if (op.kind != OpKind::CallKernel || p.m.sites[op.aux].opcode != opcode)
        continue;
      ++n;
      if (elementwise &&
          (p.m.sites[op.aux].variant & DensityMode::kElementwiseBit))
        ++*elementwise;
    }
  }
  return n;
}

// Table rows with a domain on (0, 1) or the real line, so that the points
// below exercise their values and pullbacks.

inline Prog recorded(const Prog& before, int* n = nullptr,
                     const LoopTableOptions& topt = {},
                     PassStats* st = nullptr) {
  Prog p = before;
  PassOptions opt;
  const int k = pass_loop_data_tables(p.m, p.fn, opt, topt, st);
  if (n) *n = k;
  return p;
}

// The same bits as `before` at every point, interpreted and in generated
// code.

inline void check_bits(const std::string& name, const Prog& before,
                       const Prog& p,
                       const std::vector<std::vector<double>>& points) {
  check_parity(name, before, p, points);
  check_parity(name + ", generated code", before, p, points, 0.0, true);
}

inline int run_pass_cases(
    const char* suite_name,
    std::initializer_list<std::pair<const char*, void (*)()>> cases) {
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
  return finish(suite_name);
}

}  // namespace stanli_pass_tests

#endif  // STANLI_TESTS_STANLIR_PASS_TEST_HELPERS_HPP
