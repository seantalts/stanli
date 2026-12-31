// StanLIR: structural reverse AD, the interpreter, cleanup passes, the JIT
// and the frame offsets. Each case checks gradients against an exact reference
// (a hand-differentiated recurrence or a closed form) and against central
// finite differences of the plain log density.
#include "env_helpers.hpp"
#include "expect.hpp"

#include <stanli/block_math.hpp>
#include <stanli/density_layout.hpp>
#include <stanli/density_registry.hpp>
#include <stanli/jit_blas.hpp>
#include <stanli/kernel_types.hpp>
#include <stanli/message_sink.hpp>
#include <stanli/optable.hpp>
#include <stanli/rejection.hpp>
#include <stanli/stanli_jit.h>
#include <stanli/stanlir.hpp>
#include <stanli/stanlir_block_plan.hpp>
#include <stanli/stanlir_core.hpp>
#include <stanli/stanlir_jit_runner.hpp>
#include <stanli/stanlir_passes.hpp>
#include <stanli/stanlir_semantics.hpp>
#include <stanli/stanlir_verify.hpp>

#include <stan/math.hpp>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <typeinfo>
#include <vector>

using namespace stanli;
using namespace stanli::ir;

namespace {

struct Model {
  Module m;
  uint32_t lp = kNone;
  uint32_t wa = kNone;
  AdResult ad;
};

// With `pad`, the function first defines that many unread constants, and
// Module::ops has no spare capacity when build_reverse_ad starts.
std::unique_ptr<Model> make(const std::function<void(Builder&)>& body,
                            AdOptions opt = {},
                            FunctionRole role = FunctionRole::LogProb,
                            int pad = 0) {
  auto M = std::make_unique<Model>();
  Builder b(M->m);
  M->lp = b.begin_function(role);
  for (int k = 0; k < pad; ++k) b.constant(0.0);
  body(b);
  if (pad) M->m.shrink_ops_to_fit();
  M->ad = build_reverse_ad(M->m, M->lp, opt);
  lower_to_core(M->m);
  return M;
}

std::unique_ptr<InterpRunner> runner(const Model& M) {
  return std::make_unique<InterpRunner>(M.m, M.ad, M.lp, M.wa);
}

// Writes each Const's value into its slot, as InterpRunner does when it
// binds a module. Generated code reads those slots and leaves them to the
// runner, so a test that runs a JitRunner on a frame of its own fills them.
void fill_consts(const Module& m, std::vector<double>& vals) {
  for (uint32_t oi = 0; oi < (uint32_t)m.num_ops(); ++oi) {
    const Op op = m.op(OpId{oi});
    if (op.kind != OpKind::Const || op.n_out < 1) continue;
    const ValueId y = m.out(op, 0);
    const int64_t off = m.val_offset[y.v], len = m.types[y.v].size();
    if (len < 1 || off + len > (int64_t)vals.size() ||
        (int64_t)op.aux + len > (int64_t)m.pool.size())
      continue;
    std::copy_n(m.pool.data() + op.aux, len, vals.data() + off);
  }
}

std::vector<double> gradient(InterpRunner& r, const std::vector<double>& x,
                             double* lp = nullptr) {
  const double v = r.forward(x.data());
  if (lp) *lp = v;
  std::vector<double> g(x.size());
  r.backward(g.data());
  return g;
}

std::vector<double> finite_diff(
    const std::function<double(const std::vector<double>&)>& f,
    const std::vector<double>& x) {
  std::vector<double> g(x.size());
  for (size_t k = 0; k < x.size(); ++k) {
    const double h = 1e-6 * std::max(1.0, std::fabs(x[k]));
    std::vector<double> hi = x, lo = x;
    hi[k] += h;
    lo[k] -= h;
    g[k] = (f(hi) - f(lo)) / (2 * h);
  }
  return g;
}

void expect_close(const std::string& what, double got, double want,
                  double rtol) {
  if (!(std::fabs(got - want) <= rtol * std::max(1.0, std::fabs(want))))
    report_mismatch(what, got, want, "not within tolerance");
}

// Gradient of the Fwd/Bwd pair against finite differences of the plain
// function.
void check_fd(const std::string& what, InterpRunner& r,
              const std::vector<double>& x, double rtol = 1e-6) {
  const std::vector<double> g = gradient(r, x);
  const std::vector<double> fd = finite_diff(
      [&](const std::vector<double>& p) { return r.forward_double(p.data()); },
      x);
  for (size_t k = 0; k < x.size(); ++k)
    expect_close(what + " fd[" + std::to_string(k) + "]", g[k], fd[k], rtol);
}

template <typename E>
bool throws(const std::function<void()>& f, const char* contains = nullptr) {
  try {
    f();
  } catch (const E& e) {
    return !contains ||
           std::string(e.what()).find(contains) != std::string::npos;
  } catch (...) {
    return false;
  }
  return false;
}

KernelSite site_of(KernelFn fwd, KernelFn bwd, int n_in) {
  KernelSite s;
  s.forward = fwd;
  s.backward = bwd;
  s.n_in = (uint8_t)n_in;
  return s;
}

int count_kind(const Module& m, RegionId region, OpKind kind) {
  int n = 0;
  for (OpId oi : m.region(region).ops) {
    const ir::Op op = m.op(oi);
    if (op.kind == kind) ++n;
    for (int r = 0; r < op.n_regions; ++r)
      n += count_kind(m, op.region_id(r), kind);
  }
  return n;
}

// The vals slots of the values that a function's ops define.
void collect_defined(const Module& m, RegionId region,
                     std::vector<uint8_t>& mark) {
  for (ValueId a : m.region(region).args)
    for (int64_t k = 0; k < m.type(a).size(); ++k)
      mark[(size_t)(m.val_offset[a.v] + k)] = 1;
  for (OpId oi : m.region(region).ops) {
    const ir::Op op = m.op(oi);
    for (int j = 0; j < op.n_out; ++j) {
      const ValueId y = m.out(op, j);
      for (int64_t k = 0; k < m.type(y).size(); ++k)
        mark[(size_t)(m.val_offset[y.v] + k)] = 1;
    }
    for (int r = 0; r < op.n_regions; ++r)
      collect_defined(m, op.region_id(r), mark);
  }
}

// ---------------------------------------------------------------------------
// 1. While with 0, 1 and 5 trips; `before` holds a nonlinear active op.
//
//   x = theta
//   while ((y = x + 0.5 sin(x) + 0.3) < c) x = y * w
//   target += y * y

struct WhileRef {
  double lp, d_theta, d_w;
  int64_t trips;
  std::vector<double> ys;
};

WhileRef while_reference(double theta, double w, double c, int max_y = 0) {
  WhileRef r{};
  double x = theta, dx_t = 1.0, dx_w = 0.0;
  for (;;) {
    const double y = x + 0.5 * std::sin(x) + 0.3;
    const double s = 1.0 + 0.5 * std::cos(x);
    const double dy_t = dx_t * s, dy_w = dx_w * s;
    r.ys.push_back(y);
    if (!(y < c) || (max_y && (int)r.ys.size() > max_y)) {
      r.lp = y * y;
      r.d_theta = 2 * y * dy_t;
      r.d_w = 2 * y * dy_w;
      return r;
    }
    x = y * w;
    dx_t = dy_t * w;
    dx_w = dy_w * w + y;
    ++r.trips;
  }
}

void test_while_trips() {
  const double theta = 0.2, w = 1.3;
  const WhileRef seq = while_reference(theta, w, 1e300, 8);
  for (int trips : {0, 1, 5}) {
    const double c =
        trips == 0 ? seq.ys[0] - 0.1
                   : 0.5 * (seq.ys[(size_t)trips - 1] + seq.ys[(size_t)trips]);
    auto M = make([&](Builder& b) {
      const ValueId th = b.param(Type::scalar());
      const ValueId wv = b.param(Type::scalar());
      const ValueId cv = b.constant(c);
      const auto out = b.while_loop(
          {th},
          [&](const std::vector<ValueId>& x) {
            const ValueId y =
                b.binary(BinaryOp::Add,
                         b.binary(BinaryOp::Add, x[0],
                                  b.binary(BinaryOp::Mul, b.constant(0.5),
                                           b.unary(UnaryOp::Sin, x[0]))),
                         b.constant(0.3));
            return std::make_pair(b.cmp(CmpOp::Lt, y, cv),
                                  std::vector<ValueId>{y});
          },
          [&](const std::vector<ValueId>& y) {
            return std::vector<ValueId>{b.binary(BinaryOp::Mul, y[0], wv)};
          });
      b.target_add(b.binary(BinaryOp::Mul, out[0], out[0]));
    });
    auto r = runner(*M);
    const WhileRef ref = while_reference(theta, w, c);
    const std::string tag = "while " + std::to_string(trips) + " trips";
    expect_true(tag + " reference trips", ref.trips == trips);
    double lp = 0;
    const std::vector<double> g = gradient(*r, {theta, w}, &lp);
    expect_ulp(tag + " lp", lp, ref.lp, 4);
    expect_ulp(tag + " d/dtheta", g[0], ref.d_theta, 16);
    expect_ulp(tag + " d/dw", g[1], ref.d_w, 16);
    // The trip count went on the trip stack and the sweep consumed it.
    r->forward(std::vector<double>{theta, w}.data());
    expect_true(tag + " trip pushed", r->frame().tape.trip_top == 1 &&
                                          r->frame().tape.trips[0] == trips);
    std::vector<double> g2(2);
    r->backward(g2.data());
    expect_true(tag + " tape consumed",
                r->frame().tape.trip_top == 0 && r->frame().tape.f64_top == 0);
    check_fd(tag, *r, {theta, w});
  }
}

// ---------------------------------------------------------------------------
// 2. A multi-sweep callback: one Fwd, three Bwd sweeps with different seeds.
//
//   s = [p0, p1]
//   for i in 0..9: a = s[0]; b = s[1];
//     s[0] = a + h * p0 * b; s[1] = b - h * p1 * sin(a)
//   results: s[0], s[1], s[0] * s[1]

struct Dual {
  double v, d0, d1;
};

void callback_reference(double p0, double p1, double out[3], double jac[3][2]) {
  const double h = 0.1;
  Dual a{p0, 1, 0}, b{p1, 0, 1};
  for (int i = 0; i < 10; ++i) {
    const Dual na{a.v + h * p0 * b.v, a.d0 + h * (b.v + p0 * b.d0),
                  a.d1 + h * p0 * b.d1};
    const double s = std::sin(a.v), co = std::cos(a.v);
    const Dual nb{b.v - h * p1 * s, b.d0 - h * p1 * co * a.d0,
                  b.d1 - h * (s + p1 * co * a.d1)};
    a = na;
    b = nb;
  }
  out[0] = a.v;
  out[1] = b.v;
  out[2] = a.v * b.v;
  jac[0][0] = a.d0;
  jac[0][1] = a.d1;
  jac[1][0] = b.d0;
  jac[1][1] = b.d1;
  jac[2][0] = a.d0 * b.v + a.v * b.d0;
  jac[2][1] = a.d1 * b.v + a.v * b.d1;
}

void test_multi_sweep_callback() {
  AdOptions opt;
  opt.multi_sweep = true;
  auto M = make(
      [&](Builder& b) {
        const ValueId p0 = b.param(Type::scalar());
        const ValueId p1 = b.param(Type::scalar());
        const ValueId h = b.constant(0.1);
        const ValueId zero = b.constant_i32(0), one = b.constant_i32(1);
        const ValueId s0 = b.concat({p0, p1});
        const auto s = b.for_loop(
            b.constant_i32(0), b.constant_i32(9), {s0},
            [&](ValueId, const std::vector<ValueId>& c) {
              const ValueId a = b.extract(c[0], {zero});
              const ValueId bb = b.extract(c[0], {one});
              const ValueId na = b.binary(
                  BinaryOp::Add, a,
                  b.binary(BinaryOp::Mul, b.binary(BinaryOp::Mul, h, p0), bb));
              const ValueId nb = b.binary(
                  BinaryOp::Sub, bb,
                  b.binary(BinaryOp::Mul, b.binary(BinaryOp::Mul, h, p1),
                           b.unary(UnaryOp::Sin, a)));
              const ValueId s1 = b.insert(c[0], {zero}, na);
              return std::vector<ValueId>{b.insert(s1, {one}, nb)};
            });
        const ValueId r0 = b.extract(s[0], {zero});
        const ValueId r1 = b.extract(s[0], {one});
        b.set_results({r0, r1, b.binary(BinaryOp::Mul, r0, r1)});
      },
      opt, FunctionRole::Callback);
  // The carried state is updated in place: one storage slot per trip.
  int in_place = 0;
  for (uint32_t oi = 0; oi < M->m.num_ops(); ++oi) {
    const ir::Op op = M->m.op(OpId{oi});
    if (op.kind == OpKind::Insert &&
        M->m.val_offset[M->m.in(op, 0).v] == M->m.val_offset[M->m.out(op).v])
      ++in_place;
  }
  expect_true("callback inserts run in place", in_place >= 2);
  auto r = runner(*M);
  const double p[2] = {0.7, 1.9};
  double out[3], ref_out[3], jac[3][2];
  callback_reference(p[0], p[1], ref_out, jac);
  r->callback_forward(p, out);
  for (int k = 0; k < 3; ++k)
    expect_ulp("callback result " + std::to_string(k), out[k], ref_out[k], 8);
  const std::vector<double> vals_before(r->frame().vals,
                                        r->frame().vals + r->frame().n_vals);
  std::vector<uint8_t> bwd_slot((size_t)M->m.n_vals, 0);
  collect_defined(M->m, M->m.functions[M->ad.bwd_fn].body, bwd_slot);
  const TapeArena& t = r->frame().tape;
  const int64_t f64_top = t.f64_top, bit_top = t.bit_top, trip_top = t.trip_top;
  const double seeds[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
  for (int sweep = 0; sweep < 2; ++sweep)
    for (int row = 0; row < 3; ++row) {
      double g[2];
      r->callback_backward(seeds[row], g);
      const std::string tag =
          "sweep " + std::to_string(sweep) + " row " + std::to_string(row);
      expect_ulp(tag + " d/dp0", g[0], jac[row][0], 64);
      expect_ulp(tag + " d/dp1", g[1], jac[row][1], 64);
      expect_true(tag + " tape tops intact", t.f64_top == f64_top &&
                                                 t.bit_top == bit_top &&
                                                 t.trip_top == trip_top);
      bool intact = true;
      for (size_t k = 0; k < vals_before.size(); ++k)
        if (!bwd_slot[k])
          intact &= std::memcmp(&vals_before[k], &r->frame().vals[k],
                                sizeof(double)) == 0;
      expect_true(tag + " primal values intact", intact);
    }
  // Finite differences of each result.
  for (int row = 0; row < 3; ++row) {
    auto f = [&](const std::vector<double>& x) {
      InterpRunner fresh(M->m, M->ad);
      double o[3];
      fresh.callback_forward(x.data(), o);
      return o[row];
    };
    const std::vector<double> fd = finite_diff(f, {p[0], p[1]});
    expect_close("callback fd row " + std::to_string(row) + " p0", jac[row][0],
                 fd[0], 1e-6);
    expect_close("callback fd row " + std::to_string(row) + " p1", jac[row][1],
                 fd[1], 1e-6);
  }
}

// ---------------------------------------------------------------------------
// touched_adjoint_ranges: a sweep that starts from zero in the ranges and
// from a poison everywhere else gives the bits of a sweep from an all-zero
// array, and leaves the poison where it was.

// The forward's parameters and results, whose cells a caller seeds or reads.
std::vector<ValueId> io_values(const Model& M) {
  const Function& fwd = M.m.functions[M.ad.fwd_fn];
  std::vector<ValueId> v = fwd.params;
  v.insert(v.end(), fwd.results.begin(), fwd.results.end());
  return v;
}

int64_t cell_offset(const Model& M, ValueId v) {
  const Function& bwd = M.m.functions[M.ad.bwd_fn];
  const uint32_t c =
      v.v < bwd.val_to_adj_cell.size() ? bwd.val_to_adj_cell[v.v] : kNone;
  return c == kNone ? -1 : bwd.adj_cell_offset[c];
}

// One sweep of `r`'s backward after its forward, seeded with `seeds` on the
// results and `lp_adj`, starting from zero in `zero` and from the poison
// elsewhere (`zero` null: everywhere zero). Returns the parameter adjoints
// and leaves the adjoint array in `adj`.
std::vector<double> sweep_from(const Model& M, InterpRunner& r,
                               const std::vector<double>& seeds, double lp_adj,
                               const std::vector<AdjRange>* zero,
                               std::vector<double>* adj) {
  IrFrame& f = r.frame();
  const double poison = std::numeric_limits<double>::signaling_NaN();
  for (int64_t k = 0; k < f.n_adj; ++k) f.adj[k] = zero ? poison : 0.0;
  if (zero)
    for (const AdjRange& z : *zero)
      for (int64_t k = z.begin; k < z.end; ++k) f.adj[k] = 0.0;
  const Function& fwd = M.m.functions[M.ad.fwd_fn];
  size_t s = 0;
  for (ValueId v : fwd.results) {
    const int64_t off = cell_offset(M, v);
    for (int64_t k = 0; k < M.m.type(v).size(); ++k, ++s)
      if (off >= 0) f.adj[off + k] += seeds[s];
  }
  f.tape.rewind_cursors();
  f.lp_adj = lp_adj;
  f.mode = 0;
  if (interpret(M.m, M.ad.bwd_fn, f) != 0) std::rethrow_exception(f.exception);
  std::vector<double> g;
  for (ValueId v : fwd.params) {
    const int64_t off = cell_offset(M, v);
    for (int64_t k = 0; k < M.m.type(v).size(); ++k)
      g.push_back(off >= 0 ? f.adj[off + k] : 0.0);
  }
  adj->assign(f.adj, f.adj + f.n_adj);
  return g;
}

void check_touched(const std::string& what, const Model& M,
                   const std::vector<double>& x,
                   const std::vector<std::vector<double>>& seeds,
                   double lp_adj) {
  const std::vector<AdjRange> z =
      touched_adjoint_ranges(M.m, M.ad.bwd_fn, io_values(M));
  const int64_t n_adj = M.m.functions[M.ad.bwd_fn].n_adj;
  bool ordered = true;
  for (size_t k = 0; k < z.size(); ++k) {
    ordered &= z[k].begin >= 0 && z[k].begin < z[k].end && z[k].end <= n_adj;
    if (k > 0) ordered &= z[k].begin > z[k - 1].end;
  }
  expect_true(what + " ranges sorted, disjoint and inside the array", ordered);
  expect_true(what + " ranges not empty", !z.empty());
  auto r = runner(M);
  for (size_t s = 0; s < seeds.size(); ++s) {
    std::vector<double> adj0, adj1;
    // A single-sweep pair pops its tape, so each sweep gets a forward.
    r->forward(x.data());
    const std::vector<double> want =
        sweep_from(M, *r, seeds[s], lp_adj, nullptr, &adj0);
    r->forward(x.data());
    const std::vector<double> got =
        sweep_from(M, *r, seeds[s], lp_adj, &z, &adj1);
    const std::string tag = what + " seed " + std::to_string(s);
    bool same = want.size() == got.size();
    for (size_t k = 0; same && k < want.size(); ++k)
      same = same_bits(want[k], got[k]);
    expect_true(tag + " gradient bits", same);
    // Every cell outside the ranges keeps its poison.
    bool kept = true;
    size_t at = 0;
    for (int64_t k = 0; k < n_adj; ++k) {
      while (at < z.size() && z[at].end <= k) ++at;
      const bool inside = at < z.size() && z[at].begin <= k;
      if (!inside)
        kept &= same_bits(adj1[(size_t)k],
                          std::numeric_limits<double>::signaling_NaN());
    }
    expect_true(tag + " cells outside untouched", kept);
  }
}

// ---------------------------------------------------------------------------
// Adjoints as values: a scalar temporary has no adjoint cell.

// The first For op directly in `region`, or invalid OpId.
OpId first_for(const Module& m, RegionId region) {
  for (OpId oi : m.region(region).ops)
    if (m.op(oi).kind == OpKind::For) return oi;
  return OpId{};
}

// Doubles pushed on the f64 tape per run of `region` (not nested ones).
int64_t pushed_doubles(const Module& m, RegionId region) {
  int64_t n = 0;
  for (OpId oi : m.region(region).ops) {
    const ir::Op op = m.op(oi);
    if (op.kind == OpKind::TapePushF64)
      for (int k = 0; k < op.n_in; ++k) n += m.type(m.in(op, k)).size();
  }
  return n;
}

// Adjoint-cell ops (AdjAccum, AdjZero, AdjRead) directly in `region`.
int adjoint_ops(const Module& m, RegionId region) {
  int n = 0;
  for (OpId oi : m.region(region).ops) {
    const OpKind k = m.op(oi).kind;
    n += k == OpKind::AdjAccum || k == OpKind::AdjZero || k == OpKind::AdjRead;
  }
  return n;
}

// The gradient on the interpreter and, where this process can compile, on
// native code: both must give the same bits.
std::vector<double> gradient_both(const std::string& what, const Model& M,
                                  const std::vector<double>& x) {
  auto r = runner(M);
  const std::vector<double> g = gradient(*r, x);
  if (jit_available()) {
    JitPolicy policy;
    policy.mode = JitMode::Force;
    JitEntries e;
    e.fwd = M.ad.fwd_fn;
    e.bwd = M.ad.bwd_fn;
    const auto code = JitRunner::compile(M.m, e, policy, what);
    expect_true(what + " compiles", code->compiled());
    auto n = runner(M);
    n->set_jit(code);
    const std::vector<double> gn = gradient(*n, x);
    bool same = gn.size() == g.size();
    for (size_t k = 0; same && k < g.size(); ++k) same = same_bits(g[k], gn[k]);
    expect_true(what + " native gradient matches the interpreter", same);
  }
  return g;
}

void test_adjoints_as_values() {
  // t = log(exp(x0) + x1 * x2) * x0 - x1: every temporary is a scalar that
  // one straight-line region defines and uses up.
  auto M = make([&](Builder& b) {
    const ValueId x = b.param(Type::vec(3));
    const ValueId x0 = b.extract(x, {b.constant_i32(0)});
    const ValueId x1 = b.extract(x, {b.constant_i32(1)});
    const ValueId x2 = b.extract(x, {b.constant_i32(2)});
    const ValueId s = b.binary(BinaryOp::Add, b.unary(UnaryOp::Exp, x0),
                               b.binary(BinaryOp::Mul, x1, x2));
    const ValueId l = b.unary(UnaryOp::Log, s);
    b.target_add(b.binary(BinaryOp::Sub, b.binary(BinaryOp::Mul, l, x0), x1));
  });
  const Function& bwd = M->m.functions[M->ad.bwd_fn];
  // Cells for x and for the value that the target reads, nothing else.
  expect_true("straight line: cells for x and the target only", bwd.n_adj == 4);
  expect_true("straight line: no AdjZero",
              count_kind(M->m, bwd.body, OpKind::AdjZero) == 0);
  expect_true("straight line: one AdjRead",
              count_kind(M->m, bwd.body, OpKind::AdjRead) == 1);
  const std::vector<double> x = {0.3, 1.7, -0.25};
  const std::vector<double> g = gradient_both("straight line", *M, x);
  const long double e = expl(x[0]), s = e + (long double)x[1] * x[2];
  const long double l = logl(s);
  expect_ulp("straight line d/dx0", g[0], (double)(e / s * x[0] + l), 4);
  expect_ulp("straight line d/dx1", g[1], (double)(x[0] * x[2] / s - 1), 4);
  expect_ulp("straight line d/dx2", g[2], (double)(x[0] * x[1] / s), 4);
}

void test_loop_adjoints() {
  // lp = sum_i log(exp(a x_i) + exp(b x_i)) over data x.
  const std::vector<double> xs = {0.5, -1.25, 2.0, 0.75, -0.3};
  auto M = make([&](Builder& b) {
    b.module().data_pool = xs;
    const ValueId a = b.param(Type::scalar());
    const ValueId bb = b.param(Type::scalar());
    const ValueId xd = b.data(Type::vec((int32_t)xs.size()), 0);
    const auto out = b.for_loop(
        b.constant_i32(0), b.constant_i32((int32_t)xs.size() - 1),
        {b.constant(0.0)}, [&](ValueId i, const std::vector<ValueId>& c) {
          const ValueId xi = b.extract(xd, {i});
          const ValueId s =
              b.binary(BinaryOp::Add,
                       b.unary(UnaryOp::Exp, b.binary(BinaryOp::Mul, a, xi)),
                       b.unary(UnaryOp::Exp, b.binary(BinaryOp::Mul, bb, xi)));
          return std::vector<ValueId>{
              b.binary(BinaryOp::Add, c[0], b.unary(UnaryOp::Log, s))};
        });
    b.target_add(out[0]);
  });
  const Module& m = M->m;
  const OpId ff = first_for(m, m.functions[M->ad.fwd_fn].body);
  const OpId bf = first_for(m, m.functions[M->ad.bwd_fn].body);
  expect_true("loop: both sweeps loop", ff.valid() && bf.valid());
  if (!ff.valid() || !bf.valid()) return;
  // The trip index and both exps; their sum s = e1 + e2 is rematerialized.
  const int64_t pushed = pushed_doubles(m, m.op(ff).region_id(0));
  expect_true("loop: three doubles per trip, got " + std::to_string(pushed),
              pushed == 3);
  // The carried sum's cell (read, zeroed, added to) and the two parameters;
  // no temporary has a cell.
  const int adj = adjoint_ops(m, m.op(bf).region_id(0));
  expect_true(
      "loop: at most 5 adjoint-cell ops per trip, got " + std::to_string(adj),
      adj <= 5);
  expect_true("loop: AdjZero only for the carried sum",
              count_kind(m, m.op(bf).region_id(0), OpKind::AdjZero) <= 1);
  const std::vector<double> p = {0.4, -0.9};
  const std::vector<double> g = gradient_both("loop", *M, p);
  long double ga = 0, gb = 0;
  for (double x : xs) {
    const long double e1 = expl(p[0] * (long double)x),
                      e2 = expl(p[1] * (long double)x);
    ga += x * e1 / (e1 + e2);
    gb += x * e2 / (e1 + e2);
  }
  expect_ulp("loop d/da", g[0], (double)ga, 8);
  expect_ulp("loop d/db", g[1], (double)gb, 8);
}

void test_touched_adjoint_ranges() {
  // A multi-sweep callback: a loop that updates its state in place.
  AdOptions opt;
  opt.multi_sweep = true;
  auto cb = make(
      [&](Builder& b) {
        const ValueId p0 = b.param(Type::scalar());
        const ValueId p1 = b.param(Type::scalar());
        const ValueId zero = b.constant_i32(0), one = b.constant_i32(1);
        const auto s = b.for_loop(
            b.constant_i32(0), b.constant_i32(4), {b.concat({p0, p1})},
            [&](ValueId, const std::vector<ValueId>& c) {
              const ValueId a = b.extract(c[0], {zero});
              const ValueId bb = b.extract(c[0], {one});
              const ValueId na =
                  b.binary(BinaryOp::Add, a, b.binary(BinaryOp::Mul, p0, bb));
              const ValueId nb =
                  b.binary(BinaryOp::Sub, bb, b.unary(UnaryOp::Sin, a));
              return std::vector<ValueId>{
                  b.insert(b.insert(c[0], {zero}, na), {one}, nb)};
            });
        const ValueId r0 = b.extract(s[0], {zero});
        b.set_results({r0, b.binary(BinaryOp::Mul, r0, p1)});
      },
      opt, FunctionRole::Callback);
  check_touched("callback", *cb, {0.7, 1.9}, {{1, 0}, {0, 1}, {0.5, -2}}, 0.0);
  // A log density with a branch, a while loop and an inactive parameter.
  auto lp = make([&](Builder& b) {
    const ValueId x = b.param(Type::vec(3));
    const ValueId d = b.param(Type::scalar(), true, false);
    const ValueId x0 = b.extract(x, {b.constant_i32(0)});
    const ValueId x1 = b.extract(x, {b.constant_i32(1)});
    const auto y = b.if_else(
        b.cmp(CmpOp::Gt, x0, d),
        [&] { return std::vector<ValueId>{b.unary(UnaryOp::Exp, x1)}; },
        [&] { return std::vector<ValueId>{b.unary(UnaryOp::Log, x1)}; });
    const auto w = b.while_loop(
        {y[0]},
        [&](const std::vector<ValueId>& c) {
          return std::make_pair(b.cmp(CmpOp::Lt, c[0], b.constant(20.0)),
                                std::vector<ValueId>{c[0]});
        },
        [&](const std::vector<ValueId>& c) {
          return std::vector<ValueId>{b.binary(BinaryOp::Mul, c[0], x0)};
        });
    b.target_add(b.binary(BinaryOp::Add, w[0], b.reduce(ReduceOp::Sum, x)));
  });
  check_touched("log density", *lp, {1.5, 0.25, -3, 0.5}, {{}}, 1.0);
}

// ---------------------------------------------------------------------------
// 3. A kernel that runs a nested StanLIR log density on its own frame.

struct Nested {
  std::unique_ptr<Model> model;
  std::unique_ptr<InterpRunner> run;
};

Nested* nested_of(const KernelCtx& c) {
  return const_cast<Nested*>(static_cast<const Nested*>(c.udata));
}

void nested_forward(KernelCtx& c) {
  c.out.data[0] = nested_of(c)->run->forward(c.in[0].data);
}

void nested_backward(KernelCtx& c) {
  Nested* n = nested_of(c);
  n->run->forward(c.in[0].data);
  double g = 0;
  n->run->backward(&g);
  if (c.in_adj[0].data) c.in_adj[0].data[0] += c.out_adj * g;
}

void test_reentrant_nested_frame() {
  auto nested = std::make_shared<Nested>();
  nested->model = make([](Builder& b) {
    const ValueId z = b.param(Type::scalar());
    b.if_else(
        b.cmp(CmpOp::Lt, z, b.constant(0.0)),
        [&] {
          b.reject("z must be nonnegative; found z = ", {z});
          return std::vector<ValueId>{};
        },
        [] { return std::vector<ValueId>{}; });
    b.target_add(b.binary(BinaryOp::Mul, b.constant(-0.5),
                          b.binary(BinaryOp::Mul, z, z)));
    b.target_add(b.unary(UnaryOp::Log1p, z));
  });
  nested->run = runner(*nested->model);
  auto M = make([&](Builder& b) {
    KernelSite s = site_of(nested_forward, nested_backward, 1);
    s.udata = std::shared_ptr<const void>(nested, nested.get());
    const uint32_t site = b.add_site(s);
    const ValueId th = b.param(Type::scalar());
    const auto acc = b.for_loop(
        b.constant_i32(0), b.constant_i32(2), {b.constant(0.0)},
        [&](ValueId i, const std::vector<ValueId>& c) {
          const ValueId x =
              b.binary(BinaryOp::Add, th,
                       b.binary(BinaryOp::Mul, b.cast(CastOp::ToF64, i),
                                b.constant(0.5)));
          const ValueId t = b.call_kernel(site, {x}, {Type::scalar()})[0];
          return std::vector<ValueId>{b.binary(BinaryOp::Add, c[0], t)};
        });
    b.target_add(acc[0]);
    b.target_add(b.binary(BinaryOp::Mul, th, th));
  });
  auto r = runner(*M);
  auto expected = [](double th, double* grad) {
    double lp = th * th, g = 2 * th;
    for (int i = 0; i < 3; ++i) {
      const double x = th + 0.5 * i;
      lp += -0.5 * (x * x) + std::log1p(x);
      g += -x + 1.0 / (1.0 + x);
    }
    *grad = g;
    return lp;
  };
  double want_g = 0;
  const double want_lp = expected(0.7, &want_g);
  double lp = 0;
  std::vector<double> g = gradient(*r, {0.7}, &lp);
  expect_ulp("nested lp", lp, want_lp, 8);
  expect_ulp("nested gradient", g[0], want_g, 8);
  check_fd("nested", *r, {0.7});
  // The inner rejection surfaces as the outer forward's error, and neither
  // frame keeps stale state.
  expect_true("nested rejection propagates",
              throws<std::domain_error>(
                  [&] { r->forward(std::vector<double>{-2.0}.data()); },
                  "z must be nonnegative; found z = -2"));
  expect_true("outer frame holds no exception", !r->frame().exception);
  expect_true("inner frame holds no exception",
              !nested->run->frame().exception);
  expect_true("no reverse after a rejected forward",
              throws<std::logic_error>([&] {
                double gg;
                r->backward(&gg);
              }));
  g = gradient(*r, {0.7}, &lp);
  expect_ulp("nested lp after rejection", lp, want_lp, 8);
  expect_ulp("nested gradient after rejection", g[0], want_g, 8);
  double z = 1.5, gz = 0;
  const double inner_lp = nested->run->forward(&z);
  nested->run->backward(&gz);
  expect_ulp("inner frame alone", inner_lp, -0.5 * (z * z) + std::log1p(z), 4);
  expect_ulp("inner gradient alone", gz, -z + 1.0 / (1.0 + z), 4);
}

// ---------------------------------------------------------------------------
// 4. Errors in the reverse sweep, and rejections inside If, For and While.

void throwing_forward(KernelCtx& c) { c.out.data[0] = 3.0 * c.in[0].data[0]; }
void throwing_backward(KernelCtx& c) {
  if (c.in[0].data[0] > 1.0) throw std::domain_error("backward failed here");
  if (c.in_adj[0].data) c.in_adj[0].data[0] += 3.0 * c.out_adj;
}

void test_errors() {
  auto M = make([](Builder& b) {
    const uint32_t site =
        b.add_site(site_of(throwing_forward, throwing_backward, 1));
    const ValueId th = b.param(Type::scalar());
    const ValueId y = b.call_kernel(site, {th}, {Type::scalar()})[0];
    b.target_add(b.unary(UnaryOp::Exp, y));
  });
  auto r = runner(*M);
  r->forward(std::vector<double>{2.0}.data());
  expect_true("backward error rethrown", throws<std::domain_error>(
                                             [&] {
                                               double g;
                                               r->backward(&g);
                                             },
                                             "backward failed here"));
  expect_true("backward error clears the frame", !r->frame().exception);
  expect_true("no second sweep after a failed one",
              throws<std::logic_error>([&] {
                double g;
                r->backward(&g);
              }));
  double lp = 0;
  const std::vector<double> g = gradient(*r, {0.5}, &lp);
  expect_ulp("after a failed backward", g[0], 3.0 * std::exp(1.5), 4);

  using Shape = std::function<void(Builder&, ValueId)>;
  const std::vector<std::pair<const char*, Shape>> shapes = {
      {"if",
       [](Builder& b, ValueId th) {
         b.if_else(
             b.cmp(CmpOp::Gt, th, b.constant(1.0)),
             [&] {
               b.reject("theta too large: ", {th});
               return std::vector<ValueId>{};
             },
             [] { return std::vector<ValueId>{}; });
         b.target_add(b.binary(BinaryOp::Mul, th, th));
       }},
      {"for",
       [](Builder& b, ValueId th) {
         const auto acc = b.for_loop(
             b.constant_i32(0), b.constant_i32(3), {b.constant(0.0)},
             [&](ValueId i, const std::vector<ValueId>& c) {
               const ValueId bad = b.binary(
                   BinaryOp::And, b.cmp(CmpOp::Eq, i, b.constant_i32(2)),
                   b.cmp(CmpOp::Gt, th, b.constant(1.0)));
               b.if_else(
                   bad,
                   [&] {
                     b.reject("theta too large: ", {th});
                     return std::vector<ValueId>{};
                   },
                   [] { return std::vector<ValueId>{}; });
               const ValueId t =
                   b.binary(BinaryOp::Mul, b.unary(UnaryOp::Exp, th),
                            b.cast(CastOp::ToF64, i));
               return std::vector<ValueId>{b.binary(BinaryOp::Add, c[0], t)};
             });
         b.target_add(acc[0]);
       }},
      {"while",
       [](Builder& b, ValueId th) {
         const auto x = b.while_loop(
             {b.constant(1.0)},
             [&](const std::vector<ValueId>& c) {
               return std::make_pair(b.cmp(CmpOp::Lt, c[0], b.constant(10.0)),
                                     std::vector<ValueId>{c[0]});
             },
             [&](const std::vector<ValueId>& c) {
               const ValueId nx =
                   b.binary(BinaryOp::Add,
                            b.binary(BinaryOp::Mul, c[0], b.constant(2)), th);
               const ValueId bad = b.binary(
                   BinaryOp::And, b.cmp(CmpOp::Gt, nx, b.constant(5.0)),
                   b.cmp(CmpOp::Gt, th, b.constant(1.0)));
               b.if_else(
                   bad,
                   [&] {
                     b.reject("theta too large: ", {th});
                     return std::vector<ValueId>{};
                   },
                   [] { return std::vector<ValueId>{}; });
               return std::vector<ValueId>{nx};
             });
         b.target_add(b.unary(UnaryOp::Log, x[0]));
       }},
  };
  for (const auto& shape : shapes) {
    auto S =
        make([&](Builder& b) { shape.second(b, b.param(Type::scalar())); });
    auto rr = runner(*S);
    const std::string tag = std::string("reject in ") + shape.first;
    gradient(*rr, {0.5});
    expect_true(tag + " rejects",
                throws<std::domain_error>(
                    [&] { rr->forward(std::vector<double>{1.5}.data()); },
                    "theta too large: 1.5"));
    expect_true(tag + " refuses a reverse sweep", throws<std::logic_error>([&] {
                  double gg;
                  rr->backward(&gg);
                }));
    // The next forward starts from an empty tape.
    rr->forward(std::vector<double>{0.5}.data());
    auto fresh = runner(*S);
    fresh->forward(std::vector<double>{0.5}.data());
    expect_true(tag + " tape reset",
                rr->frame().tape.f64_top == fresh->frame().tape.f64_top &&
                    rr->frame().tape.bit_top == fresh->frame().tape.bit_top &&
                    rr->frame().tape.trip_top == fresh->frame().tape.trip_top);
    check_fd(tag, *rr, {0.5});
  }
}

// ---------------------------------------------------------------------------
// 5. kStaticVar decides overload laws; kNeedsAdjoint only prunes.

struct SeenAdj {
  bool called = false;
  bool in0 = false, in1 = false;
  uint8_t variant = 0;
} g_seen_adj;

void pair_forward(KernelCtx& c) {
  c.out.data[0] = c.in[0].data[0] * c.in[1].data[0];
}
void pair_backward(KernelCtx& c) {
  g_seen_adj.called = true;
  g_seen_adj.in0 = c.in_adj[0].data != nullptr;
  g_seen_adj.in1 = c.in_adj[1].data != nullptr;
  g_seen_adj.variant = c.variant;
  if (c.in_adj[0].data) c.in_adj[0].data[0] += c.out_adj * c.in[1].data[0];
  if (c.in_adj[1].data) c.in_adj[1].data[0] += c.out_adj * c.in[0].data[0];
}

void test_static_var_activity() {
  ValueId z, fmax_out;
  OpId pow_op;
  auto M = make([&](Builder& b) {
    KernelSite s = site_of(pair_forward, pair_backward, 2);
    s.variant = 0x2A;
    const uint32_t site = b.add_site(s);
    const ValueId th = b.param(Type::scalar());
    // A model-block local holding data: statically a var.
    z = b.constant(2.0);
    b.mark_static_var(z);
    fmax_out = b.binary(BinaryOp::Fmax, th, z);
    b.target_add(fmax_out);
    const ValueId zero = b.constant(0.0);
    b.mark_static_var(zero);
    const ValueId p = b.binary(BinaryOp::Pow, zero, th, kPowZeroBaseScalar);
    pow_op = OpId{(uint32_t)b.module().num_ops() - 1};
    b.target_add(p);
    b.target_add(b.call_kernel(site, {th, z}, {Type::scalar()})[0]);
  });
  const Module& m = M->m;
  expect_true("z keeps kStaticVar", m.type(z).has(kStaticVar));
  expect_true("z needs no adjoint", !m.type(z).has(kNeedsAdjoint));
  uint8_t fmax_law = 0xFF;
  for (uint32_t oi = 0; oi < m.num_ops(); ++oi) {
    const ir::Op op = m.op(OpId{oi});
    if (op.kind == OpKind::Binary && op.sub == (uint16_t)BinaryOp::Fmax)
      fmax_law = op.law;
  }
  expect_true("fmax keeps its var,var law", fmax_law == 3);
  expect_true("pow keeps its law", m.op(pow_op).law == kPowZeroBaseScalar);
  auto r = runner(*M);
  double lp = 0;
  // At the tie, fmax(var, var) routes to b (z): theta gets nothing from it.
  // pow(0, theta) with theta = 2: the zero base adds 0. The kernel: z.
  const std::vector<double> g = gradient(*r, {2.0}, &lp);
  expect_eq("fmax tie routes to the static var", g[0], 2.0);
  expect_true("kernel backward called", g_seen_adj.called);
  expect_true("active input has an adjoint", g_seen_adj.in0);
  expect_true("inactive input gets in_adj null", !g_seen_adj.in1);
  expect_true("variant reaches the kernel", g_seen_adj.variant == 0x2A);
  // Away from the tie theta wins.
  const std::vector<double> g3 = gradient(*r, {3.0}, &lp);
  expect_eq("fmax away from the tie", g3[0], 1.0 + 2.0);
}

// ---------------------------------------------------------------------------
// 6. Select routes the adjoint to the taken arm: the untaken arm gets zero,
// even from an infinite seed (a mask times inf would be NaN). The sign of
// a zero adjoint is not part of the contract.

// expm1's rule reads x where y <= -0.5 (exp(x) there, y + 1 elsewhere), so
// the reverse sweep needs each iteration's x, not only its y.
void test_expm1_pullback_reads_x() {
  auto M = make([&](Builder& b) {
    const ValueId th = b.param(Type::scalar());
    const auto c = b.for_loop(
        b.constant_i32(0), b.constant_i32(2), {th},  // three trips
        [&](ValueId, const std::vector<ValueId>& c) {
          return std::vector<ValueId>{b.binary(
              BinaryOp::Sub, b.unary(UnaryOp::Expm1, c[0]), b.constant(1.0))};
        });
    b.target_add(c[0]);
  });
  auto r = runner(*M);
  double x = -2.0, want_g = 1.0;
  for (int i = 0; i < 3; ++i) {
    want_g *= std::exp(x);
    x = std::expm1(x) - 1.0;
  }
  double lp = 0;
  std::vector<double> g = gradient(*r, {-2.0}, &lp);
  expect_ulp("expm1 chain lp", lp, x, 0);
  expect_ulp("expm1 chain gradient", g[0], want_g, 4);
  check_fd("expm1 chain", *r, {-2.0});
}

// Multiply-add contraction (contract_fma) on a loop-carried value, in all
// three forms:
//   y = th; three trips of { y = y*a + d; y = y - a*d; y = a*y - d }
//   target += y
// The plain and Fwd functions fuse the same three pairs, so a values-only
// forward gives the gradient's bits. STANLI_STRICT, which selected a tier
// without contraction, is ignored: the same bits, and one notice on the
// diagnostic sink (none on the message sink, which takes print() output)
// however many programs are built.
void test_fma_contraction() {
  const auto build = [] {
    return make([&](Builder& b) {
      const ValueId th = b.param(Type::scalar());
      const ValueId a = b.param(Type::scalar());
      const ValueId d = b.param(Type::scalar());
      const auto y = b.for_loop(
          b.constant_i32(0), b.constant_i32(2), {th},  // three trips
          [&](ValueId, const std::vector<ValueId>& c) {
            ValueId v =
                b.binary(BinaryOp::Add, b.binary(BinaryOp::Mul, c[0], a), d);
            v = b.binary(BinaryOp::Sub, v, b.binary(BinaryOp::Mul, a, d));
            v = b.binary(BinaryOp::Sub, b.binary(BinaryOp::Mul, a, v), d);
            return std::vector<ValueId>{v};
          });
      b.target_add(y[0]);
    });
  };
  const auto fmas = [](const Model& M, uint32_t fn) {
    return count_kind(M.m, M.m.functions[fn].body, OpKind::Ternary);
  };
  const std::vector<double> x = {0.7, 1.0 + std::ldexp(1.0, -30), -0.4};
  // The reference, fused as the interpreter fuses, with forward-mode
  // derivatives in (th, a, d).
  const auto reference = [&](bool fuse, double* g) {
    const auto mad = [&](double p, double q, double r) {
      return fuse ? std::fma(p, q, r) : p * q + r;
    };
    const double a = x[1], d = x[2];
    double y = x[0], dy[3] = {1, 0, 0};
    for (int i = 0; i < 3; ++i) {
      const double y1 = mad(y, a, d);
      const double d1[3] = {dy[0] * a, dy[1] * a + y, dy[2] * a + 1};
      const double y2 = mad(-a, d, y1);
      const double d2[3] = {d1[0], d1[1] - d, d1[2] - a};
      y = mad(a, y2, -d);
      dy[0] = a * d2[0];
      dy[1] = a * d2[1] + y2;
      dy[2] = a * d2[2] - 1;
    }
    for (int k = 0; k < 3; ++k) g[k] = dy[k];
    return y;
  };
#if defined(__aarch64__) || defined(__FMA__)
  const bool fuse = true;
#elif defined(__x86_64__) && (defined(__clang__) || defined(__GNUC__))
  __builtin_cpu_init();
  const bool fuse =
      __builtin_cpu_supports("fma") && __builtin_cpu_supports("avx");
#else
  const bool fuse = false;
#endif
  // The notice comes once per process, so an STANLI_STRICT already set
  // when the suite started may have used it up.
  const bool ambient = std::getenv("STANLI_STRICT") != nullptr;
  std::vector<std::string> notes, prints;
  set_diagnostic_sink([&](const char* text, std::size_t len) {
    notes.emplace_back(text, len);
  });
  set_message_sink([&](const char* text, std::size_t len) {
    prints.emplace_back(text, len);
  });
  double lp_unset = 0;
  std::vector<double> g_unset;
  for (const char* env : {(const char*)nullptr, "1", "1"}) {
    if (env)
      test_setenv("STANLI_STRICT", env);
    else
      test_unsetenv("STANLI_STRICT");
    const auto M = build();
    const std::string at =
        std::string("fma ") + (env ? "STANLI_STRICT=1 " : "");
    expect_eq(at + "plain count", fmas(*M, M->lp), 3);
    expect_eq(at + "Fwd count", fmas(*M, M->ad.fwd_fn), 3);
    auto r = runner(*M);
    double g_want[3];
    const double lp_want = reference(fuse, g_want);
    double lp = 0;
    const std::vector<double> g = gradient(*r, x, &lp);
    expect_ulp(at + "lp", lp, lp_want, 0);
    expect_ulp(at + "values-only lp", r->forward_double(x.data()), lp, 0);
    for (int k = 0; k < 3; ++k)
      expect_close(at + "grad[" + std::to_string(k) + "]", g[k], g_want[k],
                   1e-13);
    check_fd(at + "fd", *r, x);
    if (!env) {
      lp_unset = lp;
      g_unset = g;
    } else {
      expect_true(at + "same bits as unset", lp == lp_unset && g == g_unset);
    }
  }
  test_unsetenv("STANLI_STRICT");
  set_message_sink(nullptr);
  set_diagnostic_sink(nullptr);
  int strict_notes = 0, default_tier = 0;
  for (const std::string& n : notes) {
    strict_notes += n.find("STANLI_STRICT") != std::string::npos;
    default_tier += n.find("held to the default tier") != std::string::npos;
  }
  if (!ambient) {
    expect_eq("one STANLI_STRICT notice", strict_notes, 1);
    expect_eq("the notice names the default tier", default_tier, 1);
  }
  expect_eq("no STANLI_STRICT notice among print() lines", (int)prints.size(),
            0);
}

void test_select_negative_zero() {
  for (int taken = 0; taken < 2; ++taken) {
    auto M = make(
        [&](Builder& b) {
          const ValueId a = b.param(Type::scalar());
          const ValueId bb = b.param(Type::scalar());
          const ValueId c = b.cast(CastOp::ToI1, b.constant((double)taken));
          b.set_results({b.select(c, a, bb), bb});
        },
        {}, FunctionRole::Callback);
    auto r = runner(*M);
    const double p[2] = {1.5, -4.0};
    double out[2], g[2];
    r->callback_forward(p, out);
    expect_eq("select value", out[0], taken ? 1.5 : -4.0);
    const double seeds[2] = {1.0, -0.0};
    r->callback_backward(seeds, g);
    if (taken) {
      expect_eq("taken arm a", g[0], 1.0);
      expect_true("untaken arm b is zero", g[1] == 0);
    } else {
      expect_eq("untaken arm a", g[0], 0.0);
      expect_eq("taken arm b", g[1], 1.0);
    }
    const double inf = std::numeric_limits<double>::infinity();
    const double inf_seeds[2] = {inf, 0.0};
    r->callback_forward(p, out);
    r->callback_backward(inf_seeds, g);
    expect_true("an infinite seed leaves the untaken arm zero",
                taken ? g[1] == 0 : g[0] == 0);
    expect_true("an infinite seed reaches the taken arm",
                taken ? g[0] == inf : g[1] == inf);
  }
}

// ---------------------------------------------------------------------------
// 7. Duplicate-index Insert, the elements it overwrites, and Gather /
// ScatterAdd with colliding indices.

void test_duplicate_indices() {
  {
    // x' = x; x'[[1, 0, 1]] = v; target += [1, 2, 3] . x'
    auto M = make([](Builder& b) {
      const ValueId x = b.param(Type::vec(3));
      const ValueId v = b.param(Type::vec(3));
      const ValueId xp = b.insert(x, {b.constant_ivec({1, 0, 1})}, v);
      b.target_add(b.reduce(
          ReduceOp::Sum,
          b.binary(BinaryOp::Mul, xp, b.constant_vec({1.0, 2.0, 3.0}))));
    });
    auto r = runner(*M);
    const std::vector<double> p = {0.1, 0.2, 0.3, 1.0, 2.0, 4.0};
    double lp = 0;
    const std::vector<double> g = gradient(*r, p, &lp);
    expect_eq("dup insert lp", lp, 2.0 * 1 + 4.0 * 2 + 0.3 * 3);
    const double want[6] = {0, 0, 3, 0, 1, 2};
    for (int k = 0; k < 6; ++k)
      expect_eq("dup insert grad " + std::to_string(k), g[(size_t)k], want[k]);
    check_fd("dup insert", *r, p);
  }
  {
    // x = exp(u); target += sum(x); x[[1, 0, 1]] = v; target += w . x
    // exp's pullback reads x, which the in-place Insert overwrote.
    ValueId xv, xpv;
    auto M = make([&](Builder& b) {
      const ValueId u = b.param(Type::vec(3));
      const ValueId v = b.param(Type::vec(3));
      xv = b.unary(UnaryOp::Exp, u);
      b.target_add(b.reduce(ReduceOp::Sum, xv));
      xpv = b.insert(xv, {b.constant_ivec({1, 0, 1})}, v);
      b.target_add(b.reduce(
          ReduceOp::Sum,
          b.binary(BinaryOp::Mul, xpv, b.constant_vec({1.0, 2.0, 3.0}))));
    });
    expect_true("insert shares storage",
                M->m.val_offset[xv.v] == M->m.val_offset[xpv.v]);
    bool saves = false;
    for (uint32_t oi = 0; oi < M->m.num_ops(); ++oi) {
      const ir::Op op = M->m.op(OpId{oi});
      if (op.kind == OpKind::Insert && (op.law & kInsertSaveOld)) saves = true;
    }
    expect_true("insert saves what it overwrites", saves);
    auto r = runner(*M);
    const std::vector<double> p = {0.1, -0.2, 0.3, 1.0, 2.0, 4.0};
    const std::vector<double> g = gradient(*r, p);
    const double want[6] = {
        std::exp(0.1), std::exp(-0.2), std::exp(0.3) * 4.0, 0, 1, 2};
    for (int k = 0; k < 6; ++k)
      expect_ulp("undo insert grad " + std::to_string(k), g[(size_t)k], want[k],
                 2);
    check_fd("undo insert", *r, p);
  }
  {
    // Gather [2, 2, 2]: the reverse adds in descending n, as Stan unwinds
    // its uses. Ascending order would give 0 instead of 1.
    auto M = make([](Builder& b) {
      const ValueId x = b.param(Type::vec(3));
      const ValueId y = b.gather(x, b.constant_ivec({2, 2, 2}));
      b.target_add(b.reduce(
          ReduceOp::Sum,
          b.binary(BinaryOp::Mul, y, b.constant_vec({1.0, 1e16, -1e16}))));
    });
    auto r = runner(*M);
    const std::vector<double> g = gradient(*r, {0.5, 0.25, 0.125});
    expect_eq("gather dup descending", g[2], 1.0);
    expect_eq("gather untouched", g[0], 0.0);
  }
  {
    // ScatterAdd with three colliding indices, and a Gather of four.
    auto M = make([](Builder& b) {
      const ValueId base = b.param(Type::vec(3));
      const ValueId v = b.param(Type::vec(4));
      const ValueId y = b.scatter_add(base, b.constant_ivec({1, 1, 1, 0}), v);
      const ValueId sq = b.binary(BinaryOp::Mul, y, y);
      const ValueId gth = b.gather(sq, b.constant_ivec({1, 1, 1, 2}));
      b.target_add(b.reduce(ReduceOp::Sum, gth));
    });
    auto r = runner(*M);
    const std::vector<double> p = {0.5, -1.0, 2.0, 0.1, 0.2, 0.3, 0.4};
    const std::vector<double> g = gradient(*r, p);
    const double y1 = -1.0 + 0.1 + 0.2 + 0.3, y2 = 2.0;
    const double want[7] = {0, 6 * y1, 2 * y2, 6 * y1, 6 * y1, 6 * y1, 0};
    for (int k = 0; k < 7; ++k)
      expect_ulp("scatter/gather grad " + std::to_string(k), g[(size_t)k],
                 want[k], 2);
    check_fd("scatter/gather", *r, p);
  }
}

// ---------------------------------------------------------------------------
// 8. Kernel scratch and pullback inside a For loop.

struct ScratchLog {
  std::vector<const double*> fwd, bwd;
  bool aligned = true, consistent = true;
} g_scratch;

void scratch_forward(KernelCtx& c) {
  const double x = c.in[0].data[0];
  c.out.data[0] = 1.5 * x * x;
  c.scratch[0] = 3.0 * x;
  c.scratch[1] = x;
  g_scratch.fwd.push_back(c.scratch);
  g_scratch.aligned &= reinterpret_cast<uintptr_t>(c.scratch) %
                           (kScratchAlignment * sizeof(double)) ==
                       0;
}
void scratch_backward(KernelCtx& c) {
  g_scratch.bwd.push_back(c.scratch);
  g_scratch.aligned &= reinterpret_cast<uintptr_t>(c.scratch) %
                           (kScratchAlignment * sizeof(double)) ==
                       0;
  // The saved input of this trip matches the trip's scratch.
  g_scratch.consistent &= c.in[0].data[0] == c.scratch[1];
  if (c.in_adj[0].data) c.in_adj[0].data[0] += c.out_adj * c.scratch[0];
}
BackwardPrimalReads scratch_reads(uint8_t, uint8_t, int) {
  return BackwardPrimalReads{1, 0};
}

void test_kernel_scratch_in_loop() {
  auto M = make([](Builder& b) {
    KernelSite s = site_of(scratch_forward, scratch_backward, 1);
    s.scratch_len = 3;
    s.primal_reads = scratch_reads;
    const uint32_t site = b.add_site(s);
    const ValueId th = b.param(Type::scalar());
    const auto acc = b.for_loop(
        b.constant_i32(0), b.constant_i32(4), {b.constant(0.0)},
        [&](ValueId i, const std::vector<ValueId>& c) {
          const ValueId x =
              b.binary(BinaryOp::Mul, th,
                       b.binary(BinaryOp::Add, b.cast(CastOp::ToF64, i),
                                b.constant(1.0)));
          const ValueId t = b.call_kernel(site, {x}, {Type::scalar()})[0];
          return std::vector<ValueId>{b.binary(BinaryOp::Add, c[0], t)};
        });
    b.target_add(acc[0]);
  });
  auto r = runner(*M);
  // Keep the tape from moving, so pointers compare exactly.
  r->frame().tape.reserve_f64(4096);
  g_scratch = ScratchLog{};
  const double th = 0.8;
  double lp = 0;
  const std::vector<double> g = gradient(*r, {th}, &lp);
  double want_lp = 0, want_g = 0;
  for (int i = 1; i <= 5; ++i) {
    want_lp += 1.5 * (th * i) * (th * i);
    want_g += 3.0 * (th * i) * i;
  }
  expect_ulp("scratch loop lp", lp, want_lp, 4);
  expect_ulp("scratch loop gradient", g[0], want_g, 4);
  expect_true("scratch aligned", g_scratch.aligned);
  expect_true("per-trip primal reads", g_scratch.consistent);
  bool same = g_scratch.fwd.size() == 5 && g_scratch.bwd.size() == 5;
  for (size_t k = 0; same && k < 5; ++k)
    same = g_scratch.fwd[k] == g_scratch.bwd[4 - k];
  expect_true("backward gets each trip's scratch pointer", same);
  check_fd("scratch loop", *r, {th});
}

// ---------------------------------------------------------------------------
// 9. LogProb, LogProbDouble and WriteArray reach kernels distinctly.

struct ModeSeen {
  bool values_only = false, no_reverse = false;
  const void* rng = nullptr;
} g_mode;

void mode_forward(KernelCtx& c) {
  g_mode.values_only = c.eval_state->values_only;
  g_mode.no_reverse = c.eval_state->no_reverse;
  g_mode.rng = c.eval_state->wa_rng;
  c.out.data[0] = 2.0 * c.in[0].data[0];
}
void mode_backward(KernelCtx& c) {
  if (c.in_adj[0].data) c.in_adj[0].data[0] += 2.0 * c.out_adj;
}

void test_modes() {
  auto M = std::make_unique<Model>();
  Builder b(M->m);
  const uint32_t site = b.add_site(site_of(mode_forward, mode_backward, 1));
  M->wa = b.begin_function(FunctionRole::WriteArray);
  {
    const ValueId th = b.param(Type::scalar());
    const ValueId k = b.call_kernel(site, {th}, {Type::scalar()})[0];
    b.set_results({th, k, b.binary(BinaryOp::Add, k, b.constant(1.0))});
  }
  M->lp = b.begin_function(FunctionRole::LogProb);
  {
    const ValueId th = b.param(Type::scalar());
    b.target_add(b.call_kernel(site, {th}, {Type::scalar()})[0]);
  }
  M->ad = build_reverse_ad(M->m, M->lp);
  lower_to_core(M->m);
  auto r = runner(*M);
  const double th = 1.25;
  double g = 0;
  r->forward(&th);
  expect_true("LogProb mode", r->frame().mode == 0 && !g_mode.values_only &&
                                  !g_mode.no_reverse);
  r->backward(&g);
  expect_eq("LogProb gradient", g, 2.0);
  const double lp = r->forward_double(&th);
  expect_eq("LogProbDouble value", lp, 2.5);
  expect_true("LogProbDouble mode", r->frame().mode == 1 &&
                                        g_mode.values_only &&
                                        g_mode.no_reverse && !g_mode.rng);
  int token = 0;
  WaRng* rng = reinterpret_cast<WaRng*>(&token);
  double out[3];
  r->write_array(&th, out, rng);
  expect_true("WriteArray mode", r->frame().mode == 2 && g_mode.values_only &&
                                     g_mode.no_reverse && g_mode.rng == &token);
  expect_eq("WriteArray column 0", out[0], 1.25);
  expect_eq("WriteArray column 1", out[1], 2.5);
  expect_eq("WriteArray column 2", out[2], 3.5);
  expect_true("forward_double leaves no reverse",
              throws<std::logic_error>([&] { r->backward(&g); }));
}

// ---------------------------------------------------------------------------
// 10. Nested loops: While inside For, If inside While, and a For whose
// bound the outer loop carries.

void test_nested_loops() {
  auto M = make([](Builder& b) {
    const ValueId th = b.param(Type::scalar());
    const ValueId ph = b.param(Type::scalar());
    const auto outer = b.for_loop(
        b.constant_i32(0), b.constant_i32(2),
        {b.constant(0.25), b.constant_i32(0)},
        [&](ValueId i, const std::vector<ValueId>& c) {
          const ValueId bound = b.binary(
              BinaryOp::Add, b.cast(CastOp::ToF64, i), b.constant(1.0));
          const auto u = b.while_loop(
              {c[0]},
              [&](const std::vector<ValueId>& x) {
                const ValueId u1 = b.binary(
                    BinaryOp::Add,
                    b.binary(BinaryOp::Add, x[0], b.constant(0.4)),
                    b.binary(BinaryOp::Mul, b.constant(0.1),
                             b.unary(UnaryOp::Sin,
                                     b.binary(BinaryOp::Mul, x[0], th))));
                return std::make_pair(b.cmp(CmpOp::Lt, u1, bound),
                                      std::vector<ValueId>{u1});
              },
              [&](const std::vector<ValueId>& y) {
                const ValueId half =
                    b.binary(BinaryOp::Sub, bound, b.constant(0.5));
                return b.if_else(
                    b.cmp(CmpOp::Gt, y[0], half),
                    [&] {
                      return std::vector<ValueId>{
                          b.binary(BinaryOp::Mul, y[0], b.constant(1.01))};
                    },
                    [&] {
                      return std::vector<ValueId>{b.binary(
                          BinaryOp::Add, y[0],
                          b.binary(BinaryOp::Mul, ph, b.constant(0.01)))};
                    });
              });
          // for (j in 0:k) s *= 1 + 0.1 theta, k carried by the outer loop.
          const auto s = b.for_loop(
              b.constant_i32(0), c[1], {u[0]},
              [&](ValueId, const std::vector<ValueId>& sc) {
                return std::vector<ValueId>{b.binary(
                    BinaryOp::Mul, sc[0],
                    b.binary(BinaryOp::Add, b.constant(1.0),
                             b.binary(BinaryOp::Mul, b.constant(0.1), th)))};
              });
          const ValueId s2 =
              b.binary(BinaryOp::Add, s[0], b.binary(BinaryOp::Mul, ph, th));
          return std::vector<ValueId>{
              s2, b.binary(BinaryOp::IAdd, c[1], b.constant_i32(1))};
        });
    b.target_add(b.binary(BinaryOp::Mul, outer[0], outer[0]));
  });
  auto r = runner(*M);
  check_fd("nested loops", *r, {0.7, 0.3}, 1e-6);
  check_fd("nested loops 2", *r, {1.3, -0.2}, 1e-6);
  // The data-dependent inner For pushes its trip count every outer trip.
  r->forward(std::vector<double>{0.7, 0.3}.data());
  expect_true("trip stack used", r->frame().tape.trip_top >= 6);
}

// AdjZero and AdjRead ops of a compensation cell of more than one element
// that run inside a loop of `region`, and the kCompensated ops at any depth.
void count_comp_ops(const Module& m, const Function& f, RegionId region,
                    int depth, int* big_in_loop, int* compensated) {
  for (OpId oi : m.region(region).ops) {
    const ir::Op op = m.op(oi);
    if (op.flags & kCompensated) ++*compensated;
    if (depth > 0 &&
        (op.kind == OpKind::AdjZero || op.kind == OpKind::AdjRead)) {
      const ValueId v = m.in(op, 0);
      const uint32_t cell = f.val_to_adj_cell[v.v];
      if (cell != kNone && m.type(v).size() > 1 &&
          std::find(f.comp_cell.begin(), f.comp_cell.end(), cell) !=
              f.comp_cell.end())
        ++*big_in_loop;
    }
    for (int r = 0; r < op.n_regions; ++r)
      count_comp_ops(
          m, f, op.region_id(r),
          depth + (op.kind == OpKind::For || op.kind == OpKind::While),
          big_in_loop, compensated);
  }
}

// A ragged loop nest (posteriordb's bones_model): per outer trip, one inner
// loop writes a few elements of a large carried array, and a second inner
// loop, whose trip count preparation does not know, reads them back:
//
//   q = zeros(1024); n = 2
//   for (i in 0:3) {
//     for (k in 0:2) q[8i + k] = theta * (k + 1)
//     for (k in 0:n) target += sin(q[8i + k]) * theta
//   }
//
// The reverse of the second loop adds to q's cell. Compensating that fold
// zeroes and flushes a 1024-element compensation cell on every outer trip,
// work that grows with the array instead of the terms. theta's cell has one
// element, so its fold across the nest stays compensated.
void test_ragged_fold_cost() {
  auto M = make([](Builder& b) {
    const ValueId th = b.param(Type::scalar());
    const ValueId q0 = b.constant_vec(std::vector<double>(1024, 0.0));
    b.for_loop(
        b.constant_i32(0), b.constant_i32(3), {q0, b.constant_i32(2)},
        [&](ValueId i, const std::vector<ValueId>& c) {
          const ValueId base = b.binary(BinaryOp::IMul, i, b.constant_i32(8));
          const auto q = b.for_loop(
              b.constant_i32(0), b.constant_i32(2), {c[0]},
              [&](ValueId k, const std::vector<ValueId>& qc) {
                const ValueId w =
                    b.binary(BinaryOp::Mul, th,
                             b.binary(BinaryOp::Add, b.cast(CastOp::ToF64, k),
                                      b.constant(1.0)));
                return std::vector<ValueId>{
                    b.insert(qc[0], {b.binary(BinaryOp::IAdd, base, k)}, w)};
              });
          b.for_loop(b.constant_i32(0), c[1], {},
                     [&](ValueId k, const std::vector<ValueId>&) {
                       const ValueId x =
                           b.extract(q[0], {b.binary(BinaryOp::IAdd, base, k)});
                       b.target_add(b.binary(BinaryOp::Mul,
                                             b.unary(UnaryOp::Sin, x), th));
                       return std::vector<ValueId>{};
                     });
          return std::vector<ValueId>{q[0], c[1]};
        });
  });
  int big_in_loop = 0, compensated = 0;
  const Function& bwd = M->m.functions[M->ad.bwd_fn];
  count_comp_ops(M->m, bwd, bwd.body, 0, &big_in_loop, &compensated);
  expect_true("no large compensation cell zeroed or read inside a loop",
              big_in_loop == 0);
  expect_true("the one-element fold stays compensated", compensated > 0);
  auto r = runner(*M);
  check_fd("ragged fold", *r, {0.7}, 1e-6);
}

// ---------------------------------------------------------------------------
// 12. A While's carried container shares one storage and one adjoint cell
// across its versions (VersionCoalescer), with n_in != n_out and the
// forwarded values in another order than the before region's arguments.
//
//   v = th0 * [0.5, 1, 1.5, 2]; k = 0
//   while (k < trips) {                     // before: e = th1 * v[k]
//     v[k] = sin(v[k]) * th1 + e; k += 1    // after
//   }
//   target += sum(v) + e, or sum(v .* v) + e with `square`
//
// `insert_before` does the Insert in the before region instead (on the
// trips that continue); `init_read_after` reads the initial vector after
// the loop, which must keep it out of the loop's storage; `in_for` runs the
// While twice inside a For that carries v. With `square` the reverse sweep
// reads the result's value, which keeps the result out of the class.

uint32_t storage_root_of(const Module& m, uint32_t v) {
  while (v < m.storage_of.size() && m.storage_of[v] != v) v = m.storage_of[v];
  return v;
}

struct WhileVecShape {
  bool insert_before = false;
  bool init_read_after = false;
  bool in_for = false;
  bool square = false;
};

double while_vec_reference(const std::vector<double>& th, int trips,
                           const WhileVecShape& sh) {
  double v[4] = {0.5 * th[0], 1.0 * th[0], 1.5 * th[0], 2.0 * th[0]};
  const double v0[4] = {v[0], v[1], v[2], v[3]};
  double e = 0;
  for (int outer = 0; outer < (sh.in_for ? 2 : 1); ++outer) {
    int k = 0;
    for (;;) {
      e = th[1] * v[k];
      const bool go = k < trips;
      if (sh.insert_before && go) v[k] = std::sin(v[k]) * th[1] + e;
      if (!go) break;
      if (!sh.insert_before) v[k] = std::sin(v[k]) * th[1] + e;
      ++k;
    }
  }
  double lp = 0;
  for (double x : v) lp += sh.square ? x * x : x;
  lp += e;
  if (sh.init_read_after) {
    double s0 = 0;
    for (double x : v0) s0 += x;
    lp += s0 * 0.25;
  }
  return lp;
}

struct WhileVecIds {
  ValueId init, bvec, avec, yvec, out;
};

std::unique_ptr<Model> while_vec_model(int trips, const WhileVecShape& sh,
                                       WhileVecIds* ids, int pad = 0) {
  return make(
      [&](Builder& b) {
        const ValueId th0 = b.param(Type::scalar());
        const ValueId th1 = b.param(Type::scalar());
        const Type vec4 = Type::vec(4);
        const ValueId v0 = b.binary(BinaryOp::Mul, b.broadcast(th0, vec4),
                                    b.constant_vec({0.5, 1.0, 1.5, 2.0}));
        ids->init = v0;
        const ValueId n = b.constant_i32(trips);
        const auto run_while = [&](ValueId v_in) {
          return b.while_loop(
              {b.constant_i32(0), v_in},
              [&](const std::vector<ValueId>& x) {
                ids->bvec = x[1];
                const ValueId e =
                    b.binary(BinaryOp::Mul, th1, b.extract(x[1], {x[0]}));
                const ValueId go = b.cmp(CmpOp::Lt, x[0], n);
                ValueId v = x[1];
                if (sh.insert_before) {
                  const auto r = b.if_else(
                      go,
                      [&] {
                        const ValueId val = b.binary(
                            BinaryOp::Add,
                            b.binary(
                                BinaryOp::Mul,
                                b.unary(UnaryOp::Sin, b.extract(v, {x[0]})),
                                th1),
                            e);
                        return std::vector<ValueId>{b.insert(v, {x[0]}, val)};
                      },
                      [&] { return std::vector<ValueId>{v}; });
                  v = r[0];
                }
                return std::make_pair(go, std::vector<ValueId>{v, x[0], e});
              },
              [&](const std::vector<ValueId>& y) {
                ids->avec = y[0];
                ValueId v = y[0];
                if (!sh.insert_before) {
                  const ValueId val = b.binary(
                      BinaryOp::Add,
                      b.binary(BinaryOp::Mul,
                               b.unary(UnaryOp::Sin, b.extract(v, {y[1]})),
                               th1),
                      y[2]);
                  v = b.insert(v, {y[1]}, val);
                }
                ids->yvec = v;
                return std::vector<ValueId>{
                    b.binary(BinaryOp::IAdd, y[1], b.constant_i32(1)), v};
              });
        };
        std::vector<ValueId> outs;
        if (sh.in_for) {
          const auto f = b.for_loop(
              b.constant_i32(1), b.constant_i32(2), {v0, b.constant(0.0)},
              [&](ValueId, const std::vector<ValueId>& c) {
                const auto w = run_while(c[0]);
                return std::vector<ValueId>{w[0], w[2]};
              });
          outs = {f[0], ValueId{}, f[1]};
        } else {
          outs = run_while(v0);
        }
        ids->out = outs[0];
        b.target_add(b.reduce(
            ReduceOp::Sum,
            sh.square ? b.binary(BinaryOp::Mul, outs[0], outs[0]) : outs[0]));
        b.target_add(outs[2]);
        if (sh.init_read_after)
          b.target_add(b.binary(BinaryOp::Mul, b.reduce(ReduceOp::Sum, v0),
                                b.constant(0.25)));
      },
      {}, FunctionRole::LogProb, pad);
}

void test_while_version_coalescing() {
  const std::vector<WhileVecShape> shapes = {
      {false, false, false, false}, {true, false, false, false},
      {false, true, false, false},  {false, false, true, false},
      {true, false, true, false},   {false, false, false, true}};
  const std::vector<double> th = {0.7, -0.4};
  for (const WhileVecShape& sh : shapes)
    for (int trips : {0, 1, 3}) {
      const std::string tag =
          std::string("while coalesce") + (sh.insert_before ? " before" : "") +
          (sh.init_read_after ? " init-read" : "") +
          (sh.in_for ? " in-for" : "") + (sh.square ? " square" : "") +
          " trips " + std::to_string(trips);
      WhileVecIds ids;
      auto M = while_vec_model(trips, sh, &ids);
      const Module& m = M->m;
      const uint32_t root = storage_root_of(m, ids.bvec.v);
      expect_true(tag + ": after args share the loop storage",
                  storage_root_of(m, ids.avec.v) == root);
      expect_true(tag + ": after yield shares the loop storage",
                  storage_root_of(m, ids.yvec.v) == root);
      if (!sh.square)
        expect_true(tag + ": result shares the loop storage",
                    storage_root_of(m, ids.out.v) == root);
      if (sh.init_read_after)
        expect_true(tag + ": a live initial value keeps its storage",
                    storage_root_of(m, ids.init.v) != root);
      else if (!sh.in_for && !sh.square)
        expect_true(tag + ": a dead initial value shares the storage",
                    storage_root_of(m, ids.init.v) == root);
      const Function& fwd = m.functions[M->ad.fwd_fn];
      const auto cell = [&](ValueId v) {
        return v.v < fwd.val_to_adj_cell.size() ? fwd.val_to_adj_cell[v.v]
                                                : kNone;
      };
      expect_true(tag + ": one adjoint cell",
                  cell(ids.bvec) != kNone && cell(ids.avec) == cell(ids.bvec) &&
                      cell(ids.yvec) == cell(ids.bvec));

      auto r = runner(*M);
      double lp = 0;
      const std::vector<double> g = gradient(*r, th, &lp);
      expect_ulp(tag + " lp", lp, while_vec_reference(th, trips, sh), 8);
      const std::vector<double> fd = finite_diff(
          [&](const std::vector<double>& p) {
            return while_vec_reference(p, trips, sh);
          },
          th);
      for (size_t k = 0; k < th.size(); ++k)
        expect_close(tag + " fd[" + std::to_string(k) + "]", g[k], fd[k], 1e-6);
      expect_true(tag + " tape consumed", r->frame().tape.trip_top == 0 &&
                                              r->frame().tape.f64_top == 0);
      // Generated code runs the same storage plan to the same bits.
      if (jit_available()) {
        JitPolicy policy;
        policy.mode = JitMode::Force;
        JitEntries e;
        e.fwd = M->ad.fwd_fn;
        e.bwd = M->ad.bwd_fn;
        auto code = JitRunner::compile(M->m, e, policy, "while_coalesce");
        expect_true(tag + " compiles", code && code->compiled());
        if (code && code->compiled()) {
          auto rj = runner(*M);
          rj->set_jit(code);
          double lpj = 0;
          const std::vector<double> gj = gradient(*rj, th, &lpj);
          expect_true(tag + " jit lp", lpj == lp);
          expect_true(tag + " jit gradient", gj == g);
        }
      }
    }
}

// build_reverse_ad zeroes the adjoint cell of a versioned value after the
// op that defines it (release_defs). It held that op by reference while it
// emitted the AdjZero, which can move Module::ops, and then read the op's
// output count from freed memory (AddressSanitizer, MallocScribble). The
// padding moves the growth of Module::ops onto each emission in turn; the
// gradient stays that of the unpadded program.
void test_release_defs_moving_ops() {
  const WhileVecShape sh{false, false, false, false};
  const std::vector<double> th = {0.7, -0.4};
  WhileVecIds ids;
  double want_lp = 0;
  const std::vector<double> want =
      gradient(*runner(*while_vec_model(3, sh, &ids)), th, &want_lp);
  for (int pad = 1; pad <= 256; ++pad) {
    auto M = while_vec_model(3, sh, &ids, pad);
    double lp = 0;
    const std::vector<double> g = gradient(*runner(*M), th, &lp);
    expect_true("pad " + std::to_string(pad) + " lp", lp == want_lp);
    expect_true("pad " + std::to_string(pad) + " gradient", g == want);
  }
}

// ---------------------------------------------------------------------------
// 13. A tail cdf keeps its partials in the forward and scales them by the
// output's adjoint in the backward, wherever that adjoint comes from.
// nb = neg_binomial_2_lcdf(3 | r, eta) with r and eta parameters:
//   direct:  target += nb
//   chain:   target += nb + r
//   loop:    for 3 trips, target += nb (each trip)
//   scaled:  target += 2 * nb
//   twice:   target += nb; target += nb
//   carried: acc = acc + nb over 3 trips; target += acc
//   one:     target += nb * 1

enum class SeedShape { Direct, Chain, Loop, Scaled, Twice, Carried, One };

struct SeedModel {
  std::unique_ptr<Model> M;
  uint32_t site = 0;
};

SeedModel tail_cdf_seed_model(SeedShape shape) {
  SeedModel out;
  out.M = make([&](Builder& b) {
    KernelSite site;
    const bool bound = bind_kernel_site(OP_NEG_BINOMIAL_2_LCDF, 0, {1, 1}, 1,
                                        {3}, nullptr, &site);
    expect_true("neg_binomial_2_lcdf site binds", bound);
    out.site = b.add_site(site);
    const ValueId r = b.param(Type::scalar());
    const ValueId eta = b.param(Type::scalar());
    const auto nb = [&] {
      return b.call_kernel(out.site, {r, eta}, {Type::scalar()})[0];
    };
    switch (shape) {
      case SeedShape::Direct:
        b.target_add(nb());
        break;
      case SeedShape::Chain:
        b.target_add(b.binary(BinaryOp::Add, nb(), r));
        break;
      case SeedShape::Loop:
        b.for_loop(b.constant_i32(1), b.constant_i32(3), {},
                   [&](ValueId, const std::vector<ValueId>&) {
                     b.target_add(nb());
                     return std::vector<ValueId>{};
                   });
        break;
      case SeedShape::Scaled:
        b.target_add(b.binary(BinaryOp::Mul, nb(), b.constant(2.0)));
        break;
      case SeedShape::Twice: {
        const ValueId t = nb();
        b.target_add(t);
        b.target_add(t);
        break;
      }
      case SeedShape::Carried: {
        const auto acc = b.for_loop(
            b.constant_i32(1), b.constant_i32(3), {b.constant(0.0)},
            [&](ValueId, const std::vector<ValueId>& c) {
              return std::vector<ValueId>{b.binary(BinaryOp::Add, c[0], nb())};
            });
        b.target_add(acc[0]);
        break;
      }
      case SeedShape::One:
        b.target_add(b.binary(BinaryOp::Mul, nb(), b.constant(1.0)));
        break;
    }
  });
  return out;
}

double nb_reference(double mu, double phi) {
  // neg_binomial_2_lcdf(3 | mu, phi): log sum_{k=0}^3 pmf(k | mu, phi).
  double sum = 0.0;
  for (int k = 0; k <= 3; ++k) {
    const double lp = std::lgamma(k + phi) - std::lgamma(k + 1.0) -
                      std::lgamma(phi) + k * std::log(mu / (mu + phi)) +
                      phi * std::log(phi / (mu + phi));
    sum += std::exp(lp);
  }
  return std::log(sum);
}

// What a stateful site's make_state last saw.
int g_state_unit_seed = -1;
const void* g_state_udata = nullptr;
KernelState* record_state_shape(const KernelShape& shape) {
  g_state_unit_seed = shape.unit_seed;
  g_state_udata = shape.udata;
  return nullptr;
}

// kernel_shape fills KernelShape's fixed in_len array, so it accepts
// KernelShape::kMaxInputs inputs and rejects one more before it indexes
// the array. It carries the site's udata, and kernel_shape(site) follows
// the site's unit_seed mark unless the caller overrides it.
// test_stanlir_reduction_ops checks call_shape the same way.
void test_kernel_shape_bounds() {
  auto rejects = [](const std::function<void()>& f) {
    try {
      f();
    } catch (const std::invalid_argument&) {
      return true;
    }
    return false;
  };
  const int max = KernelShape::kMaxInputs;
  expect_true("six kernel inputs", max == 6);

  KernelSite site;
  site.opcode = OP_ADD;
  site.n_in = (uint8_t)max;
  for (int k = 0; k < max; ++k) site.in_len[(size_t)k] = 10 + k;
  site.out_len = 3;
  int payload = 7;
  site.udata = std::shared_ptr<const void>(&payload, [](const void*) {});
  const KernelShape full = kernel_shape(site);
  expect_true("kernel_shape keeps six inputs",
              full.n_in == max && full.in_len[max - 1] == 10 + max - 1);
  expect_true("kernel_shape carries udata", full.udata == &payload);
  expect_true("kernel_shape unmarked site", full.unit_seed == 0);
  site.unit_seed = true;
  expect_true("kernel_shape follows the unit-seed mark",
              kernel_shape(site).unit_seed == 1);
  expect_true("kernel_shape override clears the mark",
              kernel_shape(site, false).unit_seed == 0);
  site.unit_seed = false;
  expect_true("kernel_shape override sets the mark",
              kernel_shape(site, true).unit_seed == 1);
  site.n_in = (uint8_t)(max + 1);
  expect_true("kernel_shape rejects seven inputs",
              rejects([&] { kernel_shape(site); }));
  expect_true("kernel_shape(unit_seed) rejects seven inputs",
              rejects([&] { kernel_shape(site, true); }));

  // SiteStorage sizes each stateful site's state from kernel_shape(site).
  Module m;
  site.n_in = (uint8_t)max;
  site.unit_seed = true;
  site.make_state = record_state_shape;
  site.stateful = true;
  m.sites.push_back(site);
  {
    SiteStorage storage(m);
  }
  expect_true("SiteStorage state sees the unit-seed mark",
              g_state_unit_seed == 1);
  expect_true("SiteStorage state sees udata", g_state_udata == &payload);
  m.sites[0].n_in = (uint8_t)(max + 1);
  expect_true("SiteStorage rejects seven inputs",
              rejects([&] { SiteStorage storage(m); }));
}

void test_tail_cdf_seeds() {
  const std::vector<double> x = {0.3, 1.7};
  struct Case {
    SeedShape shape;
    const char* name;
    double nb_terms;  // the nb terms that the target adds
    double r_terms;
  };
  const Case cases[] = {
      {SeedShape::Direct, "direct", 1, 0},
      {SeedShape::Chain, "chain", 1, 1},
      {SeedShape::Loop, "loop", 3, 0},
      {SeedShape::Scaled, "scaled", 2, 0},
      {SeedShape::Twice, "twice", 2, 0},
      {SeedShape::Carried, "carried", 3, 0},
      {SeedShape::One, "one", 1, 0},
  };
  for (const Case& c : cases) {
    const std::string tag = std::string("tail cdf seed ") + c.name;
    SeedModel sm = tail_cdf_seed_model(c.shape);
    for (bool native : {false, true}) {
      if (native && !jit_available()) continue;
      const std::string t = tag + (native ? " jit" : " interp");
      auto r = runner(*sm.M);
      if (native) {
        JitPolicy policy;
        policy.mode = JitMode::Force;
        JitEntries e;
        e.fwd = sm.M->ad.fwd_fn;
        e.bwd = sm.M->ad.bwd_fn;
        auto code = JitRunner::compile(sm.M->m, e, policy, "unit_seed");
        expect_true(t + " compiles", code && code->compiled());
        if (!code || !code->compiled()) continue;
        r->set_jit(code);
      }
      const double lp = r->forward(x.data());
      std::vector<double> g(x.size());
      r->backward(g.data());
      expect_true(t + " tape consumed", r->frame().tape.f64_top == 0 &&
                                            r->frame().tape.trip_top == 0);
      expect_ulp(t + " lp", lp,
                 c.nb_terms * nb_reference(x[0], x[1]) + c.r_terms * x[0], 64);
      const std::vector<double> fd = finite_diff(
          [&](const std::vector<double>& p) {
            return c.nb_terms * nb_reference(p[0], p[1]) + c.r_terms * p[0];
          },
          x);
      for (size_t k = 0; k < x.size(); ++k)
        expect_close(t + " fd[" + std::to_string(k) + "]", g[k], fd[k], 1e-6);
    }
  }
}

// A tail cdf's backward with an infinite or NaN out_adj replays the tape
// with that seed, so that the 0 * inf products give the NaNs that Stan
// Math gives. A finite seed scales the forward's partials instead, which
// rounds within a few ULP of the seeded tape.
void test_tail_cdf_nonfinite_seeds() {
  using stan::math::var;
  using VarV = Eigen::Matrix<var, Eigen::Dynamic, 1>;
  struct Case {
    const char* name;
    uint16_t opcode;
    std::vector<std::vector<double>> in;
    std::vector<int> idata;
  };
  const Case cases[] = {
      {"von_mises_lcdf",
       OP_VON_MISES_LCDF,
       {{0.4, -1.1, 2.0}, {0.3}, {1.6}},
       {}},
      {"neg_binomial_2_lcdf",
       OP_NEG_BINOMIAL_2_LCDF,
       {{2.5, 4.0, 1.5}, {3.2}},
       {1, 4, 2}},
  };
  const double inf = std::numeric_limits<double>::infinity();
  const double seeds[] = {inf, -inf, std::numeric_limits<double>::quiet_NaN(),
                          2.0, -0.5};
  for (const Case& c : cases) {
    const Kernel* kernel = find_kernel(c.opcode);
    expect_true(std::string(c.name) + " kernel", kernel != nullptr);
    if (!kernel) continue;
    const size_t n = c.in.size();
    for (double seed : seeds) {
      char seed_name[32];
      std::snprintf(seed_name, sizeof seed_name, " seed=%g", seed);
      const std::string tag = std::string(c.name) + seed_name;
      // Stan Math's gradient of seed * f, every argument a var.
      std::vector<std::vector<double>> want;
      {
        stan::math::nested_rev_autodiff nested;
        std::vector<VarV> vec(n);
        std::vector<var> sc(n);
        for (size_t k = 0; k < n; ++k) {
          if (c.in[k].size() == 1) {
            sc[k] = c.in[k][0];
          } else {
            vec[k].resize((Eigen::Index)c.in[k].size());
            for (size_t i = 0; i < c.in[k].size(); ++i)
              vec[k]((Eigen::Index)i) = c.in[k][i];
          }
        }
        var out;
        if (c.opcode == OP_VON_MISES_LCDF) {
          out = stan::math::von_mises_lcdf(vec[0], sc[1], sc[2]);
        } else {
          const std::vector<int> y = c.idata;
          out = stan::math::neg_binomial_2_lcdf(y, vec[0], sc[1]);
        }
        var seeded = out * seed;
        stan::math::grad(seeded.vi_);
        for (size_t k = 0; k < n; ++k) {
          std::vector<double> a(c.in[k].size());
          for (size_t i = 0; i < a.size(); ++i)
            a[i] = c.in[k].size() == 1 ? sc[k].adj()
                                       : vec[k]((Eigen::Index)i).adj();
          want.push_back(a);
        }
      }
      std::vector<std::vector<double>> in = c.in, adj;
      for (const auto& v : c.in) adj.emplace_back(v.size(), 0.0);
      KernelShape shape;
      shape.opcode = c.opcode;
      shape.n_in = (int)n;
      for (size_t k = 0; k < n; ++k) shape.in_len[k] = (int64_t)in[k].size();
      shape.out_len = 1;
      std::vector<double> scratch(
          (size_t)std::max<int64_t>(kernel->scratch_size(shape), 1));
      EvalState state;
      double value = 0.0;
      KernelCtx ctx;
      ctx.n_in = (int)n;
      for (size_t k = 0; k < n; ++k) {
        ctx.in[k] = Desc{in[k].data(), (int64_t)in[k].size()};
        ctx.in_adj[k] = Desc{adj[k].data(), (int64_t)in[k].size()};
      }
      ctx.out = Desc{&value, 1};
      ctx.scratch = scratch.data();
      ctx.idata = c.idata.empty() ? nullptr : c.idata.data();
      ctx.n_idata = (int64_t)c.idata.size();
      ctx.eval_state = &state;
      kernel->forward(ctx);
      ctx.out_adj = seed;
      kernel->backward(ctx);
      for (size_t k = 0; k < n; ++k)
        for (size_t i = 0; i < adj[k].size(); ++i) {
          const std::string what = tag + " adj[" + std::to_string(k) + "][" +
                                   std::to_string(i) + "]";
          if (std::isfinite(seed))
            expect_close(what, adj[k][i], want[k][i], 1e-12);
          else
            expect_true(what + " matches the seeded tape",
                        same_bits(adj[k][i], want[k][i]) ||
                            both_nan(adj[k][i], want[k][i]));
        }
    }
  }
}

// ---------------------------------------------------------------------------
// 10b. The summed density pullback runs inline, without a kernel call.

int count_call(const Module& m, RegionId region, KernelCall sub) {
  int n = 0;
  for (OpId oi : m.region(region).ops) {
    const ir::Op op = m.op(oi);
    if (op.kind == OpKind::CallKernel && op.sub == (uint16_t)sub) ++n;
    for (int r = 0; r < op.n_regions; ++r)
      n += count_call(m, op.region_id(r), sub);
  }
  return n;
}

// gamma_lcdf(y | alpha, beta), a Stan Math kernel whose pullback
// is a density's (density_bwd): ins = {y, alpha, beta}, which the bits of
// `active` and `adjoint_mask` name.
ValueId cdf_site(Builder& b, const std::vector<ValueId>& ins, uint8_t active,
                 uint8_t adjoint_mask = 0) {
  std::vector<int64_t> lens;
  for (ValueId v : ins) lens.push_back(b.module().type(v).size());
  KernelSite s;
  if (!bind_kernel_site(OP_GAMMA_LCDF, DensityMode{active, false, false}.byte(),
                        lens, 1, {}, nullptr, &s))
    throw std::logic_error("no gamma_lcdf kernel");
  s.adjoint_mask = adjoint_mask ? adjoint_mask : active;
  return b.call_kernel(b.add_site(std::move(s)), ins, {Type::scalar()})[0];
}

void test_density_pullback_inline() {
  using stan::math::var;
  const std::vector<double> yv = {0.3, 1.1, 2.0};
  const std::vector<double> x = {0.9, -0.4, 1.3, 0.4};  // th[3], ls
  // The log density and its gradient from Stan Math, each term with the
  // activity that its variant gives. The fourth term's sigma is a parameter
  // that its variant marks inactive: the term adds no partial for it.
  double want_lp = 0;
  std::vector<double> want_g(4, 0.0);
  {
    stan::math::nested_rev_autodiff nested;
    Eigen::Matrix<var, -1, 1> th(3);
    for (int i = 0; i < 3; ++i) th(i) = x[(size_t)i];
    const Eigen::Matrix<var, -1, 1> a = stan::math::exp(th);
    const var ls = x[3];
    const var sig = stan::math::exp(ls);
    const Eigen::Map<const Eigen::VectorXd> y(yv.data(), 3);
    const var lp = stan::math::gamma_lcdf(y, a, sig) +
                   stan::math::gamma_lcdf(a, sig, 1.5) +
                   stan::math::gamma_lcdf(sig, sig, sig) +
                   stan::math::gamma_lcdf(y, a, sig.val());
    stan::math::grad(lp.vi_);
    want_lp = lp.val();
    for (int i = 0; i < 3; ++i) want_g[(size_t)i] = th(i).adj();
    want_g[3] = ls.adj();
  }

  std::vector<double> g_first;
  for (bool multi : {false, true}) {
    AdOptions opt;
    opt.multi_sweep = multi;
    auto M = make(
        [&](Builder& b) {
          const ValueId th = b.param(Type::vec(3));
          const ValueId ls = b.param(Type::scalar());
          const ValueId y = b.constant_vec(yv);
          const ValueId a = b.unary(UnaryOp::Exp, th);
          const ValueId sig = b.unary(UnaryOp::Exp, ls);
          // Data outcome, vector shape, scalar rate.
          b.target_add(cdf_site(b, {y, a, sig}, 0x6));
          // A scalar shape broadcast over a vector outcome.
          b.target_add(cdf_site(b, {a, sig, b.constant(1.5)}, 0x3));
          // One cell behind all three inputs.
          b.target_add(cdf_site(b, {sig, sig, sig}, 0x7));
          // An input that the variant marks inactive, though the adjoint
          // mask lets every input through.
          b.target_add(cdf_site(b, {y, a, sig}, 0x2, 0x7));
        },
        opt);
    const std::string tag = multi ? "multi-sweep" : "single sweep";
    const RegionId body = M->m.functions[M->ad.bwd_fn].body;
    const KernelCall want = multi ? KernelCall::DensityBackwardRead
                                  : KernelCall::DensityBackwardPop;
    expect_eq(tag + " inline pullbacks", (double)count_call(M->m, body, want),
              4.0);
    expect_eq(tag + " no backward kernel calls",
              (double)(count_call(M->m, body, KernelCall::BackwardPop) +
                       count_call(M->m, body, KernelCall::BackwardRead)),
              0.0);
    // The interpreter, then the JIT, which must run each pullback natively.
    for (const bool native : {false, true}) {
      if (native && !jit_available()) continue;
      const std::string t = tag + (native ? " jit" : " interp");
      auto r = runner(*M);
      if (native) {
        JitPolicy policy;
        policy.mode = JitMode::Force;
        policy.stats = true;
        std::string diag;
        set_diagnostic_sink(
            [&](const char* text, std::size_t len) { diag.append(text, len); });
        struct Unset {
          ~Unset() { set_diagnostic_sink(nullptr); }
        } unset;
        JitEntries e;
        e.fwd = M->ad.fwd_fn;
        e.bwd = M->ad.bwd_fn;
        auto code = JitRunner::compile(M->m, e, policy, "density_pullback");
        expect_true(t + " compiles", code && code->compiled());
        if (!code || !code->compiled()) continue;
        expect_true(t + " runs the pullbacks natively (" + diag + ")",
                    diag.find("cppjit") != std::string::npos &&
                        diag.find("CallKernel") == std::string::npos);
        r->set_jit(code);
      }
      double lp = 0;
      const std::vector<double> g = gradient(*r, x, &lp);
      // A multi-sweep backward reads the tape and leaves it for the next
      // sweep.
      expect_true(t + " tape", (r->frame().tape.f64_top == 0) != multi);
      expect_ulp(t + " lp", lp, want_lp, 64);
      for (size_t k = 0; k < x.size(); ++k)
        expect_close(t + " g[" + std::to_string(k) + "]", g[k], want_g[k],
                     1e-9);
      // Both sweeps and both engines add the same products in the same
      // order.
      if (g_first.empty())
        g_first = g;
      else
        expect_true(t + " same bits", g == g_first);
    }
  }
}

// The JIT adds a long density pullback two lanes at a time: the gradient
// must keep the interpreter's bits, for odd lengths too.
void test_density_pullback_long() {
  for (int n : {17, 37}) {
    std::vector<double> yv, x;
    for (int i = 0; i < n; ++i) yv.push_back(std::exp(std::sin(0.7 * i)));
    for (int i = 0; i < n; ++i) x.push_back(std::cos(0.3 * i) - 0.2);
    x.push_back(0.35);  // log sigma
    for (int i = 0; i < n; ++i) x.push_back(0.5 * std::sin(0.2 * i));
    x.push_back(-0.25);  // a second log sigma
    for (bool multi : {false, true}) {
      AdOptions opt;
      opt.multi_sweep = multi;
      int overwrites = 0;
      auto M = make(
          [&](Builder& b) {
            const ValueId th = b.param(Type::vec(n));
            const ValueId ls = b.param(Type::scalar());
            const ValueId th2 = b.param(Type::vec(n));
            const ValueId ls2 = b.param(Type::scalar());
            const ValueId y = b.constant_vec(yv);
            const ValueId a = b.unary(UnaryOp::Exp, th);
            const ValueId sig = b.unary(UnaryOp::Exp, ls);
            b.target_add(cdf_site(b, {y, a, sig}, 0x6));
            b.target_add(cdf_site(b, {a, y, sig}, 0x5));
            // Inputs that no other op reads and that are not parameters:
            // the pullback, the first write to their cells, overwrites
            // them.
            b.target_add(
                cdf_site(b,
                         {y, b.unary(UnaryOp::Exp, b.unary(UnaryOp::Sin, th2)),
                          b.unary(UnaryOp::Exp, ls2)},
                         0x6));
          },
          opt);
      for (OpId oi : M->m.region(M->m.functions[M->ad.bwd_fn].body).ops) {
        const ir::Op o = M->m.op(oi);
        overwrites +=
            o.kind == OpKind::CallKernel && (o.flags & kAdjOverwrite) != 0;
      }
      // A multi-sweep backward keeps every adjoint zeroed on entry, so only
      // the single sweep overwrites.
      expect_true("density_pullback_long an overwriting pullback",
                  (overwrites >= 1) != multi);
      const std::string tag =
          "n=" + std::to_string(n) + (multi ? " multi-sweep" : " single sweep");
      auto r = runner(*M);
      double lp_interp = 0;
      const std::vector<double> g_interp = gradient(*r, x, &lp_interp);
      check_fd("density pullback " + tag, *r, x);
      if (!jit_available()) continue;
      {
        const std::string t = tag + " jit";
        JitPolicy policy;
        policy.mode = JitMode::Force;
        JitEntries e;
        e.fwd = M->ad.fwd_fn;
        e.bwd = M->ad.bwd_fn;
        auto code =
            JitRunner::compile(M->m, e, policy, "density_pullback_long");
        expect_true(t + " compiles", code && code->compiled());
        if (!code || !code->compiled()) continue;
        auto rj = runner(*M);
        rj->set_jit(code);
        // A first gradient at another point leaves values in the cells that
        // the pullback overwrites, so adding to them changes the bits.
        std::vector<double> x0 = x;
        for (double& v : x0) v = 0.5 * v + 0.125;
        (void)gradient(*rj, x0, nullptr);
        double lp_jit = 0;
        const std::vector<double> g_jit = gradient(*rj, x, &lp_jit);
        expect_true(t + " lp same bits", same_bits(lp_jit, lp_interp));
        bool same = g_jit.size() == g_interp.size();
        for (size_t k = 0; same && k < g_jit.size(); ++k)
          same = same_bits(g_jit[k], g_interp[k]);
        expect_true(t + " gradient same bits", same);
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 11. Integer division and modulus never trap.

void test_int_guards() {
  auto M = make([](Builder& b) {
    const ValueId th = b.param(Type::scalar());
    const ValueId a = b.cast(CastOp::ToI32, b.data(Type::scalar(), 0));
    const ValueId d = b.cast(CastOp::ToI32, b.data(Type::scalar(), 1));
    const ValueId q = b.binary(BinaryOp::IDiv, a, d);
    const ValueId rem = b.binary(BinaryOp::IMod, a, d);
    b.target_add(b.binary(BinaryOp::Add, th, b.cast(CastOp::ToF64, q)));
    b.target_add(b.cast(CastOp::ToF64, rem));
  });
  auto r = runner(*M);
  const double th = 0.5;
  std::vector<double> data = {7, 2};
  r->set_data(data.data());
  expect_eq("7 / 2 + 7 % 2", r->forward_double(&th), 0.5 + 3 + 1);
  data = {-7, 2};
  expect_eq("-7 / 2 + -7 % 2", r->forward_double(&th), 0.5 - 3 - 1);
  data = {7, 0};
  expect_true("division by zero",
              throws<std::domain_error>([&] { r->forward_double(&th); }));
  data = {(double)INT_MIN, -1};
  expect_eq("INT_MIN / -1 wraps", r->forward_double(&th),
            0.5 + (double)INT_MIN + 0);
  {
    auto Mabs = make([](Builder& b) {
      const ValueId th = b.param(Type::scalar());
      const ValueId a = b.cast(CastOp::ToI32, b.data(Type::scalar(), 0));
      const ValueId ab = b.unary(UnaryOp::IAbs, a);
      b.target_add(b.binary(BinaryOp::Add, th, b.cast(CastOp::ToF64, ab)));
    });
    auto rabs = runner(*Mabs);
    double d_in = (double)INT_MIN;
    rabs->set_data(&d_in);
    expect_eq("IAbs(INT_MIN) wraps", rabs->forward_double(&th),
              0.5 + (double)INT_MIN);
    d_in = -7.0;
    expect_eq("IAbs(-7)", rabs->forward_double(&th), 0.5 + 7.0);
    d_in = 0.0;
    expect_eq("IAbs(0)", rabs->forward_double(&th), 0.5);
    d_in = 7.0;
    expect_eq("IAbs(7)", rabs->forward_double(&th), 0.5 + 7.0);
  }
  data = {std::numeric_limits<double>::quiet_NaN(), 1};
  expect_true("NaN to int",
              throws<std::domain_error>([&] { r->forward_double(&th); }));
  data = {3e9, 1};
  expect_true("out of int range",
              throws<std::domain_error>([&] { r->forward_double(&th); }));
}

// The runner fills the slots of a Const and of an Arg of the module's own
// data once, and the interpreter skips their ops; other data that
// set_data binds is copied on every run, even when it changes in place,
// and the module's data is filled again when it comes back.
void test_filled_values() {
  auto M = make([](Builder& b) {
    const ValueId th = b.param(Type::scalar());
    const ValueId x = b.data(Type::vec(3), 0);
    const ValueId p = b.binary(BinaryOp::Mul, x, b.constant_vec({1, 2, 4}));
    b.target_add(b.binary(BinaryOp::Mul, th, b.reduce(ReduceOp::Sum, p)));
  });
  M->m.data_pool = {1, 10, 100};
  auto r = runner(*M);
  const double th = 1.0;
  expect_eq("module data", r->forward_double(&th), 421.0);
  expect_eq("module data again", r->forward_double(&th), 421.0);
  double lp = 0.0;
  const std::vector<double> g = gradient(*r, {th}, &lp);
  expect_eq("gradient lp", lp, 421.0);
  expect_eq("gradient", g[0], 421.0);
  std::vector<double> other = {2, 0, 0};
  r->set_data(other.data());
  expect_eq("other data", r->forward_double(&th), 2.0);
  other[0] = 3;
  expect_eq("other data changed in place", r->forward_double(&th), 3.0);
  r->set_data(M->m.data_pool.data());
  expect_eq("module data bound again", r->forward_double(&th), 421.0);
}

// ---------------------------------------------------------------------------
// 12. Cleanup passes.

void test_cleanup_passes() {
  Module m;
  Builder b(m);
  const uint32_t fn = b.begin_function(FunctionRole::LogProb);
  const ValueId th = b.param(Type::scalar());
  const ValueId v = b.param(Type::vec(3));
  b.unary(UnaryOp::Exp, th);                     // dead and pure
  b.binary(BinaryOp::Mul, th, b.constant(0.0));  // dead x*0
  b.extract(v, {b.constant_i32(1)});             // dead, may throw
  const ValueId c = b.copy(th);
  const ValueId y = b.binary(BinaryOp::Sub, c, c);  // x - x stays
  b.print("theta = ", {c});
  b.target_add(b.binary(BinaryOp::Add, y, b.unary(UnaryOp::Log, c)));
  const RegionId body = m.functions[fn].body;
  run_cleanup_passes(m, fn);
  expect_true("dead pure exp removed", count_kind(m, body, OpKind::Unary) == 1);
  expect_true("dead x * 0 removed, live x - x kept",
              count_kind(m, body, OpKind::Binary) == 2);
  expect_true("may-throw extract kept",
              count_kind(m, body, OpKind::Extract) == 1);
  expect_true("print kept", count_kind(m, body, OpKind::Print) == 1);
  expect_true("copy propagated", count_kind(m, body, OpKind::Copy) == 0);
  bool sub_kept = false;
  for (OpId oi : m.region(body).ops) {
    const ir::Op op = m.op(oi);
    if (op.kind == OpKind::Binary && op.sub == (uint16_t)BinaryOp::Sub)
      sub_kept = m.in(op, 0) == th && m.in(op, 1) == th;
  }
  expect_true("x - x not folded", sub_kept);
  const AdResult ad = build_reverse_ad(m, fn);
  lower_to_core(m);
  InterpRunner r(m, ad, fn);
  std::string printed;
  r.set_print_sink(&printed);
  const double p[4] = {2.0, 1, 2, 3};
  double g[4];
  r.forward(p);
  r.backward(g);
  expect_eq("cleanup gradient", g[0], 0.5);
  expect_true("printed", printed == "theta = 2\n");
}

void test_scalar_exp_log1p_jit_parity() {
  if (!jit_available()) return;
  constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
  constexpr double kInf = std::numeric_limits<double>::infinity();
  constexpr double kMax = std::numeric_limits<double>::max();
  constexpr double kMin = std::numeric_limits<double>::min();
  constexpr double kDen = std::numeric_limits<double>::denorm_min();

  auto check_op = [&](const char* label, UnaryOp u, uint32_t aux,
                      const std::vector<double>& xs) {
    Module m;
    Builder b(m);
    const uint32_t fn_idx = b.begin_function(FunctionRole::LogProb);
    const ValueId x = b.param(Type::scalar());
    const ValueId y =
        b.emit1(OpKind::Unary, (uint16_t)u, {x}, Type::scalar(), aux);
    b.set_results({y});
    b.target_add(y);
    layout_values(m);

    JitPolicy pol;
    pol.mode = JitMode::Force;
    JitEntries e;
    e.fwd = fn_idx;
    auto code = JitRunner::compile(m, e, pol, label);
    expect_true(std::string(label) + " JIT compiles", code && code->compiled());
    if (!code || !code->compiled()) return;

    const size_t y_off = (size_t)m.val_offset[y.v];
    int bad = 0;
    for (double xv : xs) {
      std::vector<double> vi((size_t)m.n_vals, 0.0), vj;
      vi[(size_t)m.val_offset[x.v]] = xv;
      vj = vi;
      IrFrame fi, fj;
      fi.vals = vi.data();
      fi.n_vals = m.n_vals;
      fi.pool = m.pool.data();
      fj.vals = vj.data();
      fj.n_vals = m.n_vals;
      fj.pool = m.pool.data();
      const int32_t rci = interpret(m, fn_idx, fi);
      const int32_t rcj = code->run(m, fn_idx, fj);
      if (rci != rcj) {
        ++bad;
        continue;
      }
      const double yi = vi[y_off], yj = vj[y_off];
      if (rci == 0 && ((!same_bits(fi.lp, fj.lp) && !both_nan(fi.lp, fj.lp)) ||
                       (!same_bits(yi, yj) && !both_nan(yi, yj)))) {
        if (bad < 5)
          std::printf("MISMATCH %s x=%a interp=%a/%a jit=%a/%a\n", label, xv,
                      fi.lp, yi, fj.lp, yj);
        ++bad;
      }
      if (rci == 0 && (u == UnaryOp::Log1p || u == UnaryOp::Expm1) &&
          same_bits(xv, -0.0) && !same_bits(yj, -0.0)) {
        if (bad < 5)
          std::printf("SIGNBIT MISMATCH %s x=-0.0 jit=%a\n", label, yj);
        ++bad;
      }
    }
    expect_eq(std::string(label) + " interp==JIT bits", (double)bad, 0.0);
  };

  std::vector<double> exp_xs = {kNaN,
                                kInf,
                                -kInf,
                                0.0,
                                -0.0,
                                -700.0,
                                700.0,
                                std::nextafter(-700.0, -kInf),
                                std::nextafter(700.0, kInf),
                                -708.0,
                                708.0,
                                -745.0,
                                745.0,
                                kMin,
                                -kMin,
                                kDen,
                                -kDen,
                                1e-16,
                                -1e-16,
                                -0.5,
                                0.5,
                                1.0,
                                -1.0,
                                kMax,
                                -kMax};
  std::vector<double> log1p_xs = {
      kNaN,
      kInf,
      -kInf,
      0.0,
      -0.0,
      -1.0,
      std::nextafter(-1.0, -kInf),
      std::nextafter(-1.0, kInf),
      -1.5,
      -0.5,
      block_math::kLog1pTinyMax,
      -block_math::kLog1pTinyMax,
      std::nextafter(block_math::kLog1pTinyMax, -kInf),
      std::nextafter(-block_math::kLog1pTinyMax, kInf),
      0.5,
      1.0,
      std::nextafter(1.0, -kInf),
      std::nextafter(1.0, kInf),
      kMin,
      -kMin,
      kDen,
      -kDen,
      1e-16,
      -1e-16,
      0x1.0p-54,
      -0x1.0p-54,
      0x1.0p53,
      1e100,
      kMax};
  std::vector<double> log1m_xs = {kNaN,
                                  kInf,
                                  -kInf,
                                  0.0,
                                  -0.0,
                                  1.0,
                                  std::nextafter(1.0, -kInf),
                                  std::nextafter(1.0, kInf),
                                  1.5,
                                  0.5,
                                  -block_math::kLog1pTinyMax,
                                  block_math::kLog1pTinyMax,
                                  -0.5,
                                  -1.0,
                                  std::nextafter(-1.0, -kInf),
                                  std::nextafter(-1.0, kInf),
                                  kMin,
                                  -kMin,
                                  kDen,
                                  -kDen,
                                  1e-16,
                                  -1e-16,
                                  -0x1.0p53,
                                  -1e100,
                                  -kMax};

  uint64_t state = 0x123456789abcdef0ull;
  const auto uniform = [&] {
    state = state * 6364136223846793005ull + 1442695040888963407ull;
    return (double)(state >> 11) * 0x1.0p-53;
  };
  for (int i = 0; i < 200000; ++i) {
    const double u = uniform();
    exp_xs.push_back(1454.0 * u - 745.0);
    double lx;
    switch (i & 3) {
      case 0:
        lx = -1.0 + std::exp2(53.0 * u - 53.0);
        break;
      case 1:
        lx = (uniform() < 0.5 ? -1.0 : 1.0) * std::exp2(60.0 * u - 60.0);
        break;
      case 2:
        lx = 3.0 * u - 1.0;
        break;
      default:
        lx = std::exp2(1000.0 * u);
        break;
    }
    log1p_xs.push_back(lx);
    log1m_xs.push_back(-lx);
  }

  check_op("scalar_exp_parity", UnaryOp::Exp, 0, exp_xs);
  check_op("scalar_log1p_unchecked_parity", UnaryOp::Log1p, 0, log1p_xs);
  check_op("scalar_log1p_checked_parity", UnaryOp::Log1p, kLog1pChecked,
           log1p_xs);
  check_op("scalar_log1m_parity", UnaryOp::Log1m, 0, log1m_xs);

  std::vector<double> log_xs = {
      kNaN,
      kInf,
      -kInf,
      0.0,
      -0.0,
      -1.0,
      -1e-100,
      kDen,
      std::nextafter(kMin, 0.0),
      kMin,
      std::nextafter(kMin, 1.0),
      0.5,
      std::nextafter(0.5, 0.0),
      std::nextafter(0.5, 1.0),
      1.0 - block_math::kLog1pTinyMax,
      std::nextafter(1.0 - block_math::kLog1pTinyMax, 0.0),
      std::nextafter(1.0 - block_math::kLog1pTinyMax, 1.0),
      std::nextafter(1.0, 0.0),
      1.0,
      std::nextafter(1.0, 2.0),
      1.0 + block_math::kLog1pTinyMax,
      std::nextafter(1.0 + block_math::kLog1pTinyMax, 0.0),
      std::nextafter(1.0 + block_math::kLog1pTinyMax, 2.0),
      2.0,
      1e100,
      kMax};
  std::vector<double> expm1_xs = {
      kNaN,
      kInf,
      -kInf,
      0.0,
      -0.0,
      kDen,
      -kDen,
      0x1.0p-54,
      -0x1.0p-54,
      0x1.0p-53,
      -0x1.0p-53,
      block_math::kExpm1TinyMax,
      -block_math::kExpm1TinyMax,
      std::nextafter(block_math::kExpm1TinyMax, 0.0),
      std::nextafter(block_math::kExpm1TinyMax, 1.0),
      std::nextafter(-block_math::kExpm1TinyMax, 0.0),
      std::nextafter(-block_math::kExpm1TinyMax, -1.0),
      -0.5,
      0.5,
      -1.0,
      1.0,
      -37.0,
      -37.43,
      -38.0,
      -40.0,
      -700.0,
      700.0,
      std::nextafter(-700.0, -kInf),
      std::nextafter(700.0, kInf),
      -709.0,
      709.0,
      kMax,
      -kMax};
  for (int i = 0; i < 200000; ++i) {
    const double u = uniform();
    double lx;
    switch (i & 3) {
      case 0:
        lx = 0.5 + 1.5 * u;
        break;
      case 1:
        lx = 1.0 + (uniform() < 0.5 ? -1.0 : 1.0) * std::exp2(52.0 * u - 52.0);
        break;
      case 2:
        lx = std::exp2(2044.0 * u - 1021.0);
        break;
      default:
        lx = 0.9 + 0.2 * u;
        break;
    }
    log_xs.push_back(lx);
    expm1_xs.push_back((i & 1) ? 1400.0 * u - 700.0
                               : (uniform() < 0.5 ? -1.0 : 1.0) *
                                     std::exp2(60.0 * u - 60.0));
  }
  check_op("scalar_log_parity", UnaryOp::Log, 0, log_xs);
  check_op("scalar_expm1_parity", UnaryOp::Expm1, 0, expm1_xs);

  const std::vector<double> pow_xs = {
      kNaN,  kInf,     -kInf,     0.0,     -0.0,    1.0,      -1.0,
      2.0,   -2.0,     0.5,       -0.5,    kDen,    -kDen,    kMin,
      -kMin, kMax,     -kMax,     1e155,   -1e155,  1e-155,   -1e-155,
      1e200, -1e200,   1e-200,    -1e-200, 3.14159, -3.14159, 0.37,
      -0.37, 1.5e-154, -1.5e-154, 1.3e154, -1.3e154};
  const double pow_exps[] = {0.0, -0.0, 1.0,  2.0, -1.0, -2.0, 3.0,  -3.0,
                             4.0, 0.5,  -0.5, 1.5, 1.3,  kNaN, kInf, -kInf};
  for (double ev : pow_exps) {
    for (int mode = 0; mode < 2; ++mode) {
      Module m;
      Builder b(m);
      const uint32_t fn_idx = b.begin_function(FunctionRole::LogProb);
      const ValueId x = b.param(Type::scalar());
      const ValueId e_val =
          mode == 0 ? b.constant(ev) : b.param(Type::scalar());
      const ValueId y = b.emit1(OpKind::Binary, (uint16_t)BinaryOp::Pow,
                                {x, e_val}, Type::scalar());
      b.set_results({y});
      b.target_add(y);
      layout_values(m);

      JitPolicy pol;
      pol.mode = JitMode::Force;
      JitEntries je;
      je.fwd = fn_idx;
      const std::string label =
          std::string(mode == 0 ? "scalar_pow_const_" : "scalar_pow_dyn_") +
          std::to_string(ev);
      auto code = JitRunner::compile(m, je, pol, label.c_str());
      expect_true(label + " JIT compiles", code && code->compiled());
      if (!code || !code->compiled()) continue;

      const size_t y_off = (size_t)m.val_offset[y.v];
      int bad = 0;
      for (double xv : pow_xs) {
        std::vector<double> vi((size_t)m.n_vals, 0.0), vj;
        vi[(size_t)m.val_offset[x.v]] = xv;
        if (mode == 1) vi[(size_t)m.val_offset[e_val.v]] = ev;
        vj = vi;
        IrFrame fi, fj;
        fi.vals = vi.data();
        fi.n_vals = m.n_vals;
        fi.pool = m.pool.data();
        fj.vals = vj.data();
        fj.n_vals = m.n_vals;
        fj.pool = m.pool.data();
        const int32_t rci = interpret(m, fn_idx, fi);
        const int32_t rcj = code->run(m, fn_idx, fj);
        if (rci != rcj) {
          ++bad;
          continue;
        }
        const double yi = vi[y_off], yj = vj[y_off];
        if (rci == 0 &&
            ((!same_bits(fi.lp, fj.lp) && !both_nan(fi.lp, fj.lp)) ||
             (!same_bits(yi, yj) && !both_nan(yi, yj)))) {
          if (bad < 5)
            std::printf("MISMATCH %s x=%a e=%a interp=%a/%a jit=%a/%a\n",
                        label.c_str(), xv, ev, fi.lp, yi, fj.lp, yj);
          ++bad;
        }
      }
      expect_eq(label + " interp==JIT bits", (double)bad, 0.0);
    }
  }
}

}  // namespace

// ---------------------------------------------------------------------------
// 12. ordered_logistic_glm's single-pass path, whose forward cannot see
// which inputs receive an adjoint: X's partials come from the per-row
// location derivatives that the scratch keeps. The loop changes beta on
// every trip, so each backward must read its own trip's beta.

struct OlglmCase {
  int rows, cols, n_cuts;
  bool scalar_y, x_active;
};

// The log density of three trips (beta scaled by 1, 2, 3) and its gradient
// in x = (X, beta, cuts), by hand in long double.
double olglm_reference(const OlglmCase& c, const std::vector<int>& y,
                       const std::vector<double>& x, std::vector<double>& g) {
  const int R = c.rows, P = c.cols, K = c.n_cuts;
  const double* X = x.data();
  const double* beta = X + (size_t)R * P;
  const double* cut = beta + P;
  g.assign(x.size(), 0.0);
  std::vector<long double> gl(x.size(), 0.0L);
  long double lp = 0;
  auto sig = [](long double t) { return 1.0L / (1.0L + std::exp(-t)); };
  for (int trip = 1; trip <= 3; ++trip) {
    for (int i = 0; i < R; ++i) {
      long double eta = 0;
      for (int j = 0; j < P; ++j)
        eta += (long double)X[(size_t)j * R + i] * (trip * beta[j]);
      const int k = c.scalar_y ? y[0] : y[(size_t)i];
      long double d_eta = 0;
      if (k == 1) {
        const long double a = sig(eta - cut[0]);
        lp += std::log(1.0L - a);
        d_eta = -a;
        gl[(size_t)R * P + P] += a;
      } else if (k == K + 1) {
        const long double b = sig(eta - cut[K - 1]);
        lp += std::log(b);
        d_eta = 1.0L - b;
        gl[(size_t)R * P + P + K - 1] -= 1.0L - b;
      } else {
        const long double a = sig(eta - cut[k - 2]), b = sig(eta - cut[k - 1]);
        lp += std::log(a - b);
        d_eta = (a * (1 - a) - b * (1 - b)) / (a - b);
        gl[(size_t)R * P + P + k - 2] -= a * (1 - a) / (a - b);
        gl[(size_t)R * P + P + k - 1] += b * (1 - b) / (a - b);
      }
      for (int j = 0; j < P; ++j) {
        gl[(size_t)j * R + i] += d_eta * trip * beta[j];
        gl[(size_t)R * P + j] += d_eta * trip * X[(size_t)j * R + i];
      }
    }
  }
  for (size_t k = 0; k < x.size(); ++k) g[k] = (double)gl[k];
  return (double)lp;
}

void test_ordered_logistic_glm_location_scratch() {
  const OlglmCase cases[] = {{7, 2, 3, false, true},
                             {7, 2, 3, false, false},
                             {5, 3, 1, true, true},
                             {1100, 2, 2, false, true}};
  for (const OlglmCase& c : cases) {
    const int R = c.rows, P = c.cols, K = c.n_cuts;
    const std::string tag = "olglm rows=" + std::to_string(R) +
                            (c.scalar_y ? " scalar_y" : "") +
                            (c.x_active ? " X active" : " X data");
    std::vector<int> y((size_t)(c.scalar_y ? 1 : R));
    for (size_t i = 0; i < y.size(); ++i) y[i] = 1 + (int)((i * 7) % (K + 1));
    if (c.scalar_y) y[0] = K;  // an interior class when K > 1
    std::vector<int32_t> idata(y.begin(), y.end());
    std::vector<int> layout;
    append_glm_layout(layout, R, P, c.scalar_y ? kGlmScalarFirstOutcome : 0);
    idata.insert(idata.end(), layout.begin(), layout.end());
    std::vector<double> x;
    for (int j = 0; j < P; ++j)
      for (int i = 0; i < R; ++i) x.push_back(std::sin(0.37 * i + 1.3 * j));
    for (int j = 0; j < P; ++j) x.push_back(0.3 - 0.2 * j);
    for (int k = 0; k < K; ++k) x.push_back(-0.9 + 0.7 * k);
    const std::vector<double> Xd(x.begin(), x.begin() + (size_t)R * P);

    auto M = make([&](Builder& b) {
      const ValueId X =
          c.x_active ? b.param(Type::vec((int64_t)R * P)) : b.constant_vec(Xd);
      if (!c.x_active) (void)b.param(Type::vec((int64_t)R * P));
      const ValueId beta = b.param(Type::vec(P));
      const ValueId cuts = b.param(Type::vec(K));
      KernelSite s;
      if (!bind_kernel_site(OP_ORDERED_LOGISTIC_GLM_LPMF,
                            DensityMode::all_active(3).byte(),
                            {(int64_t)R * P, P, K}, 1, idata, nullptr, &s))
        throw std::logic_error("no ordered_logistic_glm kernel");
      s.adjoint_mask = c.x_active ? 0x7 : 0x6;
      const uint32_t site = b.add_site(std::move(s));
      const auto acc =
          b.for_loop(b.constant_i32(1), b.constant_i32(3), {b.constant(0.0)},
                     [&](ValueId i, const std::vector<ValueId>& carried) {
                       const ValueId scale =
                           b.broadcast(b.cast(CastOp::ToF64, i), Type::vec(P));
                       const ValueId bt = b.binary(BinaryOp::Mul, beta, scale);
                       const ValueId lp = b.call_kernel(site, {X, bt, cuts},
                                                        {Type::scalar()})[0];
                       return std::vector<ValueId>{
                           b.binary(BinaryOp::Add, carried[0], lp)};
                     });
      b.target_add(acc[0]);
    });
    std::vector<double> want_g;
    const double want_lp = olglm_reference(c, y, x, want_g);
    if (!c.x_active)
      std::fill(want_g.begin(), want_g.begin() + (ptrdiff_t)R * P, 0.0);
    std::vector<double> g_first;
    for (const bool native : {false, true}) {
      if (native && !jit_available()) continue;
      const std::string t = tag + (native ? " jit" : " interp");
      auto r = runner(*M);
      if (native) {
        JitPolicy policy;
        policy.mode = JitMode::Force;
        JitEntries e;
        e.fwd = M->ad.fwd_fn;
        e.bwd = M->ad.bwd_fn;
        auto code = JitRunner::compile(M->m, e, policy, "olglm");
        expect_true(t + " compiles", code && code->compiled());
        if (!code || !code->compiled()) continue;
        r->set_jit(code);
      }
      double lp = 0;
      const std::vector<double> g = gradient(*r, x, &lp);
      expect_close(t + " lp", lp, want_lp, 1e-13);
      for (size_t k = 0; k < x.size(); ++k)
        expect_close(t + " g[" + std::to_string(k) + "]", g[k], want_g[k],
                     1e-12);
      if (g_first.empty())
        g_first = g;
      else
        expect_true(t + " same bits", g == g_first);
    }
  }
}

// zero_values clears adjoints before each gradient. Below 16 doubles it
// zeroes chunks of 8, 4, 2 and 1; at 16 and above it makes one memset. Every
// length from 0 to 33 covers each chunk combination, both sides of the
// boundary at 16 (15, 16, 17) and an unaligned start. The test checks that
// [0, n) becomes +0.0 and that the cells before and after keep their
// poisoned bits.
void test_zero_values_prefix() {
  constexpr size_t kGuard = 9;
  double poison;
  const uint64_t poison_bits = 0x7ff8dead0000beefULL;  // quiet NaN, payload
  std::memcpy(&poison, &poison_bits, sizeof poison);
  for (size_t start = 0; start < 2; ++start) {
    for (size_t n = 0; n <= 33; ++n) {
      std::vector<double> buf(start + n + kGuard, poison);
      zero_values(buf.data() + start, n);
      const std::string t =
          "start=" + std::to_string(start) + " n=" + std::to_string(n);
      for (size_t i = 0; i < start; ++i)
        expect_true(t + " before[" + std::to_string(i) + "] kept",
                    same_bits(buf[i], poison));
      for (size_t i = 0; i < n; ++i)
        expect_true(t + " [" + std::to_string(i) + "] zeroed",
                    same_bits(buf[start + i], 0.0));
      for (size_t i = n; i < n + kGuard; ++i)
        expect_true(t + " [" + std::to_string(i) + "] kept",
                    same_bits(buf[start + i], poison));
    }
  }
}

void test_lazy_branch_adjoint_zeroing() {
  // A large active vector defined only inside an If branch should live past
  // n_adj_entry so untaken branches pay zero entry memset cost, while taken
  // branches zero it lazily via AdjZero and match exact gradients.
  ValueId branch_v, branch_w;
  auto M = make([&](Builder& b) {
    const ValueId x = b.param(Type::vec(64));
    const ValueId flag = b.param(Type::scalar());
    const auto r = b.if_else(
        b.cmp(CmpOp::Gt, flag, b.constant(0.0)),
        [&] {
          const ValueId v = b.unary(UnaryOp::Exp, x);
          const ValueId w = b.unary(UnaryOp::Square, v);
          branch_v = v;
          branch_w = w;
          return std::vector<ValueId>{b.reduce(ReduceOp::Sum, w)};
        },
        [&] {
          return std::vector<ValueId>{b.binary(BinaryOp::Mul, flag, flag)};
        });
    b.target_add(r[0]);
  });
  const Function& bwd = M->m.functions[M->ad.bwd_fn];
  expect_true("n_adj_entry excludes branch-local vector",
              bwd.n_adj_entry >= 0 && bwd.n_adj_entry + 64 <= bwd.n_adj);
  const uint32_t cv = bwd.val_to_adj_cell[branch_v.v];
  const uint32_t cw = bwd.val_to_adj_cell[branch_w.v];
  expect_true("branch-local vectors live past n_adj_entry",
              cv != kNone && cw != kNone &&
                  bwd.adj_cell_offset[cv] >= bwd.n_adj_entry &&
                  bwd.adj_cell_offset[cw] >= bwd.n_adj_entry);
  std::vector<double> x_untaken(65, 0.1);
  x_untaken[64] = -1.5;
  std::vector<double> x_taken(65, 0.1);
  x_taken[64] = 1.5;
  auto r = runner(*M);
  // Poison the lazy-zeroed region [n_adj_entry, n_adj); untaken branch must
  // leave branch-local cells completely untouched (while top-level write-once
  // cells in [n_adj_entry, n_adj) are overwritten cleanly without entry
  // memset) and still produce exact gradients.
  const double poison = 123456.789;
  for (int64_t k = bwd.n_adj_entry; k < bwd.n_adj; ++k)
    r->frame().adj[k] = poison;
  double lp = 0;
  std::vector<double> g = gradient(*r, x_untaken, &lp);
  expect_close("untaken lp", lp, 2.25, 1e-13);
  expect_close("untaken g[flag]", g[64], -3.0, 1e-13);
  for (int k = 0; k < 64; ++k) expect_close("untaken g[x]", g[k], 0.0, 1e-13);
  bool untouched = true;
  if (stanli::poison_scratch_enabled()) {
    // When scratch poisoning is enabled, InterpRunner overwrites all of adj
    // with kPoisonU64 before each evaluation, so untaken branch cells hold
    // kPoisonU64 instead of the caller's sentinel.
    for (uint32_t c : {cv, cw}) {
      const int64_t off = bwd.adj_cell_offset[c];
      for (int64_t k = 0; k < 64; ++k) {
        uint64_t bits = 0;
        std::memcpy(&bits, r->frame().adj + off + k, sizeof(uint64_t));
        untouched &= bits == stanli::kPoisonU64;
      }
    }
    expect_true("untaken branch cells remain poisoned", untouched);
  } else {
    for (uint32_t c : {cv, cw}) {
      const int64_t off = bwd.adj_cell_offset[c];
      for (int64_t k = 0; k < 64; ++k)
        untouched &= r->frame().adj[off + k] == poison;
    }
    expect_true("untaken branch did not memset lazy cells", untouched);
  }
  // Now take the branch with poison still in [n_adj_entry, n_adj); AdjZero
  // inside the taken branch must clear it before accumulating.
  g = gradient(*r, x_taken, &lp);
  expect_close("taken lp", lp, 64.0 * std::exp(0.2), 1e-12);
  expect_close("taken g[0]", g[0], 2.0 * std::exp(0.2), 1e-12);
  expect_close("taken g[flag]", g[64], 0.0, 1e-13);
}

void test_fused_independent_loops() {
  auto count_kind = [](const Module& m, RegionId r, OpKind kind) {
    int n = 0;
    std::function<void(RegionId)> walk = [&](RegionId reg) {
      for (OpId oi : m.region(reg).ops) {
        const ir::Op op = m.op(oi);
        if (op.kind == kind) ++n;
        for (int k = 0; k < op.n_regions; ++k) walk(op.region_id(k));
      }
    };
    walk(r);
    return n;
  };
  auto count_rev_for = [](const Module& m, RegionId r) {
    int n = 0;
    std::function<void(RegionId)> walk = [&](RegionId reg) {
      for (OpId oi : m.region(reg).ops) {
        const ir::Op op = m.op(oi);
        if (op.kind == OpKind::For && (op.law & kForReverse)) ++n;
        for (int k = 0; k < op.n_regions; ++k) walk(op.region_id(k));
      }
    };
    walk(r);
    return n;
  };

  AdOptions jopt;
  jopt.joint = true;

  // 1. Independent For loop with TargetAdd + If + scalar Weibull/Normal math,
  //    marked kForBlock (>= kMinBlockTrips = 8 trips to exercise fused
  //    exec_block_for): zero tape pushes/pops, zero bit pushes/pops, zero
  //    reverse For loops, and bit-identical Interpreter == JIT!
  {
    const std::vector<double> ys{0.4, 1.2, 2.5, 0.8, 3.1, 1.7,
                                 0.6, 2.2, 1.5, 0.9, 2.8, 1.1};
    auto build_m = [&](bool mark_block) {
      auto M = std::make_unique<Model>();
      M->m.data_pool = ys;
      Builder b(M->m);
      M->lp = b.begin_function(FunctionRole::LogProb);
      const ValueId alpha = b.param(Type::scalar());
      const ValueId sigma = b.param(Type::scalar());
      const ValueId yv = b.data(Type::vec((int32_t)ys.size()), 0);
      b.for_loop(
          b.constant_i32(0), b.constant_i32((int32_t)ys.size() - 1), {},
          [&](ValueId i, const std::vector<ValueId>&) {
            const ValueId yi = b.extract(yv, {i});
            const ValueId ratio = b.binary(BinaryOp::Div, yi, sigma);
            const ValueId log_r = b.unary(UnaryOp::Log, ratio);
            const ValueId cond = b.cmp(CmpOp::Gt, yi, b.constant(1.0));
            const auto term = b.if_else(
                cond,
                [&] {
                  // Weibull-like term: log(alpha/sigma) + (alpha-1)*log(y/s) -
                  // (y/s)^alpha
                  const ValueId t1 = b.unary(
                      UnaryOp::Log, b.binary(BinaryOp::Div, alpha, sigma));
                  const ValueId t2 = b.binary(
                      BinaryOp::Mul,
                      b.binary(BinaryOp::Sub, alpha, b.constant(1.0)), log_r);
                  const ValueId p = b.unary(
                      UnaryOp::Exp, b.binary(BinaryOp::Mul, alpha, log_r));
                  return std::vector<ValueId>{b.binary(
                      BinaryOp::Sub, b.binary(BinaryOp::Add, t1, t2), p)};
                },
                [&] {
                  // Normal-like term: -0.5 * ((y - alpha)/sigma)^2 - log(sigma)
                  const ValueId z = b.binary(
                      BinaryOp::Div, b.binary(BinaryOp::Sub, yi, alpha), sigma);
                  const ValueId lp =
                      b.binary(BinaryOp::Sub,
                               b.binary(BinaryOp::Mul, b.constant(-0.5),
                                        b.unary(UnaryOp::Square, z)),
                               b.unary(UnaryOp::Log, sigma));
                  return std::vector<ValueId>{lp};
                });
            b.target_add(term[0]);
            return std::vector<ValueId>{};
          });
      if (mark_block) {
        for (OpId oi : M->m.region(M->m.functions[M->lp].body).ops)
          if (M->m.op(oi).kind == OpKind::For) M->m.or_op_law(oi, kForBlock);
      }
      M->ad = build_reverse_ad(M->m, M->lp, jopt);
      lower_to_core(M->m);
      return M;
    };

    auto M = build_m(true);
    const RegionId fb_body = M->m.functions[M->ad.fwdbwd_fn].body;
    expect_true("fused block loop has 0 TapePushF64",
                count_kind(M->m, fb_body, OpKind::TapePushF64) == 0);
    expect_true("fused block loop has 0 TapePopF64",
                count_kind(M->m, fb_body, OpKind::TapePopF64) == 0);
    expect_true("fused block loop has 0 TapePushBit",
                count_kind(M->m, fb_body, OpKind::TapePushBit) == 0);
    expect_true("fused block loop has 0 TapePopBit",
                count_kind(M->m, fb_body, OpKind::TapePopBit) == 0);
    expect_true("fused block loop has 0 reverse For",
                count_rev_for(M->m, fb_body) == 0);
    bool kept_block = false;
    for (OpId oi : M->m.region(fb_body).ops)
      if (M->m.op(oi).kind == OpKind::For && (M->m.op(oi).law & kForBlock))
        kept_block = true;
    expect_true("fused scalar loop keeps kForBlock", kept_block);

    auto r_interp = runner(*M);
    const std::vector<double> pt{1.7, 1.3};
    check_fd("fused block loop fd", *r_interp, pt, 1e-6);
    double lp_i = 0.0;
    std::vector<double> g_i(2, 0.0);
    lp_i = r_interp->gradient(pt.data(), 1.0, g_i.data());
    if (jit_available()) {
      JitPolicy pol;
      pol.mode = JitMode::Force;
      JitEntries e;
      e.fwd = M->ad.fwdbwd_fn;
      auto code = JitRunner::compile(M->m, e, pol, "fused_block");
      expect_true("fused block loop JIT compiles", code && code->compiled());
      auto r_jit = runner(*M);
      r_jit->set_jit(code);
      std::vector<double> g_j(2, 0.0);
      const double lp_j = r_jit->gradient(pt.data(), 1.0, g_j.data());
      expect_true("fused block loop lp bits match JIT",
                  std::memcmp(&lp_i, &lp_j, sizeof(double)) == 0);
      expect_true("fused block loop grad bits match JIT",
                  std::memcmp(g_i.data(), g_j.data(), 2 * sizeof(double)) == 0);
    }
  }

  // 2. Nested containers (ldaK5-style): outer independent for (n in 1:N) with
  //    trip-local vector[K] built by inner loop + Reduce(LogSumExp).
  //    Outer loop fuses with 0 outer TapePushF64/TapePopF64.
  {
    constexpr int K = 4, N = 12;
    auto M = std::make_unique<Model>();
    Builder b(M->m);
    M->lp = b.begin_function(FunctionRole::LogProb);
    const ValueId theta = b.param(Type::vec(K));
    const ValueId phi = b.param(Type::vec(K));
    const ValueId zeros = b.constant_vec(std::vector<double>(K, 0.0));
    b.for_loop(b.constant_i32(0), b.constant_i32(N - 1), {},
               [&](ValueId n, const std::vector<ValueId>&) {
                 const ValueId fn_scale = b.binary(
                     BinaryOp::Mul, b.cast(CastOp::ToF64, n), b.constant(0.1));
                 const auto gamma = b.for_loop(
                     b.constant_i32(0), b.constant_i32(K - 1), {zeros},
                     [&](ValueId k, const std::vector<ValueId>& c) {
                       const ValueId tk = b.extract(theta, {k});
                       const ValueId pk = b.extract(phi, {k});
                       const ValueId g = b.binary(
                           BinaryOp::Add,
                           b.unary(UnaryOp::Log, b.unary(UnaryOp::Exp, tk)),
                           b.binary(BinaryOp::Mul, pk,
                                    b.binary(BinaryOp::Add, fn_scale,
                                             b.constant(1.0))));
                       return std::vector<ValueId>{b.insert(c[0], {k}, g)};
                     });
                 b.target_add(b.reduce(ReduceOp::LogSumExp, gamma[0]));
                 return std::vector<ValueId>{};
               });
    M->ad = build_reverse_ad(M->m, M->lp, jopt);
    lower_to_core(M->m);
    const RegionId fb_body = M->m.functions[M->ad.fwdbwd_fn].body;
    // Outer loop fused: no top-level reverse For and no TapePushF64 directly in
    // the outer For body.
    int top_rev = 0, outer_pushes = 0;
    for (OpId oi : M->m.region(fb_body).ops) {
      const ir::Op op = M->m.op(oi);
      if (op.kind == OpKind::For && (op.law & kForReverse)) ++top_rev;
      if (op.kind == OpKind::For && !(op.law & kForReverse)) {
        for (OpId sub : M->m.region(op, 0).ops)
          if (M->m.op(sub).kind == OpKind::TapePushF64) ++outer_pushes;
      }
    }
    expect_true("ldaK5-style outer loop fused (0 top-level rev For)",
                top_rev == 0);
    expect_true("ldaK5-style outer loop has 0 direct TapePushF64",
                outer_pushes == 0);

    const std::vector<double> pt{0.2, -0.5, 0.7, -0.1, 0.3, 0.8, -0.4, 0.6};
    auto r_i = runner(*M);
    check_fd("ldaK5-style fused fd", *r_i, pt, 1e-6);
    std::vector<double> g_i(pt.size(), 0.0);
    const double lp_i = r_i->gradient(pt.data(), 1.0, g_i.data());
    if (jit_available()) {
      JitPolicy pol;
      pol.mode = JitMode::Force;
      JitEntries e;
      e.fwd = M->ad.fwdbwd_fn;
      auto code = JitRunner::compile(M->m, e, pol, "fused_lda");
      expect_true("ldaK5-style fused JIT compiles", code && code->compiled());
      auto r_j = runner(*M);
      r_j->set_jit(code);
      std::vector<double> g_j(pt.size(), 0.0);
      const double lp_j = r_j->gradient(pt.data(), 1.0, g_j.data());
      expect_true("ldaK5-style lp bits match JIT",
                  std::memcmp(&lp_i, &lp_j, sizeof(double)) == 0);
      expect_true(
          "ldaK5-style grad bits match JIT",
          std::memcmp(g_i.data(), g_j.data(), pt.size() * sizeof(double)) == 0);
    }
  }

  // 3. Early Reject mid-loop throws cleanly without corrupting subsequent
  //    gradient calls, and -inf support boundary matches split Fwd+Bwd.
  {
    auto build_rej = [&](AdOptions opt) {
      auto M = std::make_unique<Model>();
      Builder b(M->m);
      M->lp = b.begin_function(FunctionRole::LogProb);
      const ValueId x = b.param(Type::scalar());
      // Prior on x before loop.
      b.target_add(b.binary(BinaryOp::Mul, b.constant(-0.5),
                            b.unary(UnaryOp::Square, x)));
      b.for_loop(
          b.constant_i32(0), b.constant_i32(9), {},
          [&](ValueId i, const std::vector<ValueId>&) {
            const ValueId fi = b.cast(CastOp::ToF64, i);
            const ValueId bad = b.cmp(CmpOp::Lt, b.binary(BinaryOp::Add, x, fi),
                                      b.constant(0.0));
            b.if_else(
                bad,
                [&] {
                  b.reject("mid-loop reject", {x});
                  return std::vector<ValueId>{};
                },
                [&] { return std::vector<ValueId>{}; });
            const ValueId neg_inf_case = b.cmp(CmpOp::Eq, x, b.constant(0.0));
            const auto t = b.if_else(
                neg_inf_case,
                [&] {
                  return std::vector<ValueId>{
                      b.constant(-std::numeric_limits<double>::infinity())};
                },
                [&] {
                  return std::vector<ValueId>{
                      b.unary(UnaryOp::Log, b.binary(BinaryOp::Add, x, fi))};
                });
            b.target_add(t[0]);
            return std::vector<ValueId>{};
          });
      for (OpId oi : M->m.region(M->m.functions[M->lp].body).ops)
        if (M->m.op(oi).kind == OpKind::For) M->m.or_op_law(oi, kForBlock);
      M->ad = build_reverse_ad(M->m, M->lp, opt);
      lower_to_core(M->m);
      return M;
    };
    auto Ms = build_rej(AdOptions{});
    auto Mj = build_rej(jopt);
    auto rs = runner(*Ms);
    auto rj = runner(*Mj);
    const std::vector<double> bad_pt{-2.5};
    double g = 0.0;
    expect_true(
        "fused loop rejects mid-loop",
        throws<std::domain_error>([&] { rj->gradient(bad_pt.data(), 1.0, &g); },
                                  "mid-loop reject"));
    // Next valid call must produce clean gradient (no stale state after throw).
    const std::vector<double> good_pt{1.5};
    double gs = 0.0, gj = 0.0;
    const double lps = rs->forward(good_pt.data());
    rs->backward(&gs);
    const double lpj = rj->gradient(good_pt.data(), 1.0, &gj);
    expect_close("post-reject lp", lpj, lps, 1e-13);
    expect_close("post-reject grad", gj, gs, 1e-13);
    // -inf support boundary matches split Fwd+Bwd (prior gradient preserved).
    const std::vector<double> z_pt{0.0};
    const double lps0 = rs->forward(z_pt.data());
    rs->backward(&gs);
    const double lpj0 = rj->gradient(z_pt.data(), 1.0, &gj);
    expect_true("-inf boundary lp is -inf",
                std::isinf(lpj0) && lpj0 < 0 && std::isinf(lps0) && lps0 < 0);
    expect_close("-inf boundary prior grad matches split", gj, gs, 1e-13);
  }
}

// Activity-aware kernel primal reads (backward_reads_none,
// kBilinearPrimalReads, OP_DIV, OP_CHOLESKY, OP_MDIVIDE_LEFT_TRI_LOW) and
// in-place linear adjoint aliasing (OP_ADD / OP_SUB).
// A fused loop that reads an active value defined in an enclosing If arm
// which runs at most once: the arm's forward zeroes the value's cell before
// the loop adds to it, and its reverse leaves the cell alone. Gradients
// match finite differences on both arms, the interpreter and the JIT give
// the same bits, and a runner that flips the branch between calls keeps no
// stale adjoint. Inside a loop that is not fused, the arm repeats and the
// inner loop keeps its tape.
void test_fused_loop_reads_if_arm_value() {
  auto count_ops = [](const Module& m, RegionId r, auto&& pred) {
    int n = 0;
    std::function<void(RegionId)> walk = [&](RegionId reg) {
      for (OpId oi : m.region(reg).ops) {
        const ir::Op op = m.op(oi);
        if (pred(op)) ++n;
        for (int k = 0; k < op.n_regions; ++k) walk(op.region_id(k));
      }
    };
    walk(r);
    return n;
  };
  const auto is_rev_for = [](const ir::Op& op) {
    return op.kind == OpKind::For && (op.law & kForReverse);
  };
  const std::vector<double> ys{0.4, 1.2, 2.5, 0.8, 3.1, 1.7, 0.6, 2.2,
                               1.5, 0.9, 2.8, 1.1, 0.3, 1.9, 2.4, 0.7};
  AdOptions jopt;
  jopt.joint = true;
  // The arm's loop: target += -0.5 * ((y[i] - a) / sigma)^2 for every i.
  auto arm_loop = [&](Builder& b, ValueId yv, ValueId a, ValueId sigma) {
    b.for_loop(b.constant_i32(0), b.constant_i32((int32_t)ys.size() - 1), {},
               [&](ValueId i, const std::vector<ValueId>&) {
                 const ValueId z = b.binary(
                     BinaryOp::Div,
                     b.binary(BinaryOp::Sub, b.extract(yv, {i}), a), sigma);
                 b.target_add(b.binary(BinaryOp::Mul, b.constant(-0.5),
                                       b.unary(UnaryOp::Square, z)));
                 return std::vector<ValueId>{};
               });
  };
  for (const bool nested : {false, true})
    for (const bool mark_block : {false, true}) {
      const std::string tag = std::string("if-arm outer ") +
                              (nested ? "nested " : "") +
                              (mark_block ? "block" : "scalar");
      auto M = std::make_unique<Model>();
      M->m.data_pool = ys;
      Builder b(M->m);
      M->lp = b.begin_function(FunctionRole::LogProb);
      const ValueId alpha = b.param(Type::scalar());
      const ValueId sigma = b.param(Type::scalar());
      const ValueId yv = b.data(Type::vec((int32_t)ys.size()), 0);
      auto branch = [&](ValueId shift) {
        b.if_else(
            b.cmp(CmpOp::Gt, alpha, b.constant(0.0)),
            [&] {
              const ValueId a = b.binary(
                  BinaryOp::Add,
                  b.binary(BinaryOp::Mul, b.unary(UnaryOp::Exp, alpha), sigma),
                  shift);
              arm_loop(b, yv, a, sigma);
              b.target_add(b.unary(UnaryOp::Log, a));
              return std::vector<ValueId>{};
            },
            [&] {
              const ValueId a = b.binary(
                  BinaryOp::Add, b.binary(BinaryOp::Mul, alpha, alpha), shift);
              arm_loop(b, yv, a, sigma);
              return std::vector<ValueId>{};
            });
      };
      if (nested) {
        // A loop that carries a value is not fused, so its body repeats.
        b.for_loop(b.constant_i32(0), b.constant_i32(2), {b.constant(0.0)},
                   [&](ValueId, const std::vector<ValueId>& c) {
                     branch(c[0]);
                     return std::vector<ValueId>{
                         b.binary(BinaryOp::Add, c[0], b.constant(0.25))};
                   });
      } else {
        branch(b.constant(0.0));
      }
      b.target_add(b.unary(UnaryOp::Log, sigma));
      if (mark_block)
        for (uint32_t oi = 0; oi < (uint32_t)M->m.num_ops(); ++oi) {
          const ir::Op op = M->m.op(OpId{oi});
          if (op.kind == OpKind::For && op.n_out == 0)
            M->m.or_op_law(OpId{oi}, kForBlock);
        }
      M->ad = build_reverse_ad(M->m, M->lp, jopt);
      lower_to_core(M->m);
      const RegionId fb = M->m.functions[M->ad.fwdbwd_fn].body;
      const int rev = count_ops(M->m, fb, is_rev_for);
      if (nested)
        expect_true(tag + ": repeated arm keeps the inner loop taped", rev > 0);
      else
        expect_true(tag + ": both arms' loops fused (no reverse For)",
                    rev == 0);
      const std::vector<std::vector<double>> pts{
          {0.3, 1.4}, {-0.6, 1.1}, {0.8, 0.9}, {0.3, 1.4}, {-0.2, 1.6}};
      auto r_i = runner(*M);
      for (size_t p = 0; p < pts.size(); ++p)
        check_fd(tag + " fd pt" + std::to_string(p), *r_i, pts[p], 1e-6);
      if (!jit_available()) continue;
      JitPolicy pol;
      pol.mode = JitMode::Force;
      JitEntries e;
      e.fwd = M->ad.fwdbwd_fn;
      auto code = JitRunner::compile(M->m, e, pol, "if_arm_outer");
      expect_true(tag + " JIT compiles", code && code->compiled());
      if (!code || !code->compiled()) continue;
      auto r_a = runner(*M);
      auto r_j = runner(*M);
      r_j->set_jit(code);
      // One runner of each engine across all points, so that a cell left
      // over from the other arm would show.
      for (size_t p = 0; p < pts.size(); ++p) {
        std::vector<double> g_i(2, 0.0), g_j(2, 0.0);
        const double lp_i = r_a->gradient(pts[p].data(), 1.0, g_i.data());
        const double lp_j = r_j->gradient(pts[p].data(), 1.0, g_j.data());
        auto fresh = runner(*M);
        std::vector<double> g_f(2, 0.0);
        const double lp_f = fresh->gradient(pts[p].data(), 1.0, g_f.data());
        const std::string at = tag + " pt" + std::to_string(p);
        expect_true(at + " lp bits interp == JIT",
                    std::memcmp(&lp_i, &lp_j, sizeof(double)) == 0);
        expect_true(
            at + " grad bits interp == JIT",
            std::memcmp(g_i.data(), g_j.data(), 2 * sizeof(double)) == 0);
        expect_true(
            at + " reused runner == fresh runner",
            std::memcmp(&lp_i, &lp_f, sizeof(double)) == 0 &&
                std::memcmp(g_i.data(), g_f.data(), 2 * sizeof(double)) == 0);
      }
    }
}

// A fused block loop whose indexed adjoint writes overlap: reads of one
// parameter vector at shifted positions (x[n - 1], x[n], x[n + 1]) and through
// two index tables (mu[g[n]] - mu[h[n]]). The block planner takes it, and
// both engines commit the overlapping scatters lane by lane, in trip order,
// so the gradient has the bits of the same loop run one trip at a time.
void test_block_overlapping_scatters() {
  constexpr int N = 70, K = 9;
  std::vector<double> g(N), h(N);
  for (int n = 0; n < N; ++n) {
    g[n] = (n * 5) % K;
    h[n] = (n * 2 + 3) % K;
  }
  AdOptions jopt;
  jopt.joint = true;
  auto build = [&](bool block, bool indirect) {
    auto M = std::make_unique<Model>();
    Builder b(M->m);
    M->lp = b.begin_function(FunctionRole::LogProb);
    const ValueId x = b.param(Type::vec(N));
    const ValueId mu = b.param(Type::vec(K));
    const ValueId gt = b.constant_vec(g), ht = b.constant_vec(h);
    b.for_loop(
        b.constant_i32(1), b.constant_i32(N - 2), {},
        [&](ValueId n, const std::vector<ValueId>&) {
          const auto at = [&](int shift) {
            return b.extract(
                x, {b.binary(BinaryOp::IAdd, n, b.constant_i32(shift))});
          };
          // Three reads of x add three terms to each element, in
          // an order that differs from scatter by scatter.
          const ValueId d =
              indirect
                  ? b.binary(BinaryOp::Sub, b.extract(mu, {b.extract(gt, {n})}),
                             b.extract(mu, {b.extract(ht, {n})}))
                  : b.binary(BinaryOp::Sub,
                             b.binary(BinaryOp::Mul, b.constant(1.7),
                                      b.binary(BinaryOp::Sub, at(1), at(0))),
                             b.binary(BinaryOp::Sub, at(0), at(-1)));
          const ValueId w = b.binary(BinaryOp::Mul, b.constant(0.3),
                                     indirect ? b.extract(x, {n}) : at(0));
          b.target_add(b.binary(BinaryOp::Sub,
                                b.binary(BinaryOp::Mul, b.constant(-0.5),
                                         b.unary(UnaryOp::Square, d)),
                                w));
          return std::vector<ValueId>{};
        });
    if (block)
      for (OpId oi : M->m.region(M->m.functions[M->lp].body).ops)
        if (M->m.op(oi).kind == OpKind::For) M->m.or_op_law(oi, kForBlock);
    M->ad = build_reverse_ad(M->m, M->lp, jopt);
    lower_to_core(M->m);
    return M;
  };
  std::vector<double> pt(N + K);
  for (int k = 0; k < N + K; ++k) pt[k] = std::sin(0.7 * k) + 0.1 * k;
  for (const bool indirect : {false, true}) {
    const std::string tag =
        indirect ? "overlapping scatters mu[g[n]] - mu[h[n]]"
                 : "overlapping scatters x[n - 1], x[n], x[n + 1]";
    auto B = build(true, indirect);
    auto S = build(false, indirect);
    const Function& fb = B->m.functions[B->ad.fwdbwd_fn];
    bool planned = false;
    for (OpId oi : B->m.region(fb.body).ops) {
      const ir::Op op = B->m.op(oi);
      if (op.kind == OpKind::For && (op.law & kForBlock))
        planned = planned || plan_block_loop(B->m, fb, op.first_region);
    }
    expect_true(tag + ": the block planner takes the fused loop", planned);
    auto rb = runner(*B);
    auto rs = runner(*S);
    check_fd(tag + " fd", *rb, pt, 1e-6);
    std::vector<double> gb(N + K), gs(N + K);
    const uint64_t before = interp_block_runs();
    const double lb = rb->gradient(pt.data(), 1.0, gb.data());
    expect_true(tag + ": blocks ran", interp_block_runs() > before);
    const double ls = rs->gradient(pt.data(), 1.0, gs.data());
    // The scatters change only the gradient; the forward's sum is the
    // engines' own business (1 ULP apart on the indirect loop).
    expect_close(tag + ": block lp vs trip-at-a-time lp", lb, ls, 1e-14);
    bool same = true;
    for (int k = 0; k < N + K; ++k) same = same && same_bits(gb[k], gs[k]);
    expect_true(tag + ": block gradient bits == trip-at-a-time gradient", same);
    if (!jit_available()) continue;
    JitPolicy pol;
    pol.mode = JitMode::Force;
    JitEntries e;
    e.fwd = B->ad.fwdbwd_fn;
    auto code = JitRunner::compile(B->m, e, pol, "overlapping scatters");
    expect_true(tag + " JIT compiles", code && code->compiled());
    if (!code || !code->compiled()) continue;
    auto rj = runner(*B);
    rj->set_jit(code);
    std::vector<double> gj(N + K);
    const double lj = rj->gradient(pt.data(), 1.0, gj.data());
    same = same_bits(lj, lb);
    for (int k = 0; k < N + K; ++k) same = same && same_bits(gj[k], gb[k]);
    expect_true(tag + ": JIT bits == interpreter bits", same);
  }
}

// Two deferred scatters that read one index but add to cells one element
// apart (a at offset 0, b at offset 1, so a[i + 1] and b[i] are the same
// memory). Element k then takes b's add from trip k - 1 before a's add from
// trip k. With cells at 1e16 and adds of -1e16 (a) and 1 (b), trip order
// gives 1e16 + 1 - 1e16 == 0 (the 1 rounds away), while scatter by scatter
// gives 1e16 - 1e16 + 1 == 1. Both engines must match the trip-order oracle.
void test_block_scatters_offset_cells() {
  constexpr int N = 64 * 2 + 5;  // two full blocks and a tail
  Module m;
  Builder b(m);
  const uint32_t fn_idx = b.begin_function(FunctionRole::LogProb);
  const ValueId x = b.param(Type::vec(N));
  const ValueId y = b.param(Type::vec(N));
  const ValueId a_vec = b.param(Type::vec(N));
  const ValueId b_vec = b.param(Type::vec(N));
  b.for_loop(b.constant_i32(0), b.constant_i32(N - 1), {},
             [&](ValueId iv, const std::vector<ValueId>&) {
               const ValueId xi = b.extract(x, {iv});
               const ValueId yi = b.extract(y, {iv});
               b.target_add(xi);
               b.emit(OpKind::AdjAccum, (uint16_t)AdjMode::Index,
                      {a_vec, xi, iv}, {}, 0, 0, kEffect);
               b.emit(OpKind::AdjAccum, (uint16_t)AdjMode::Index,
                      {b_vec, yi, iv}, {}, 0, 0, kEffect);
               return std::vector<ValueId>{};
             });
  for (OpId oi : m.region(m.functions[fn_idx].body).ops)
    if (m.op(oi).kind == OpKind::For) m.or_op_law(oi, kForBlock);
  Function& fn = m.functions[fn_idx];
  fn.val_to_adj_cell.assign(m.types.size(), kNone);
  fn.val_to_adj_cell[a_vec.v] = 0;
  fn.val_to_adj_cell[b_vec.v] = 1;
  fn.adj_cell_offset = {0, 1};
  fn.comp_cell = {kNone, kNone};
  fn.n_adj_cells = 2;
  fn.n_adj = N + 1;
  layout_values(m);

  std::vector<double> vals((size_t)m.n_vals, 0.0);
  for (int k = 0; k < N; ++k) {
    vals[(size_t)m.val_offset[x.v] + (size_t)k] = -1e16;
    vals[(size_t)m.val_offset[y.v] + (size_t)k] = 1.0;
  }
  // The oracle: the scalar loop, one trip at a time.
  std::vector<double> want((size_t)N + 1, 1e16);
  for (int i = 0; i < N; ++i) {
    want[(size_t)i] += -1e16;
    want[(size_t)i + 1] += 1.0;
  }
  expect_true("offset cells: oracle element 1 is 0", want[1] == 0.0);
  const auto run = [&](const char* engine,
                       const std::function<int(IrFrame&)>& exec) {
    std::vector<double> v = vals;
    std::vector<double> adj((size_t)fn.n_adj, 1e16);
    IrFrame f;
    f.vals = v.data();
    f.n_vals = m.n_vals;
    f.adj = adj.data();
    f.n_adj = fn.n_adj;
    f.pool = m.pool.data();
    const uint64_t before = interp_block_runs();
    const int rc = exec(f);
    const std::string tag = std::string("offset cells (") + engine + ")";
    expect_true(tag + " rc == 0", rc == 0);
    if (std::string(engine) == "interp")
      expect_true(tag + " blocks ran", interp_block_runs() > before);
    bool same = true;
    for (int k = 0; k <= N; ++k)
      same = same && same_bits(adj[(size_t)k], want[(size_t)k]);
    expect_true(tag + " adjoints == trip-order oracle", same);
  };
  run("interp", [&](IrFrame& f) { return interpret(m, fn_idx, f); });
  if (!jit_available()) return;
  JitPolicy pol;
  pol.mode = JitMode::Force;
  JitEntries e;
  e.fwd = fn_idx;
  auto code = JitRunner::compile(m, e, pol, "offset cells");
  expect_true("offset cells JIT compiles", code && code->compiled());
  if (code && code->compiled())
    run("jit", [&](IrFrame& f) { return code->run(m, fn_idx, f); });
}

void test_activity_primal_reads_and_inplace_linear_adj() {
  auto count_tape_f64 = [](const Module& m, uint32_t fn_idx) {
    int64_t pushed = 0, popped = 0;
    std::vector<RegionId> stack{m.functions[fn_idx].body};
    while (!stack.empty()) {
      const RegionId r = stack.back();
      stack.pop_back();
      for (OpId oi : m.region(r).ops) {
        const ir::Op op = m.op(oi);
        if (op.kind == OpKind::TapePushF64)
          for (int k = 0; k < op.n_in; ++k)
            pushed += m.type(m.in(op, k)).size();
        if (op.kind == OpKind::TapePopF64 || op.kind == OpKind::TapeReadF64)
          for (int k = 0; k < op.n_out; ++k)
            popped += m.type(m.out(op, k)).size();
        for (int k = 0; k < op.n_regions; ++k) stack.push_back(op.region_id(k));
      }
    }
    return std::pair<int64_t, int64_t>{pushed, popped};
  };

  auto eval_grad = [](const Model& M, const std::vector<double>& pt,
                      double* lp = nullptr) {
    auto r = runner(M);
    std::vector<double> g(pt.size(), 0.0);
    double v = 0.0;
    if (M.ad.fwdbwd_fn != kNone) {
      v = r->gradient(pt.data(), 1.0, g.data());
    } else {
      v = r->forward(pt.data());
      r->backward(g.data());
    }
    if (lp) *lp = v;
    return g;
  };

  auto check_model_fd = [&](const std::string& what, const Model& M,
                            const std::vector<double>& pt, double rtol = 1e-6) {
    const std::vector<double> g = eval_grad(M, pt);
    auto r = runner(M);
    const std::vector<double> fd = finite_diff(
        [&](const std::vector<double>& p) {
          return r->forward_double(p.data());
        },
        pt);
    for (size_t k = 0; k < pt.size(); ++k)
      expect_close(what + " fd[" + std::to_string(k) + "]", g[k], fd[k], rtol);
  };

  auto make_site = [](uint16_t opcode, uint8_t variant,
                      const std::vector<int64_t>& in_len, int64_t out_len,
                      std::vector<int32_t> idata = {}) {
    KernelSite s;
    if (!bind_kernel_site(opcode, variant, in_len, out_len, std::move(idata),
                          nullptr, &s))
      throw std::logic_error("bind_kernel_site failed");
    return s;
  };

  // 1. OP_GEMM(active_A, inactive_B) inside a loop must NOT emit
  //    TapePushF64/TapePopF64 for active_A (only inactive B is read, and B is
  //    loop-invariant), and must produce exact gradients.
  {
    AdOptions jopt;
    jopt.joint = true;
    auto M = make(
        [&](Builder& b) {
          const ValueId p = b.param(Type::mat(2, 2));
          const ValueId B = b.data(Type::mat(2, 2), 0);
          const uint32_t gemm =
              b.add_site(make_site(OP_GEMM, 0, {4, 4}, 4, {2, 2, 2}));
          const auto out =
              b.for_loop(b.constant_i32(0), b.constant_i32(3), {p},
                         [&](ValueId, const std::vector<ValueId>& c) {
                           const ValueId nxt = b.call_kernel(
                               gemm, {c[0], B}, {Type::mat(2, 2)})[0];
                           return std::vector<ValueId>{nxt};
                         });
          b.target_add(b.reduce(ReduceOp::Sum, out[0]));
        },
        jopt);
    M->m.data_pool = {1.1, -0.3, 0.4, 0.9};
    const auto [pushed, popped] = count_tape_f64(M->m, M->ad.fwdbwd_fn);
    expect_true("OP_GEMM(active_A, inactive_B) pushes 0 f64 to tape",
                pushed == 0 && popped == 0);
    check_model_fd("OP_GEMM(active_A, inactive_B)", *M, {0.5, -0.2, 0.7, 1.3});
  }

  // 2. OP_SUB(active_A, active_B) inside a loop (with If branch + in-place
  //    update) must NOT push A, B, or Out to tape, must alias cell(A) ==
  //    cell(Out), clear adjoint_mask bit 0 on the backward OP_SUB site, and
  //    produce exact gradients in FwdBwd, split Fwd/Bwd, and multi_sweep.
  {
    auto build_sub_loop = [&](AdOptions opt) {
      auto M = make(
          [&](Builder& b) {
            const ValueId A0 = b.param(Type::vec(4));
            const ValueId B0 = b.param(Type::vec(4));
            const ValueId mask = b.data(Type::vec(4), 0);
            const uint32_t sub_site =
                b.add_site(make_site(OP_SUB, 0, {4, 4}, 4));
            const uint32_t add_site =
                b.add_site(make_site(OP_ADD, 0, {4, 4}, 4));
            const ValueId C = b.data(Type::vec(4), 4);
            // Copy A0 so A0 itself is not pinned as a function parameter.
            const ValueId init =
                b.call_kernel(add_site, {A0, C}, {Type::vec(4)})[0];
            const auto out = b.for_loop(
                b.constant_i32(0), b.constant_i32(3), {init},
                [&](ValueId i, const std::vector<ValueId>& c) {
                  const ValueId m_i = b.extract(mask, {i});
                  const ValueId cond = b.cmp(CmpOp::Gt, m_i, b.constant(0.5));
                  const auto br = b.if_else(
                      cond,
                      [&] {
                        const ValueId nxt = b.call_kernel(sub_site, {c[0], B0},
                                                          {Type::vec(4)})[0];
                        return std::vector<ValueId>{nxt};
                      },
                      [&] { return std::vector<ValueId>{c[0]}; });
                  // Also test in-place OP_ADD with inactive RHS (should elide
                  // backward OP_ADD completely).
                  const ValueId shifted =
                      b.call_kernel(add_site, {br[0], C}, {Type::vec(4)})[0];
                  return std::vector<ValueId>{shifted};
                });
            b.target_add(b.reduce(ReduceOp::Sum, out[0]));
          },
          opt);
      M->m.data_pool = {1.0, 0.0, 1.0, 1.0, 0.25, -0.5, 0.75, 1.0};
      return M;
    };

    AdOptions jopt;
    jopt.joint = true;
    auto Mj = build_sub_loop(jopt);
    const auto [pushed, popped] = count_tape_f64(Mj->m, Mj->ad.fwdbwd_fn);
    expect_true("OP_SUB(active_A, active_B) pushes 0 f64 to tape",
                pushed == 0 && popped == 0);

    // Check that backward OP_SUB has adjoint_mask bit 0 cleared (in-place
    // cell sharing) and backward OP_ADD with inactive RHS was elided.
    int sub_bwd_inplace = 0, add_bwd_in_loop = 0;
    const Function& fb = Mj->m.functions[Mj->ad.fwdbwd_fn];
    std::vector<std::pair<RegionId, int>> st{{fb.body, 0}};
    while (!st.empty()) {
      const auto [reg, depth] = st.back();
      st.pop_back();
      for (OpId oi : Mj->m.region(reg).ops) {
        const ir::Op op = Mj->m.op(oi);
        if (op.kind == OpKind::CallKernel && is_backward_kernel_call(op.sub)) {
          const KernelSite& s = Mj->m.sites[op.aux];
          if (s.opcode == OP_SUB && (s.adjoint_mask & 1u) == 0 &&
              (s.adjoint_mask & 2u) != 0)
            ++sub_bwd_inplace;
          if (s.opcode == OP_ADD && depth > 0) ++add_bwd_in_loop;
        }
        const int nd =
            depth +
            (op.kind == OpKind::For || op.kind == OpKind::While ? 1 : 0);
        for (int k = 0; k < op.n_regions; ++k)
          st.push_back({op.region_id(k), nd});
      }
    }
    expect_true("OP_SUB backward uses in-place aliased site (bit 0 cleared)",
                sub_bwd_inplace == 1);
    expect_true("OP_ADD(active, inactive) in-place backward elided in loop",
                add_bwd_in_loop == 0);

    const std::vector<double> pt{1.0, 2.0, 3.0, 4.0, 0.3, -0.7, 1.1, 0.2};
    // Exact analytical gradient: mask has 3 ones, so out = A0 + 5*C - 3*B0.
    // d(sum(out))/dA0 = +1, d(sum(out))/dB0 = -3.
    auto check_run = [&](const char* label, const Model& M) {
      const std::vector<double> g = eval_grad(M, pt);
      for (int k = 0; k < 4; ++k) {
        expect_close(label, g[(size_t)k], 1.0, 1e-12);
        expect_close(label, g[(size_t)k + 4], -3.0, 1e-12);
      }
    };
    check_run("OP_SUB in-place FwdBwd grad", *Mj);
    auto Ms = build_sub_loop(AdOptions{});
    check_run("OP_SUB in-place split Fwd+Bwd grad", *Ms);
    AdOptions mopt;
    mopt.multi_sweep = true;
    auto Mm = build_sub_loop(mopt);
    check_run("OP_SUB in-place multi_sweep grad", *Mm);
  }

  // 3. OP_GEMM(active_A, active_B) inside a loop MUST still push A and B
  //    (and NOT Out: 8 doubles per trip, not 12) and produce exact gradients.
  {
    AdOptions jopt;
    jopt.joint = true;
    auto M = make(
        [&](Builder& b) {
          const ValueId A0 = b.param(Type::mat(2, 2));
          const ValueId B0 = b.param(Type::mat(2, 2));
          const uint32_t gemm =
              b.add_site(make_site(OP_GEMM, 0, {4, 4}, 4, {2, 2, 2}));
          const uint32_t add = b.add_site(make_site(OP_ADD, 0, {4, 4}, 4));
          const ValueId C = b.data(Type::mat(2, 2), 0);
          const auto out = b.for_loop(
              b.constant_i32(0), b.constant_i32(2), {A0, B0},
              [&](ValueId, const std::vector<ValueId>& c) {
                const ValueId prod =
                    b.call_kernel(gemm, {c[0], c[1]}, {Type::mat(2, 2)})[0];
                const ValueId nb =
                    b.call_kernel(add, {c[1], C}, {Type::mat(2, 2)})[0];
                return std::vector<ValueId>{prod, nb};
              });
          b.target_add(b.reduce(ReduceOp::Sum, out[0]));
        },
        jopt);
    M->m.data_pool = {0.1, -0.2, 0.15, 0.05};
    const auto [pushed, popped] = count_tape_f64(M->m, M->ad.fwdbwd_fn);
    // Exactly A (4) + B (4) = 8 doubles pushed per loop body (NOT Out!).
    expect_true("OP_GEMM(active_A, active_B) pushes A and B (8 f64), not Out",
                pushed == 8 && popped == 8);
    check_model_fd("OP_GEMM(active_A, active_B)", *M,
                   {0.5, -0.3, 0.7, 0.9, -0.4, 0.6, 0.2, 1.1}, 1e-5);
  }

  // 4. OP_SUB(x, x) (identical operands) must NOT alias cells and must give 0.
  {
    AdOptions jopt;
    jopt.joint = true;
    auto M = make(
        [&](Builder& b) {
          const ValueId x = b.param(Type::vec(4));
          const ValueId c = b.data(Type::vec(4), 0);
          const uint32_t add = b.add_site(make_site(OP_ADD, 0, {4, 4}, 4));
          const uint32_t sub = b.add_site(make_site(OP_SUB, 0, {4, 4}, 4));
          const ValueId a = b.call_kernel(add, {x, c}, {Type::vec(4)})[0];
          const ValueId z = b.call_kernel(sub, {a, a}, {Type::vec(4)})[0];
          b.target_add(b.reduce(ReduceOp::Sum, z));
        },
        jopt);
    M->m.data_pool = {1.0, 2.0, 3.0, 4.0};
    const std::vector<double> pt{0.5, -1.5, 2.5, 3.5};
    double lp = 0.0;
    const std::vector<double> g = eval_grad(*M, pt, &lp);
    expect_close("OP_SUB(x, x) lp", lp, 0.0, 1e-14);
    for (size_t k = 0; k < pt.size(); ++k)
      expect_close("OP_SUB(x, x) grad", g[k], 0.0, 1e-14);
  }

  // 5. OP_DIV(active_A, inactive_B) and OP_MDIVIDE_LEFT_TRI_LOW(inactive_L,
  //    active_B) inside a loop must NOT tape active_A/B or Out.
  {
    AdOptions jopt;
    jopt.joint = true;
    auto M = make(
        [&](Builder& b) {
          const ValueId x = b.param(Type::vec(2));
          const ValueId d = b.data(Type::vec(2), 0);
          const ValueId L = b.data(Type::mat(2, 2), 2);
          const uint32_t div_s = b.add_site(make_site(OP_DIV, 0, {2, 2}, 2));
          const uint32_t tri_s = b.add_site(
              make_site(OP_MDIVIDE_LEFT_TRI_LOW, 0xAu, {4, 2}, 2, {2, 1}));
          const auto out =
              b.for_loop(b.constant_i32(0), b.constant_i32(2), {x},
                         [&](ValueId, const std::vector<ValueId>& c) {
                           const ValueId q = b.call_kernel(div_s, {c[0], d},
                                                           {Type::vec(2)})[0];
                           const ValueId s =
                               b.call_kernel(tri_s, {L, q}, {Type::vec(2)})[0];
                           return std::vector<ValueId>{s};
                         });
          b.target_add(b.reduce(ReduceOp::Sum, out[0]));
        },
        jopt);
    M->m.data_pool = {1.5, 2.5, 2.0, 0.5, 0.0, 1.25};
    const auto [pushed, popped] = count_tape_f64(M->m, M->ad.fwdbwd_fn);
    expect_true("OP_DIV(act, data) + OP_MDIVIDE_LEFT_TRI_LOW(data, act) 0 tape",
                pushed == 0 && popped == 0);
    check_model_fd("OP_DIV + OP_MDIVIDE_LEFT_TRI_LOW", *M, {1.2, -0.7});
  }
}

void test_deferred_adj_zero_and_overwrite() {
  auto make_site = [](uint16_t opcode, uint8_t variant,
                      std::vector<int64_t> in_len, int64_t out_len,
                      std::vector<int32_t> idata = {}) {
    KernelSite s;
    const bool ok = bind_kernel_site(opcode, variant, in_len, out_len,
                                     std::move(idata), nullptr, &s);
    expect_true("bind_kernel_site", ok);
    s.adjoint_mask = (1u << in_len.size()) - 1u;
    s.may_throw = false;
    return s;
  };

  auto M = std::make_unique<Model>();
  Builder b(M->m);
  M->lp = b.begin_function(FunctionRole::LogProb);
  const ValueId x = b.param(Type::vec(8));
  const uint32_t exp_s = b.add_site(make_site(OP_EXPV, 0, {8}, 8));
  const uint32_t sq_s = b.add_site(make_site(OP_SQUARE, 0, {8}, 8));
  const uint32_t add_s = b.add_site(make_site(OP_ADD, 0, {8, 8}, 8));
  const uint32_t pow_s =
      b.add_site(make_site(OP_POW_INT, 0, {8}, 8, {0, 1, 2, 3, 4, 5, 2, 3}));
  const ValueId e = b.call_kernel(exp_s, {x}, {Type::vec(8)})[0];
  const ValueId s = b.call_kernel(sq_s, {e}, {Type::vec(8)})[0];
  const ValueId p = b.call_kernel(pow_s, {x}, {Type::vec(8)})[0];
  const ValueId sum = b.call_kernel(add_s, {s, p}, {Type::vec(8)})[0];
  b.target_add(b.reduce(ReduceOp::Sum, sum));

  AdOptions jopt;
  jopt.joint = true;
  M->ad = build_reverse_ad(M->m, M->lp, jopt);
  lower_to_core(M->m);
  expect_true("deferred adj zero FwdBwd valid",
              verify_module(M->m, IrStage::Core));

  const Function& fb = M->m.functions[M->ad.fwdbwd_fn];
  expect_true("FwdBwd n_adj_entry deferred to 0", fb.n_adj_entry == 0);
  bool saw_prefix = false;
  uint32_t prefix_len = 0;
  int n_overwrite = 0;
  for (OpId oi : M->m.region(fb.body).ops) {
    const ir::Op& op = M->m.op(oi);
    if (op.kind == OpKind::AdjZero && op.law == kAdjZeroPrefix) {
      saw_prefix = true;
      prefix_len = op.aux;
    }
    if ((op.flags & kAdjOverwrite) != 0) ++n_overwrite;
  }
  expect_true("emitted AdjZero kAdjZeroPrefix", saw_prefix);
  expect_true("write-once partition shrank zero prefix",
              (int64_t)prefix_len < fb.n_adj);
  expect_true("marked write-once ops with kAdjOverwrite", n_overwrite > 0);

  // Execute with NaN-poisoned frame.adj in both interpreter and JIT to prove
  // zero uninitialized reads on both deferred-zeroed and overwritten cells.
  const std::vector<double> pt{0.2, -0.3, 0.4, -0.1, 0.25, -0.2, 0.35, -0.15};
  auto r_interp = runner(*M);
  for (int64_t k = 0; k < fb.n_adj; ++k)
    r_interp->frame().adj[k] = std::numeric_limits<double>::quiet_NaN();
  std::vector<double> g_i(pt.size(), 0.0);
  const double lp_i = r_interp->gradient(pt.data(), 1.0, g_i.data());
  for (size_t k = 0; k < pt.size(); ++k)
    expect_true("poisoned interp grad finite", std::isfinite(g_i[k]));
  check_fd("deferred_adj_zero_and_overwrite", *r_interp, pt, 1e-6);

  if (jit_available()) {
    JitPolicy pol;
    pol.mode = JitMode::Force;
    JitEntries e;
    e.fwd = M->ad.fwdbwd_fn;
    auto code = JitRunner::compile(M->m, e, pol, "deferred_adj");
    expect_true("deferred adj zero JIT compiles", code && code->compiled());
    auto r_jit = runner(*M);
    r_jit->set_jit(code);
    for (int64_t k = 0; k < fb.n_adj; ++k)
      r_jit->frame().adj[k] = std::numeric_limits<double>::quiet_NaN();
    std::vector<double> g_j(pt.size(), 0.0);
    const double lp_j = r_jit->gradient(pt.data(), 1.0, g_j.data());
    expect_true("deferred adj zero lp bits match JIT",
                std::memcmp(&lp_i, &lp_j, sizeof(double)) == 0);
    expect_true(
        "deferred adj zero grad bits match JIT",
        std::memcmp(g_i.data(), g_j.data(), pt.size() * sizeof(double)) == 0);
  }
}

void test_block_for_fail_lane() {
  // stanli-hqn.30: when a lane fails (Reject) mid-block in exec_block_for,
  // later lanes' TargetAdd terms must NOT be added to frame.lp, while pre-fail
  // TargetAdd terms of earlier lanes (and the failing lane itself) ARE added,
  // matching scalar trip-order and JIT semantics bit-for-bit.
  auto run_case = [&](const char* label, bool target_before_reject,
                      double expected_lp) {
    auto M = std::make_unique<Model>();
    Builder b(M->m);
    M->lp = b.begin_function(FunctionRole::LogProb);
    const ValueId x = b.param(Type::scalar());
    b.for_loop(b.constant_i32(0), b.constant_i32(15), {},
               [&](ValueId iv, const std::vector<ValueId>&) {
                 const ValueId fi = b.cast(CastOp::ToF64, iv);
                 if (target_before_reject) {
                   b.target_add(b.binary(BinaryOp::Add, b.constant(10.0), fi));
                 }
                 const ValueId bad = b.cmp(CmpOp::Eq, iv, b.constant_i32(5));
                 b.if_else(
                     bad,
                     [&] {
                       b.reject("lane 5 reject", {x});
                       return std::vector<ValueId>{};
                     },
                     [&] { return std::vector<ValueId>{}; });
                 b.target_add(b.binary(BinaryOp::Add, b.constant(100.0), fi));
                 return std::vector<ValueId>{};
               });
    for (OpId oi : M->m.region(M->m.functions[M->lp].body).ops)
      if (M->m.op(oi).kind == OpKind::For) M->m.or_op_law(oi, kForBlock);
    M->ad = build_reverse_ad(M->m, M->lp);
    lower_to_core(M->m);

    auto r_interp = runner(*M);
    const double pt = 1.0;
    expect_true(std::string(label) + " interp throws",
                throws<std::domain_error>([&] { r_interp->forward(&pt); },
                                          "lane 5 reject"));
    const double lp_i = r_interp->frame().lp;
    expect_true(std::string(label) + " interp lp matches expected (" +
                    std::to_string(lp_i) + " vs " +
                    std::to_string(expected_lp) + ")",
                std::memcmp(&lp_i, &expected_lp, sizeof(double)) == 0);

    if (jit_available()) {
      JitPolicy pol;
      pol.mode = JitMode::Force;
      JitEntries e;
      e.fwd = M->ad.fwd_fn;
      e.bwd = M->ad.bwd_fn;
      auto code = JitRunner::compile(M->m, e, pol, label);
      expect_true(std::string(label) + " JIT compiles",
                  code && code->compiled());
      auto r_jit = runner(*M);
      r_jit->set_jit(code);
      expect_true(std::string(label) + " JIT throws",
                  throws<std::domain_error>([&] { r_jit->forward(&pt); },
                                            "lane 5 reject"));
      const double lp_j = r_jit->frame().lp;
      expect_true(std::string(label) + " interp lp bits match JIT (" +
                      std::to_string(lp_i) + " vs " + std::to_string(lp_j) +
                      ")",
                  std::memcmp(&lp_i, &lp_j, sizeof(double)) == 0);
    }
  };
  // Lanes 0..4 add 100+i -> 5*100 + 10 = 510.0; lanes 5..15 do not.
  run_case("block_fail_after_only", false, 510.0);
  // Lanes 0..4 add (10+i)+(100+i) = 570.0; lane 5 adds (10+5) = 15.0 before
  // rejecting; total = 585.0.
  run_case("block_fail_before_and_after", true, 585.0);

  // Must-Fix #11: failing lane after a block transcendental (log) must leave
  // bit-exact frame.lp across interpreter and JIT (cold scalar replay).
  {
    constexpr int N = 64;
    auto M = std::make_unique<Model>();
    Builder b(M->m);
    M->lp = b.begin_function(FunctionRole::LogProb);
    const ValueId x = b.param(Type::vec(N));
    b.for_loop(b.constant_i32(0), b.constant_i32(N - 1), {},
               [&](ValueId iv, const std::vector<ValueId>&) {
                 const ValueId xi = b.extract(x, {iv});
                 const ValueId bad = b.cmp(CmpOp::Eq, iv, b.constant_i32(3));
                 b.if_else(
                     bad,
                     [&] {
                       b.reject("lane 3 log reject", {xi});
                       return std::vector<ValueId>{};
                     },
                     [&] { return std::vector<ValueId>{}; });
                 b.target_add(b.unary(UnaryOp::Log, xi));
                 return std::vector<ValueId>{};
               });
    for (OpId oi : M->m.region(M->m.functions[M->lp].body).ops)
      if (M->m.op(oi).kind == OpKind::For) M->m.or_op_law(oi, kForBlock);
    M->ad = build_reverse_ad(M->m, M->lp);
    lower_to_core(M->m);

    std::vector<double> pt(N);
    for (int k = 0; k < N; ++k) pt[k] = 0.37 + 0.13 * k;
    auto r_interp = runner(*M);
    expect_true("block_fail_after_log interp throws",
                throws<std::domain_error>([&] { r_interp->forward(pt.data()); },
                                          "lane 3 log reject"));
    const double lp_i = r_interp->frame().lp;
    const double expected = std::log(pt[0]) + std::log(pt[1]) + std::log(pt[2]);
    expect_true("block_fail_after_log interp matches scalar libm",
                std::memcmp(&lp_i, &expected, sizeof(double)) == 0);
    if (jit_available()) {
      JitPolicy pol;
      pol.mode = JitMode::Force;
      JitEntries e;
      e.fwd = M->ad.fwd_fn;
      e.bwd = M->ad.bwd_fn;
      auto code = JitRunner::compile(M->m, e, pol, "block_fail_after_log");
      expect_true("block_fail_after_log JIT compiles",
                  code && code->compiled());
      auto r_jit = runner(*M);
      r_jit->set_jit(code);
      expect_true("block_fail_after_log JIT throws",
                  throws<std::domain_error>([&] { r_jit->forward(pt.data()); },
                                            "lane 3 log reject"));
      const double lp_j = r_jit->frame().lp;
      expect_true("block_fail_after_log interp==JIT bits",
                  std::memcmp(&lp_i, &lp_j, sizeof(double)) == 0);
    }
  }
}

// Loops with constant bounds: the C++ JIT writes fewer than kMinBlockTrips
// trips as copies of the body, decides a block loop's entry checks while it
// compiles, and writes the trips after the last block as copies too. Each
// engine must give the interpreter's bits: the log density, the gradient,
// and where a Reject stops the loop (in a copy, in the block, in the tail).
void test_const_trip_loops() {
  // A joint model runs its gradient as one function (fwdbwd_fn), whose
  // block loops have no tape; others run fwd_fn, then bwd_fn.
  const auto grad = [](InterpRunner& r, const Model& M,
                       const std::vector<double>& pt, double* lp) {
    if (M.ad.fwdbwd_fn == kNone) return gradient(r, pt, lp);
    std::vector<double> g(pt.size());
    *lp = r.gradient(pt.data(), 1.0, g.data());
    return g;
  };
  // Returns how many loops the C++ JIT wrote as copies (-1: no JIT).
  const auto check = [&](const std::string& tag, const Model& M,
                         const std::vector<double>& pt, bool fails) {
    int unrolled = -1;
    auto r_i = runner(M);
    double lp_i = 0;
    std::vector<double> g_i;
    if (fails) {
      expect_true(tag + " interp throws",
                  throws<std::domain_error>([&] { grad(*r_i, M, pt, &lp_i); },
                                            "const trip reject"));
      lp_i = r_i->frame().lp;
    } else {
      g_i = grad(*r_i, M, pt, &lp_i);
    }
    if (!jit_available()) return unrolled;
    {
      const std::string who = tag + " jit";
      JitPolicy pol;
      pol.mode = JitMode::Force;
      pol.stats = true;
      JitEntries e;
      if (M.ad.fwdbwd_fn != kNone) {
        e.fwd = M.ad.fwdbwd_fn;
      } else {
        e.fwd = M.ad.fwd_fn;
        e.bwd = M.ad.bwd_fn;
      }
      std::string diag;
      set_diagnostic_sink(
          [&](const char* text, std::size_t len) { diag.append(text, len); });
      auto code = JitRunner::compile(M.m, e, pol, who);
      set_diagnostic_sink(nullptr);
      const size_t at = diag.find("unrolled_loops=");
      if (at != std::string::npos) unrolled = std::atoi(diag.c_str() + at + 15);
      expect_true(who + " compiles", code && code->compiled());
      if (!code || !code->compiled()) return unrolled;
      expect_true(who + " runs native", code->runs_native(e.fwd));
      auto r_j = runner(M);
      r_j->set_jit(code);
      double lp_j = 0;
      if (fails) {
        expect_true(who + " throws",
                    throws<std::domain_error>([&] { grad(*r_j, M, pt, &lp_j); },
                                              "const trip reject"));
        expect_true(who + " lp at the reject",
                    same_bits(r_j->frame().lp, lp_i));
        return unrolled;
      }
      const std::vector<double> g_j = grad(*r_j, M, pt, &lp_j);
      expect_true(who + " lp", same_bits(lp_j, lp_i));
      bool same = g_j.size() == g_i.size();
      for (size_t k = 0; same && k < g_i.size(); ++k)
        same = same_bits(g_j[k], g_i[k]);
      expect_true(who + " gradient", same);
    }
    return unrolled;
  };
  // x[k] cycles through values below and above 1, so both arms of the
  // Select run in every loop.
  const auto point = [](int n, int fail_at) {
    std::vector<double> pt{0.7};
    for (int k = 0; k < n; ++k) pt.push_back(0.3 + 0.25 * (k % 5));
    if (fail_at >= 0) pt[(size_t)fail_at + 1] = -1.0;
    return pt;
  };

  // 1. A FOR_BLOCK loop with a Select, a Reject, an indexed adjoint (x[i]),
  //    a shadow write (mu) and a target term computed before the loop.
  //    4..8 trips run as the plain loop (the body is too large to copy);
  //    9, 40 and 42 run as one block, and 9 and 42 have a tail (1 and 2
  //    trips) written as copies.
  for (const int n : {4, 5, 6, 7, 8, 9, 40, 42}) {
    auto M = std::make_unique<Model>();
    Builder b(M->m);
    M->lp = b.begin_function(FunctionRole::LogProb);
    const ValueId mu = b.param(Type::scalar());
    const ValueId x = b.param(Type::vec(n));
    const ValueId mm = b.binary(BinaryOp::Mul, mu, mu);
    b.for_loop(b.constant_i32(0), b.constant_i32(n - 1), {},
               [&](ValueId iv, const std::vector<ValueId>&) {
                 b.target_add(mm);
                 const ValueId xi = b.extract(x, {iv});
                 const ValueId big = b.cmp(CmpOp::Gt, xi, b.constant(1.0));
                 const ValueId s =
                     b.select(big, b.binary(BinaryOp::Mul, xi, mu), mu);
                 const ValueId bad = b.cmp(CmpOp::Lt, xi, b.constant(0.0));
                 b.if_else(
                     bad,
                     [&] {
                       b.reject("const trip reject", {xi});
                       return std::vector<ValueId>{};
                     },
                     [&] { return std::vector<ValueId>{}; });
                 b.target_add(b.unary(UnaryOp::Log, xi));
                 b.target_add(b.binary(BinaryOp::Mul, s, mu));
                 return std::vector<ValueId>{};
               });
    for (OpId oi : M->m.region(M->m.functions[M->lp].body).ops)
      if (M->m.op(oi).kind == OpKind::For) M->m.or_op_law(oi, kForBlock);
    AdOptions jopt;
    jopt.joint = true;
    M->ad = build_reverse_ad(M->m, M->lp, jopt);
    lower_to_core(M->m);
    bool block = false;
    for (OpId oi : M->m.region(M->m.functions[M->ad.fwdbwd_fn].body).ops)
      block |=
          M->m.op(oi).kind == OpKind::For && (M->m.op(oi).law & kForBlock) != 0;
    const std::string tag = "const_trip block n=" + std::to_string(n);
    expect_true(tag + " stays a block loop", block);
    check(tag, *M, point(n, -1), false);
    for (const int fail_at : {1, n / 2, n - 1})
      check(tag + " reject at " + std::to_string(fail_at), *M,
            point(n, fail_at), true);
  }

  // 2. Plain loops with a carried value, one nested in another: the copies
  //    pass the carried value on, and the inner loop runs in each copy of
  //    the outer one.
  for (const int n : {1, 3, 8}) {
    auto M = make([&](Builder& b) {
      const ValueId mu = b.param(Type::scalar());
      const ValueId x = b.param(Type::vec(n));
      const auto acc = b.for_loop(
          b.constant_i32(0), b.constant_i32(n - 1), {b.constant(0.0)},
          [&](ValueId iv, const std::vector<ValueId>& c) {
            const ValueId xi = b.extract(x, {iv});
            const ValueId bad = b.cmp(CmpOp::Lt, xi, b.constant(0.0));
            b.if_else(
                bad,
                [&] {
                  b.reject("const trip reject", {xi});
                  return std::vector<ValueId>{};
                },
                [&] { return std::vector<ValueId>{}; });
            const auto in =
                b.for_loop(b.constant_i32(1), b.constant_i32(2), {c[0]},
                           [&](ValueId j, const std::vector<ValueId>& d) {
                             const ValueId fj = b.cast(CastOp::ToF64, j);
                             return std::vector<ValueId>{b.fma(
                                 b.binary(BinaryOp::Mul, xi, fj), mu, d[0])};
                           });
            return std::vector<ValueId>{
                b.binary(BinaryOp::Add, in[0], b.unary(UnaryOp::Log, xi))};
          });
      b.target_add(acc[0]);
    });
    const std::string tag = "const_trip carried n=" + std::to_string(n);
    const int u = check(tag, *M, point(n, -1), false);
    expect_true(tag + " some loops become copies", u < 0 || u >= 1);
    check(tag + " reject", *M, point(n, n - 1), true);
  }
}

// Chunk-reduce block loops whose sums run in registers (the C++ JIT's
// chunk_run): an indexed adjoint into a parameter vector (scattered in the
// loop when no lane can fail, after the chunk commit otherwise), up to
// three scalar shadows next to the target (16 accumulators at W = 2), a
// Select,
// and a Reject that fires inside a block. A chunk whose combine overflows
// commits lane by lane and must not scatter twice; a failing lane replays
// its block from the first lane. Each JIT must give the interpreter's bits.
void test_block_chunk_in_registers() {
  constexpr int N = 256;
  const double big = 0.75 * std::numeric_limits<double>::max();
  for (const bool guard : {false, true}) {
    auto M = make(
        [&](Builder& b) {
          const ValueId theta = b.param(Type::scalar());
          const ValueId phi = b.param(Type::scalar());
          const ValueId psi = b.param(Type::scalar());
          const ValueId lim = b.param(Type::scalar());
          const ValueId x = b.param(Type::vec(N));
          b.for_loop(
              b.constant_i32(0), b.constant_i32(N - 1), {},
              [&](ValueId iv, const std::vector<ValueId>&) {
                const ValueId xi = b.extract(x, {iv});
                if (guard) {
                  const ValueId i1 =
                      b.binary(BinaryOp::Add, b.cast(CastOp::ToF64, iv),
                               b.constant(1.0));
                  b.if_else(
                      b.cmp(CmpOp::Gt, i1, lim),
                      [&] {
                        b.reject("chunk reject", {xi});
                        return std::vector<ValueId>{};
                      },
                      [&] { return std::vector<ValueId>{}; });
                }
                const ValueId low = b.cmp(CmpOp::Lt, xi, b.constant(2.0));
                // With the guard, its invariants leave room for one shadow
                // fewer (12 accumulators).
                const ValueId d =
                    b.binary(BinaryOp::Sub, xi, guard ? b.constant(0.5) : psi);
                b.target_add(b.binary(
                    BinaryOp::Add,
                    b.select(low, b.binary(BinaryOp::Mul, xi, theta), phi),
                    b.binary(BinaryOp::Mul, d, d)));
                return std::vector<ValueId>{};
              });
          Module& m = b.module();
          for (OpId oi : m.region(m.functions.back().body).ops)
            if (m.op(oi).kind == OpKind::For) m.or_op_law(oi, kForBlock);
        },
        [] {
          AdOptions o;
          o.joint = true;
          return o;
        }());
    bool chunk = false;
    for (OpId oi : M->m.region(M->m.functions[M->ad.fwdbwd_fn].body).ops)
      chunk |= M->m.op(oi).kind == OpKind::For &&
               (M->m.op(oi).law & kForChunkReduce) != 0;
    const std::string tag =
        std::string("chunk_regs guard=") + (guard ? "1" : "0");
    expect_true(tag + " is a chunk-reduce block loop", chunk);

    // Point: theta, phi, psi, lim, then x. Pattern 0 is finite. Pattern 1
    // puts +-big at lanes 64, 65, 72 and 73, so their terms are infinite.
    // Pattern 2 keeps every other lane off the theta branch and gives those
    // four lanes xi * theta = +-big: the first accumulator of chunk 1 (lanes
    // 64 and 72) overflows to +inf and the second (65 and 73) to -inf, while
    // the interpreter's lane order cancels them to a finite sum.
    const auto point = [&](int pattern, double limit) {
      std::vector<double> pt{pattern == 2 ? big / 1.5 : 1.25, -0.5, 0.375,
                             limit};
      for (int k = 0; k < N; ++k)
        pt.push_back((pattern == 2 ? 2.3 : 0.3) + 0.25 * (k % 9));
      if (pattern != 0) {
        const double v = pattern == 1 ? big : 1.5;
        pt[4 + 64] = v;
        pt[4 + 65] = -v;
        pt[4 + 72] = v;
        pt[4 + 73] = -v;
      }
      return pt;
    };
    struct Case {
      std::string name;
      std::vector<double> pt;
      bool fails;
    };
    std::vector<Case> cases{{"finite", point(0, 1e9), false},
                            {"overflow", point(1, 1e9), false},
                            {"cancel", point(2, 1e9), false}};
    if (guard)
      for (const double at : {63.5, 100.5, 200.5})
        cases.push_back(
            {"reject after " + std::to_string((int)at), point(0, at), true});
    for (const Case& c : cases) {
      const std::string ct = tag + " " + c.name;
      // The gradient and the error message (empty when it does not throw).
      // gradient() copies nothing out when it throws, so after a reject the
      // gradient is the function's adjoint cells as the reject left them.
      const int64_t n_adj = M->m.functions[M->ad.fwdbwd_fn].n_adj;
      const auto grad = [&](InterpRunner& r, double* lp, std::string* err) {
        std::vector<double> g(c.pt.size(), 0.0);
        err->clear();
        try {
          *lp = r.gradient(c.pt.data(), 1.0, g.data());
        } catch (const std::domain_error& ex) {
          *err = ex.what();
          *lp = r.frame().lp;
          g.assign(r.frame().adj, r.frame().adj + n_adj);
        }
        return g;
      };
      const auto same_vec = [](const std::vector<double>& a,
                               const std::vector<double>& b) {
        bool same = a.size() == b.size();
        for (size_t k = 0; same && k < a.size(); ++k)
          same = same_bits(a[k], b[k]);
        return same;
      };
      auto r_i = runner(*M);
      double lp_i = 0;
      std::string err_i;
      const std::vector<double> g_i = grad(*r_i, &lp_i, &err_i);
      expect_true(ct + " interp throws iff the case fails",
                  (err_i.find("chunk reject") != std::string::npos) == c.fails);
      if (c.name == "cancel")
        expect_true(ct + " interp lp is finite", std::isfinite(lp_i));
      if (!jit_available()) continue;
      {
        const std::string who = ct + " jit";
        JitPolicy pol;
        pol.mode = JitMode::Force;
        JitEntries e;
        e.fwd = M->ad.fwdbwd_fn;
        auto code = JitRunner::compile(M->m, e, pol, who);
        expect_true(who + " compiles", code && code->compiled());
        if (!code || !code->compiled()) continue;
        expect_true(who + " runs native", code->runs_native(e.fwd));
        auto r_j = runner(*M);
        r_j->set_jit(code);
        double lp_j = 0;
        std::string err_j;
        const std::vector<double> g_j = grad(*r_j, &lp_j, &err_j);
        expect_true(who + " error message", err_j == err_i);
        expect_true(who + " lp", same_bits(lp_j, lp_i));
        expect_true(who + " gradient", same_vec(g_j, g_i));
      }
    }
  }
}

// A chunk-reduce block loop whose target adds an invariant that no lane
// instruction reads (target += 1.25 every iteration) next to an indexed
// adjoint. The fused paths must read the invariant's value, not its bank
// tile, which setup does not fill when nothing else reads it.
void test_block_chunk_invariant_target() {
  constexpr int N = 256;
  auto M = make(
      [&](Builder& b) {
        const ValueId x = b.param(Type::vec(N));
        b.for_loop(b.constant_i32(0), b.constant_i32(N - 1), {},
                   [&](ValueId iv, const std::vector<ValueId>&) {
                     const ValueId xi = b.extract(x, {iv});
                     b.target_add(b.constant(1.25));
                     b.target_add(b.binary(BinaryOp::Mul, xi, xi));
                     return std::vector<ValueId>{};
                   });
        Module& m = b.module();
        for (OpId oi : m.region(m.functions.back().body).ops)
          if (m.op(oi).kind == OpKind::For) m.or_op_law(oi, kForBlock);
      },
      [] {
        AdOptions o;
        o.joint = true;
        return o;
      }());
  std::vector<double> pt(N);
  for (int k = 0; k < N; ++k) pt[(size_t)k] = 0.5 + 0.125 * (k % 5);
  auto r_i = runner(*M);
  std::vector<double> g_i(N);
  const double lp_i = r_i->gradient(pt.data(), 1.0, g_i.data());
  if (!jit_available()) return;
  {
    const std::string who = "chunk invariant target jit";
    JitPolicy pol;
    pol.mode = JitMode::Force;
    JitEntries e;
    e.fwd = M->ad.fwdbwd_fn;
    auto code = JitRunner::compile(M->m, e, pol, who);
    expect_true(who + " compiles", code && code->compiled());
    if (!code || !code->compiled()) return;
    auto r_j = runner(*M);
    r_j->set_jit(code);
    std::vector<double> g_j(N);
    const double lp_j = r_j->gradient(pt.data(), 1.0, g_j.data());
    expect_true(who + " lp", same_bits(lp_j, lp_i));
    bool same = true;
    for (int k = 0; same && k < N; ++k)
      same = same_bits(g_j[(size_t)k], g_i[(size_t)k]);
    expect_true(who + " gradient", same);
  }
}

// Adjoint rules that the C++ JIT's vector code runs inline rather than
// through a helper or the interpreter: pow over vectors (forward and
// pullback, with a zero base under each law, subnormal and overflowing
// results, a scalar base whose cell takes every element's term, and both
// operands active), compensated unary rules folded across a loop's trips,
// a compensated LogMix, and atan's
// pullback where x * x overflows. Each JIT must give the interpreter's
// bits, and the C++ JIT must run every adjoint op natively.
// Indices read from a Const table of ints (as preparation stores a data
// index): an index check that every table element passes can go, and any
// other table keeps its checks. lp = sum_k log(p[t[k]]) with a 0-based t,
// and sum_k log(p[c[k] - 1]) with a 1-based c that CheckIndex checks first
// (that check stays; the Sub hides the table from the Extract). A 0-based
// table with one element past the end, one below zero or one that is not
// an int, and a 1-based one with a 0 or an element past the end, must fail
// as the interpreter does, on every engine.
void test_table_read_ranges() {
  constexpr int kTrips = 70, kLen = 40;
  std::vector<double> fits(kTrips);
  for (int k = 0; k < kTrips; ++k) fits[k] = (k * 7) % kLen;
  std::vector<double> past = fits, neg = fits, half = fits, ones(kTrips), zero,
                      over;
  past[65] = kLen;
  neg[30] = -1;
  half[3] = 2.5;
  for (int k = 0; k < kTrips; ++k) ones[k] = fits[k] + 1;
  zero = ones;
  zero[10] = 0;
  over = ones;
  over[20] = kLen + 1;
  std::vector<double> p(kLen);
  for (int i = 0; i < kLen; ++i) p[i] = 0.5 + 0.01 * i;
  struct Out {
    std::vector<double> g;
    double lp = 0;
    std::string error;
  };
  const auto run = [&](const Model& M, bool jit) {
    Out o;
    try {
      auto r = runner(M);
      if (jit) {
        JitPolicy policy;
        policy.mode = JitMode::Force;
        JitEntries e;
        e.fwd = M.ad.fwd_fn;
        e.bwd = M.ad.bwd_fn;
        const auto code = JitRunner::compile(M.m, e, policy, "table reads");
        expect_true("table reads compiles", code->compiled());
        r->set_jit(code);
      }
      o.g = gradient(*r, p, &o.lp);
    } catch (const std::exception& x) {
      o.error = x.what();
    }
    return o;
  };
  for (const bool one_based : {false, true}) {
    for (const auto* entries :
         one_based
             ? std::vector<const std::vector<double>*>{&ones, &zero, &over}
             : std::vector<const std::vector<double>*>{&fits, &past, &neg,
                                                       &half}) {
      auto M = make([&](Builder& b) {
        const ValueId pv = b.param(Type::vec(kLen));
        const ValueId t = b.constant_vec(*entries);
        const auto out = b.for_loop(
            b.constant_i32(0), b.constant_i32(kTrips - 1), {b.constant(0.0)},
            [&](ValueId k, const std::vector<ValueId>& c) {
              ValueId at = b.extract(t, {k});
              if (one_based)
                at = b.binary(BinaryOp::ISub, b.check_index(at, kLen),
                              b.constant_i32(1));
              const ValueId l = b.unary(UnaryOp::Log, b.extract(pv, {at}));
              return std::vector<ValueId>{b.binary(BinaryOp::Add, c[0], l)};
            });
        b.target_add(out[0]);
      });
      const bool ok = entries == &fits || entries == &ones;
      const std::string tag = std::string("table reads ") +
                              (one_based ? "1-based " : "0-based ") +
                              (ok ? "in range" : "bad entry");
      const Out want = run(*M, false);
      expect_true(tag + " interpreter " + (ok ? "runs" : "fails"),
                  want.error.empty() == ok);
      if (!jit_available()) continue;
      {
        const Out got = run(*M, true);
        const std::string who = tag + " jit";
        expect_true(who + " same error: '" + got.error + "'",
                    got.error == want.error);
        bool same = got.g.size() == want.g.size() && same_bits(got.lp, want.lp);
        for (size_t k = 0; same && k < got.g.size(); ++k)
          same = same_bits(got.g[k], want.g[k]);
        expect_true(who + " same bits", !ok || same);
      }
    }
  }
}

// A loop carries an I32 value that is not an int: CheckIndex passes 1.5
// through (it checks the range only), and each trip adds ToI32 of it, which
// truncates to 1. The JITs carry an i32 shadow of the loop value; it must not
// stand for the double. 2^31 (in range for the extent) fails ToI32.
void test_loop_int_shadow_not_exact() {
  for (const double x : {1.5, 2.0, 2147483648.0}) {
    auto M = make([&](Builder& b) {
      const ValueId a = b.param(Type::scalar());
      const ValueId c = b.check_index(b.constant(x), 4294967295ll);
      const auto out = b.for_loop(
          b.constant_i32(0), b.constant_i32(69), {c, a},
          [&](ValueId, const std::vector<ValueId>& v) {
            const ValueId t =
                b.cast(CastOp::ToF64, b.cast(CastOp::ToI32, v[0]));
            return std::vector<ValueId>{v[0], b.binary(BinaryOp::Add, v[1], t)};
          });
      b.target_add(out[1]);
    });
    const std::string tag = "loop int shadow x=" + std::to_string(x);
    struct Out {
      double lp = 0;
      std::vector<double> g;
      std::string error;
    };
    const auto run = [&](bool jit) {
      Out o;
      try {
        auto r = runner(*M);
        if (jit) {
          JitPolicy policy;
          policy.mode = JitMode::Force;
          JitEntries e;
          e.fwd = M->ad.fwd_fn;
          e.bwd = M->ad.bwd_fn;
          const auto code = JitRunner::compile(M->m, e, policy, tag);
          expect_true(tag + " compiles", code->compiled());
          r->set_jit(code);
        }
        o.g = gradient(*r, {0.25}, &o.lp);
      } catch (const std::exception& ex) {
        o.error = ex.what();
      }
      return o;
    };
    const Out want = run(false);
    if (x == 1.5) expect_eq(tag + " interpreter lp", want.lp, 70.25);
    if (!jit_available()) continue;
    {
      const Out got = run(true);
      const std::string who = tag + " jit";
      expect_true(
          who + " same error: '" + got.error + "' vs '" + want.error + "'",
          got.error == want.error);
      expect_true(who + " same lp", same_bits(got.lp, want.lp));
    }
  }
}

void test_cpp_jit_inline_rules() {
  constexpr int N = 24;
  constexpr int T = 300;  // loop trips: past kFoldMinTerms, so folds compensate
  const double inf = std::numeric_limits<double>::infinity();
  const double nan = std::numeric_limits<double>::quiet_NaN();
  // Exponents, as data: the special cases of pow_rule's zero base, 0, 1,
  // 2 and fractions. At the edge point, 1e-200^2 underflows to 0 and
  // 0.7^2100 is subnormal, so pow_rule takes its subnormal branch.
  std::vector<double> ex;
  for (int k = 0; k < N; ++k) {
    static const double e[] = {1.0, -1.0, -2.0, -0.5, 0.0,  2.0,
                               0.5, 3.7,  2.0,  2100, -3.0, 1.0};
    ex.push_back(e[k % 12]);
  }
  std::vector<double> w_d(T);
  for (int i = 0; i < T; ++i) w_d[(size_t)i] = 0.25 + 0.5 * std::sin(0.1 * i);
  const UnaryOp unary_ops[] = {UnaryOp::Neg,    UnaryOp::Exp,  UnaryOp::Log,
                               UnaryOp::Square, UnaryOp::Sqrt, UnaryOp::Atan};
  constexpr int kU = 6;
  // Parameters: lam, z[kU], th, la, lb, q, then v[3][N] (one per law), u[N]
  // and w[N]. Each pow has its own operands, so a small partial is not
  // lost in a sum with another op's.
  const auto make_model = [&](bool joint) {
    AdOptions opt;
    opt.joint = joint;
    return make(
        [&](Builder& b) {
          const ValueId lam = b.param(Type::scalar());
          std::vector<ValueId> z;
          for (int k = 0; k < kU; ++k) z.push_back(b.param(Type::scalar()));
          const ValueId th = b.param(Type::scalar());
          const ValueId la = b.param(Type::scalar());
          const ValueId lb = b.param(Type::scalar());
          const ValueId q = b.param(Type::scalar());
          ValueId v[3];
          for (ValueId& vk : v) vk = b.param(Type::vec(N));
          const ValueId u = b.param(Type::vec(N));
          const ValueId w = b.param(Type::vec(N));
          const ValueId xd = b.constant_vec(ex);
          const ValueId wd = b.constant_vec(w_d);
          const auto sum = [&](ValueId x) {
            return b.reduce(ReduceOp::Sum, x);
          };
          // pow over vectors: a vector base and data exponents under each
          // zero-base law, a scalar base, and both operands active.
          const uint8_t laws[3] = {kPowZeroBaseGuarded, kPowZeroBaseScalar,
                                   kPowZeroBaseMatrix};
          for (int k = 0; k < 3; ++k)
            b.target_add(sum(b.binary(BinaryOp::Pow, v[k], xd, laws[k])));
          b.target_add(sum(b.binary(BinaryOp::Pow, lam, xd)));
          b.target_add(sum(b.binary(BinaryOp::Pow, u, w)));
          // atan's pullback, not compensated.
          b.target_add(b.unary(UnaryOp::Atan, q));
          b.for_loop(
              b.constant_i32(0), b.constant_i32(T - 1), {},
              [&](ValueId iv, const std::vector<ValueId>&) {
                const ValueId wi = b.extract(wd, {iv});
                // Compensated unary rules (into scalar cells: the AD
                // hoists a vector one out of the loop).
                for (int k = 0; k < kU; ++k)
                  b.target_add(b.binary(
                      BinaryOp::Mul, b.unary(unary_ops[k], z[(size_t)k]), wi));
                // ... and into a vector cell.
                // A compensated LogMix into three scalar cells.
                b.target_add(b.binary(
                    BinaryOp::Mul,
                    b.emit1(OpKind::Ternary, (uint16_t)TernaryOp::LogMix,
                            {th, la, lb}, Type::scalar()),
                    wi));
                return std::vector<ValueId>{};
              });
        },
        opt);
  };
  // Point: lam, z[6], th, la, lb, q, v[3][N], u[N], w[N].
  const auto point = [&](bool edge) {
    std::vector<double> pt{0.8, 0.3,  0.4,  1.7,  -0.6, 2.5,
                           0.9, 0.35, -0.4, -1.2, 0.7};
    if (edge) {
      pt[0] = 0.0;     // lam: a zero scalar base
      pt[5] = 0.0;     // sqrt(0): the rule adds nothing
      pt[10] = 1e160;  // atan: x * x overflows, s / x / x is subnormal
      pt[3] = 0.0;     // log(0)
    }
    static const double vb[] = {0.0, -0.0, 1e-310, 0.5, -1.5, 2.0,
                                0.9, 3.0,  1e-200, 0.7, 1.25, 0.6};
    for (int rep = 0; rep < 4; ++rep)  // v[0..2], then w
      for (int k = 0; k < N; ++k) {
        double x = vb[k % 12];
        if (!edge && x <= 1e-100 && x >= -1e-100) x = 0.4 + 0.01 * k;
        if (!edge && x < 0) x = -x;
        pt.push_back(x);
      }
    std::vector<double> uk;
    for (int k = 0; k < N; ++k)
      uk.push_back(edge && k == 7 ? inf
                                  : (edge && k == 9 ? nan : 0.3 + 0.1 * k));
    pt.insert(pt.end() - N, uk.begin(), uk.end());
    return pt;
  };
  for (const bool joint : {false, true}) {
    auto M = make_model(joint);
    const auto grad = [&](InterpRunner& r, const std::vector<double>& pt,
                          double* lp) {
      if (M->ad.fwdbwd_fn == kNone) return gradient(r, pt, lp);
      std::vector<double> g(pt.size());
      *lp = r.gradient(pt.data(), 1.0, g.data());
      return g;
    };
    int comp_unary = 0, comp_mix = 0;
    const Function& f = M->m.functions[joint ? M->ad.fwdbwd_fn : M->ad.bwd_fn];
    std::function<void(RegionId)> scan = [&](RegionId rg) {
      for (OpId oi : M->m.region(rg).ops) {
        const ir::Op op = M->m.op(oi);
        if (op.kind == OpKind::AdjAccum && (op.flags & kCompensated)) {
          comp_unary += (AdjMode)op.sub == AdjMode::UnaryRule;
          comp_mix += (AdjMode)op.sub == AdjMode::TernaryRule &&
                      (TernaryOp)(op.aux & 0xFFFFu) == TernaryOp::LogMix;
        }
        for (int r = 0; r < op.n_regions; ++r) scan(op.region_id(r));
      }
    };
    scan(f.body);
    const std::string tag =
        std::string("inline_rules joint=") + (joint ? "1" : "0");
    expect_true(
        tag + " compensated unary rules (" + std::to_string(comp_unary) + ")",
        comp_unary >= kU);
    expect_true(
        tag + " a compensated LogMix (" + std::to_string(comp_mix) + ")",
        comp_mix >= 1);
    for (const bool edge : {false, true}) {
      const std::string ct = tag + (edge ? " edge" : " normal");
      const std::vector<double> pt = point(edge);
      auto r_i = runner(*M);
      double lp_i = 0;
      const std::vector<double> g_i = grad(*r_i, pt, &lp_i);
      if (!jit_available()) continue;
      {
        const std::string who = ct + " jit";
        JitPolicy pol;
        pol.mode = JitMode::Force;
        pol.stats = true;
        JitEntries e;
        if (M->ad.fwdbwd_fn != kNone) {
          e.fwd = M->ad.fwdbwd_fn;
        } else {
          e.fwd = M->ad.fwd_fn;
          e.bwd = M->ad.bwd_fn;
        }
        std::string diag;
        set_diagnostic_sink(
            [&](const char* text, std::size_t len) { diag.append(text, len); });
        auto code = JitRunner::compile(M->m, e, pol, who);
        set_diagnostic_sink(nullptr);
        expect_true(who + " compiles", code && code->compiled());
        if (!code || !code->compiled()) continue;
        expect_true(who + " runs every adjoint op natively (" + diag + ")",
                    diag.find("cppjit") != std::string::npos &&
                        diag.find("AdjAccum") == std::string::npos);
        auto r_j = runner(*M);
        r_j->set_jit(code);
        double lp_j = 0;
        const std::vector<double> g_j = grad(*r_j, pt, &lp_j);
        expect_true(who + " lp", same_bits(lp_j, lp_i) || both_nan(lp_j, lp_i));
        bool same = g_j.size() == g_i.size();
        for (size_t k = 0; same && k < g_i.size(); ++k)
          same = same_bits(g_j[k], g_i[k]) || both_nan(g_j[k], g_i[k]);
        expect_true(who + " gradient", same);
      }
    }
  }
}

// The tape's branch bits (kIfPushBit) and trip counts (kLoopPushTrip),
// which the C++ JIT pushes inline while the stack has room and through
// h_push_bit / h_push_trip when it is full. A runner's first gradient
// starts with empty stacks, so it grows them in the middle of each loop
// (more than 64 bits per loop); later gradients push into the old storage,
// whose words still hold the bits of the gradient before. The conditions
// are raw doubles (NaN, -0.0, +0.0, a subnormal, infinities: the bit is
// c != 0.0) and the loop counter (an exact int above 1). The second point
// flips every raw decision. Every engine must push the interpreter's bits
// and trips and give its lp and gradient, bit for bit; the C++ JIT is also
// run with STANLI_CPP_JIT_FORCE_SLOW, which sends every push to the helper.
void test_tape_push_bits_trips() {
  constexpr int N = 150;  // bit-pushing trips per If
  constexpr int M = 70;   // outer trips of the trip-pushing loops
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double inf = std::numeric_limits<double>::infinity();
  // Parameters: mu, then z[N], the raw conditions.
  const auto point = [&](bool flip) {
    static const double a[] = {nan, -0.0, 0.0, 1e-310, -inf, 2.5, -1.0, 0.0};
    std::vector<double> pt{flip ? 1.3 : 0.8};
    for (int k = 0; k < N; ++k) {
      const double x = a[(k * 5 + k / 8) % 8];
      const bool truthy = x != 0.0;
      if (!flip)
        pt.push_back(x);
      else if (truthy)
        pt.push_back(k % 2 ? 0.0 : -0.0);
      else
        pt.push_back(k % 3 == 0 ? nan : (k % 3 == 1 ? 4e-320 : inf));
    }
    return pt;
  };
  for (const bool joint : {false, true}) {
    AdOptions opt;
    opt.joint = joint;
    auto M_ = make(
        [&](Builder& b) {
          const ValueId mu = b.param(Type::scalar());
          const ValueId z = b.param(Type::vec(N));
          const auto acc = b.for_loop(
              b.constant_i32(0), b.constant_i32(N - 1), {b.constant(0.0)},
              [&](ValueId i, const std::vector<ValueId>& c) {
                const ValueId zi = b.extract(z, {i});
                const ValueId y1 = b.if_else(
                    zi,
                    [&] {
                      return std::vector<ValueId>{
                          b.binary(BinaryOp::Mul, mu, mu)};
                    },
                    [&] {
                      return std::vector<ValueId>{
                          b.binary(BinaryOp::Add, mu, b.constant(1.0))};
                    })[0];
                const ValueId y2 = b.if_else(
                    b.cast(CastOp::ToF64, i),
                    [&] {
                      return std::vector<ValueId>{b.unary(UnaryOp::Exp, mu)};
                    },
                    [&] {
                      return std::vector<ValueId>{
                          b.binary(BinaryOp::Mul, mu, b.constant(3.0))};
                    })[0];
                return std::vector<ValueId>{b.binary(
                    BinaryOp::Add, c[0], b.binary(BinaryOp::Add, y1, y2))};
              });
          b.target_add(acc[0]);
          b.for_loop(
              b.constant_i32(0), b.constant_i32(M - 1), {},
              [&](ValueId i, const std::vector<ValueId>&) {
                // A For loop whose bound varies with the outer counter.
                b.for_loop(b.constant_i32(0), i, {},
                           [&](ValueId j, const std::vector<ValueId>&) {
                             b.target_add(b.binary(BinaryOp::Mul, mu,
                                                   b.cast(CastOp::ToF64, j)));
                             return std::vector<ValueId>{};
                           });
                // A For loop of 3 trips, which the C++ JIT unrolls. Its
                // bounds are defined in the outer loop, so it pushes too.
                b.for_loop(b.constant_i32(0), b.constant_i32(2), {},
                           [&](ValueId j, const std::vector<ValueId>&) {
                             b.target_add(b.binary(BinaryOp::Mul,
                                                   b.unary(UnaryOp::Exp, mu),
                                                   b.cast(CastOp::ToF64, j)));
                             return std::vector<ValueId>{};
                           });
                // A While loop of i trips.
                const ValueId lim = b.cast(CastOp::ToF64, i);
                const auto w = b.while_loop(
                    {b.constant(0.0), mu},
                    [&](const std::vector<ValueId>& c) {
                      return std::make_pair(b.cmp(CmpOp::Lt, c[0], lim), c);
                    },
                    [&](const std::vector<ValueId>& c) {
                      return std::vector<ValueId>{
                          b.binary(BinaryOp::Add, c[0], b.constant(1.0)),
                          b.binary(BinaryOp::Mul, c[1], b.constant(0.5))};
                    });
                b.target_add(w[1]);
                return std::vector<ValueId>{};
              });
        },
        opt);
    const std::string tag =
        std::string("push_bits_trips joint=") + (joint ? "1" : "0");
    int bit_ifs = 0, trip_fors = 0, trip_whiles = 0;
    const uint32_t fwd = joint ? M_->ad.fwdbwd_fn : M_->ad.fwd_fn;
    std::function<void(RegionId)> scan = [&](RegionId rg) {
      for (OpId oi : M_->m.region(rg).ops) {
        const ir::Op op = M_->m.op(oi);
        bit_ifs += op.kind == OpKind::If && (op.law & kIfPushBit);
        trip_fors += op.kind == OpKind::For && (op.law & kLoopPushTrip);
        trip_whiles += op.kind == OpKind::While && (op.law & kLoopPushTrip);
        for (int r = 0; r < op.n_regions; ++r) scan(op.region_id(r));
      }
    };
    scan(M_->m.functions[fwd].body);
    expect_true(tag + " two Ifs push bits (" + std::to_string(bit_ifs) + ")",
                bit_ifs == 2);
    // The joint sweep does not need the inner Fors' trip counts.
    expect_true(tag + " loops push trips (For " + std::to_string(trip_fors) +
                    ", While " + std::to_string(trip_whiles) + ")",
                trip_whiles == 1 && (joint || trip_fors == 2));

    // One gradient: lp, the gradient and (without joint, where the forward
    // leaves them on the tape) the pushed bits and trips.
    struct Run {
      double lp = 0;
      std::vector<double> g;
      int64_t bit_top = -1, trip_top = -1;
      std::vector<bool> bits;
      std::vector<int64_t> trips;
    };
    const auto run = [&](InterpRunner& r, const std::vector<double>& pt) {
      Run out;
      out.g.assign(pt.size(), 0.0);
      if (joint) {
        out.lp = r.gradient(pt.data(), 1.0, out.g.data());
        return out;
      }
      out.lp = r.forward(pt.data());
      const TapeArena& t = r.frame().tape;
      out.bit_top = t.bit_top;
      out.trip_top = t.trip_top;
      for (int64_t k = 0; k < t.bit_top; ++k) out.bits.push_back(t.bit_at(k));
      out.trips.assign(t.trips, t.trips + t.trip_top);
      r.backward(out.g.data());
      return out;
    };
    const std::vector<std::vector<double>> pts{point(false), point(true),
                                               point(false)};
    auto r_i = runner(*M_);
    std::vector<Run> want;
    for (const auto& pt : pts) want.push_back(run(*r_i, pt));
    if (!joint)
      expect_true(tag + " interp pushes " + std::to_string(want[0].bit_top) +
                      " bits, " + std::to_string(want[0].trip_top) + " trips",
                  want[0].bit_top == 2 * N && want[0].trip_top == 3 * M);
    if (!jit_available()) continue;
    struct Engine {
      const char* name;
      bool force_slow;
    };
    std::vector<Engine> engines{{"jit", false}};
#ifndef STANLI_NO_DEBUG_SWITCHES
    engines.push_back({"jit force_slow", true});
#else
    std::printf("  %s: jit force_slow needs STANLI_DEBUG_SWITCHES=ON\n",
                tag.c_str());
#endif
    for (const Engine& en : engines) {
      const std::string who = tag + " " + en.name;
      JitPolicy pol;
      pol.mode = JitMode::Force;
      pol.stats = true;
      JitEntries e;
      if (joint) {
        e.fwd = M_->ad.fwdbwd_fn;
      } else {
        e.fwd = M_->ad.fwd_fn;
        e.bwd = M_->ad.bwd_fn;
      }
      if (en.force_slow) test_setenv("STANLI_CPP_JIT_FORCE_SLOW", "1");
      std::string diag;
      set_diagnostic_sink(
          [&](const char* text, std::size_t len) { diag.append(text, len); });
      auto code = JitRunner::compile(M_->m, e, pol, who);
      set_diagnostic_sink(nullptr);
      if (en.force_slow) test_unsetenv("STANLI_CPP_JIT_FORCE_SLOW");
      expect_true(who + " compiles", code && code->compiled());
      if (!code || !code->compiled()) continue;
      expect_true(who + " runs natively", code->runs_native(e.fwd));
      // Every entry's stats line says fallback_ops=0.
      size_t lines = 0, zero = 0;
      for (size_t at = diag.find("fallback_ops="); at != std::string::npos;
           at = diag.find("fallback_ops=", at + 1)) {
        ++lines;
        zero += diag.compare(at, 15, "fallback_ops=0 ") == 0;
      }
      expect_true(who + " has no fallback op (" + diag + ")",
                  lines > 0 && zero == lines);
      // The 3-trip For pushes from the unrolled copies' code.
      if (!joint)
        expect_true(who + " unrolls a loop (" + diag + ")",
                    diag.find("unrolled_loops=") != std::string::npos &&
                        diag.find("unrolled_loops=0 ") == std::string::npos);
      auto r_j = runner(*M_);
      r_j->set_jit(code);
      for (size_t p = 0; p < pts.size(); ++p) {
        const std::string at = who + " point " + std::to_string(p);
        const Run got = run(*r_j, pts[p]);
        expect_true(at + " lp", same_bits(got.lp, want[p].lp));
        bool same = got.g.size() == want[p].g.size();
        for (size_t k = 0; same && k < got.g.size(); ++k)
          same = same_bits(got.g[k], want[p].g[k]);
        expect_true(at + " gradient", same);
        if (joint) continue;
        expect_true(at + " bit_top " + std::to_string(got.bit_top),
                    got.bit_top == want[p].bit_top);
        expect_true(at + " trip_top " + std::to_string(got.trip_top),
                    got.trip_top == want[p].trip_top);
        expect_true(at + " bits", got.bits == want[p].bits);
        expect_true(at + " trips", got.trips == want[p].trips);
      }
    }
  }
}

// The second review of the FOR_BLOCK SIMD schedules: the interpreter and the
// JIT must make the same block-math choice and keep the scalar loop's tape.
void test_block_simd_parity() {
  const auto mark_blocks = [](Model& M, uint32_t fn) {
    for (OpId oi : M.m.region(M.m.functions[fn].body).ops)
      if (M.m.op(oi).kind == OpKind::For) M.m.or_op_law(oi, kForBlock);
  };
  const auto jit_runner = [&](Model& M, uint32_t fwd, uint32_t bwd,
                              const char* label) {
    JitPolicy pol;
    pol.mode = JitMode::Force;
    JitEntries e;
    e.fwd = fwd;
    e.bwd = bwd;
    auto code = JitRunner::compile(M.m, e, pol, label);
    expect_true(std::string(label) + " JIT compiles", code && code->compiled());
    auto r = runner(M);
    r->set_jit(code);
    return r;
  };
  const auto same_bits = [](double a, double b) {
    return std::memcmp(&a, &b, sizeof(double)) == 0;
  };

  // 1. A branch bit pushed per trip (kIfPushBit) inside a block loop with
  //    block math: 130 trips push 130 bits, and a loop failing at trip 70
  //    pushes the scalar loop's 71 (the interpreter replays the failing
  //    block, dropping the bits the block pushed), in both engines.
  for (const int fail_at : {-1, 70}) {
    constexpr int N = 130;
    const std::string tag =
        std::string("push_bit_block ") + (fail_at < 0 ? "ok" : "fail");
    auto M = std::make_unique<Model>();
    Builder b(M->m);
    M->lp = b.begin_function(FunctionRole::LogProb);
    const ValueId mu = b.param(Type::scalar());
    const ValueId x = b.param(Type::vec(N));
    b.for_loop(
        b.constant_i32(0), b.constant_i32(N - 1), {},
        [&](ValueId iv, const std::vector<ValueId>&) {
          const ValueId xi = b.extract(x, {iv});
          const ValueId cond = b.cmp(CmpOp::Gt, xi, b.constant(1.0));
          const auto t = b.if_else(
              cond,
              [&] {
                return std::vector<ValueId>{b.binary(BinaryOp::Mul, xi, mu)};
              },
              [&] { return std::vector<ValueId>{mu}; });
          const ValueId bad = b.cmp(CmpOp::Lt, xi, b.constant(0.0));
          b.if_else(
              bad,
              [&] {
                b.reject("push_bit reject", {xi});
                return std::vector<ValueId>{};
              },
              [&] { return std::vector<ValueId>{}; });
          b.target_add(b.unary(UnaryOp::Log, t[0]));
          return std::vector<ValueId>{};
        });
    mark_blocks(*M, M->lp);
    M->ad = build_reverse_ad(M->m, M->lp);
    lower_to_core(M->m);
    // The forward loop's If keeps its branch for the reverse sweep.
    int pushes = 0;
    for (OpId oi : M->m.region(M->m.functions[M->ad.fwd_fn].body).ops) {
      const auto lo = M->m.op(oi);
      if (lo.kind != OpKind::For) continue;
      expect_true(tag + " loop is a block loop", (lo.law & kForBlock) != 0);
      for (OpId bi : M->m.region(lo, 0).ops) {
        const auto x_op = M->m.op(bi);
        if (x_op.kind == OpKind::If && x_op.n_out > 0) {
          M->m.or_op_law(bi, kIfPushBit);
          ++pushes;
        }
      }
    }
    expect_true(tag + " one value If pushes its bit", pushes == 1);

    std::vector<double> pt(N + 1);
    pt[0] = 0.7;
    for (int k = 0; k < N; ++k) pt[k + 1] = 0.5 + 0.0125 * k;
    if (fail_at >= 0) pt[fail_at + 1] = -1.0;
    const int64_t want = fail_at < 0 ? N : fail_at + 1;
    auto r_i = runner(*M);
    std::unique_ptr<InterpRunner> r_j;
    if (jit_available())
      r_j = jit_runner(*M, M->ad.fwd_fn, M->ad.bwd_fn, tag.c_str());
    for (InterpRunner* r : {r_i.get(), r_j.get()}) {
      if (!r) continue;
      const std::string who = tag + (r == r_i.get() ? " interp" : " JIT");
      if (fail_at < 0) {
        r->forward(pt.data());
      } else {
        expect_true(who + " throws",
                    throws<std::domain_error>([&] { r->forward(pt.data()); },
                                              "push_bit reject"));
      }
      expect_true(who + " bit_top " + std::to_string(r->frame().tape.bit_top),
                  r->frame().tape.bit_top == want);
    }
    if (r_j) {
      expect_true(tag + " interp lp bits == JIT",
                  same_bits(r_i->frame().lp, r_j->frame().lp));
      if (fail_at < 0) {
        std::vector<double> g_i(N + 1), g_j(N + 1);
        r_i->backward(g_i.data());
        r_j->backward(g_j.data());
        expect_true(tag + " grad bits == JIT",
                    std::memcmp(g_i.data(), g_j.data(),
                                g_i.size() * sizeof(double)) == 0);
      }
    }
  }

  // 2. Block math of a scalar from outside the loop: the interpreter takes
  //    scalar libm lane by lane, and the JIT must too (one call, broadcast),
  //    not stdlib::block_log on a broadcast tile.
  for (const UnaryOp u : {UnaryOp::Log, UnaryOp::Exp, UnaryOp::Log1p}) {
    constexpr int N = 64;
    const std::string tag =
        std::string("outer_scalar_block_math ") + unary_op_name(u);
    auto M = std::make_unique<Model>();
    Builder b(M->m);
    M->lp = b.begin_function(FunctionRole::LogProb);
    const ValueId s = b.param(Type::scalar(), true, false);
    const ValueId x = b.param(Type::vec(N), true, false);
    b.for_loop(b.constant_i32(0), b.constant_i32(N - 1), {},
               [&](ValueId iv, const std::vector<ValueId>&) {
                 // A lane-local log keeps the loop on the block-math path.
                 const ValueId xi = b.extract(x, {iv});
                 b.target_add(b.unary(UnaryOp::Log, xi));
                 b.target_add(b.unary(u, s));
                 return std::vector<ValueId>{};
               });
    mark_blocks(*M, M->lp);
    M->ad = build_reverse_ad(M->m, M->lp);
    lower_to_core(M->m);
    std::vector<double> pt(N + 1);
    pt[0] = 0.02096;
    for (int k = 0; k < N; ++k) pt[k + 1] = 0.37 + 0.13 * k;
    auto r_i = runner(*M);
    const double lp_i = r_i->forward(pt.data());
    if (jit_available()) {
      auto r_j = jit_runner(*M, M->ad.fwd_fn, M->ad.bwd_fn, tag.c_str());
      const double lp_j = r_j->forward(pt.data());
      expect_true(tag + " interp lp bits == JIT (" + std::to_string(lp_i) +
                      " vs " + std::to_string(lp_j) + ")",
                  same_bits(lp_i, lp_j));
    }
  }

  // 3. A fused forward+reverse block loop whose adjoints add to a scalar
  //    cell from outside the loop (an outer AdjAccum::Whole shadow) next to
  //    block math: both engines must choose block math alike.
  {
    constexpr int N = 128;
    auto M = std::make_unique<Model>();
    Builder b(M->m);
    M->lp = b.begin_function(FunctionRole::LogProb);
    const ValueId mu = b.param(Type::scalar());
    const ValueId x = b.param(Type::vec(N));
    b.for_loop(b.constant_i32(0), b.constant_i32(N - 1), {},
               [&](ValueId iv, const std::vector<ValueId>&) {
                 const ValueId xi = b.extract(x, {iv});
                 const ValueId l = b.unary(UnaryOp::Log, xi);
                 const ValueId m2 = b.cast(CastOp::ToF64, mu);
                 b.target_add(b.binary(BinaryOp::Add, l, m2));
                 return std::vector<ValueId>{};
               });
    mark_blocks(*M, M->lp);
    AdOptions jopt;
    jopt.joint = true;
    M->ad = build_reverse_ad(M->m, M->lp, jopt);
    lower_to_core(M->m);
    int outer_whole = 0;
    for (OpId oi : M->m.region(M->m.functions[M->ad.fwdbwd_fn].body).ops) {
      const auto lo = M->m.op(oi);
      if (lo.kind != OpKind::For || !(lo.law & kForBlock)) continue;
      const Region& body = M->m.region(lo, 0);
      std::vector<uint32_t> defined;
      for (ValueId a : body.args) defined.push_back(a.v);
      for (OpId bi : body.ops) {
        const auto y = M->m.op(bi);
        for (int k = 0; k < y.n_out; ++k) defined.push_back(M->m.out(y, k).v);
      }
      for (OpId bi : body.ops) {
        const auto y = M->m.op(bi);
        if (y.kind == OpKind::AdjAccum && (AdjMode)y.sub == AdjMode::Whole &&
            std::find(defined.begin(), defined.end(), M->m.in(y, 0).v) ==
                defined.end())
          ++outer_whole;
      }
    }
    expect_true("outer_whole_block_math has an outer AdjAccum::Whole",
                outer_whole > 0);
    std::vector<double> pt(N + 1);
    pt[0] = 0.0;
    for (int k = 0; k < N; ++k) pt[k + 1] = 0.02096;
    auto r_i = runner(*M);
    std::vector<double> g_i(N + 1), g_j(N + 1);
    const double lp_i = r_i->gradient(pt.data(), 1.0, g_i.data());
    if (jit_available()) {
      auto r_j = jit_runner(*M, M->ad.fwdbwd_fn, kNone, "outer_whole");
      const double lp_j = r_j->gradient(pt.data(), 1.0, g_j.data());
      expect_true("outer_whole_block_math interp lp bits == JIT (" +
                      std::to_string(lp_i) + " vs " + std::to_string(lp_j) +
                      ")",
                  same_bits(lp_i, lp_j));
      expect_true("outer_whole_block_math grad bits == JIT",
                  std::memcmp(g_i.data(), g_j.data(),
                              g_i.size() * sizeof(double)) == 0);
    }
  }

  // 4. R3 Must-Fix #1: when block math triggers a speculative failure (here
  //    indexing a 1-element vector with 2 * (log(x) != scalar_log_constant))
  //    but scalar replay succeeds, the interpreter must continue execution
  //    instead of returning failure with no stored exception.
  for (const int N : {64, 128}) {
    const std::string tag = "scalar_replay_succeeds N=" + std::to_string(N);
    auto M = std::make_unique<Model>();
    Builder b(M->m);
    M->lp = b.begin_function(FunctionRole::LogProb);
    const ValueId x = b.param(Type::vec(N), true, false);
    const ValueId a = b.param(Type::vec(1), true, false);
    const double scalar_log = unary_value_of<UnaryOp::Log>(0, 0.02096);
    b.for_loop(b.constant_i32(0), b.constant_i32(N - 1), {},
               [&](ValueId iv, const std::vector<ValueId>&) {
                 const ValueId xi = b.extract(x, {iv});
                 const ValueId lx = b.unary(UnaryOp::Log, xi);
                 const ValueId ne =
                     b.cmp(CmpOp::Ne, lx, b.constant(scalar_log));
                 const ValueId idx = b.binary(BinaryOp::Mul, b.constant(2.0),
                                              b.cast(CastOp::ToF64, ne));
                 const ValueId v = b.extract(a, {idx});
                 b.target_add(b.binary(BinaryOp::Add, v, lx));
                 return std::vector<ValueId>{};
               });
    mark_blocks(*M, M->lp);
    M->ad = build_reverse_ad(M->m, M->lp);
    lower_to_core(M->m);
    std::vector<double> pt(N + 1, 0.02096);
    pt[N] = 1.0;
    auto r_i = runner(*M);
    const double lp_i = r_i->forward(pt.data());
    if (jit_available()) {
      auto r_j = jit_runner(*M, M->ad.fwd_fn, M->ad.bwd_fn, tag.c_str());
      const double lp_j = r_j->forward(pt.data());
      expect_true(tag + " interp lp bits == JIT (" + std::to_string(lp_i) +
                      " vs " + std::to_string(lp_j) + ")",
                  same_bits(lp_i, lp_j));
    }
  }

  // 5. R3 Must-Fix #2: valid wrapped affine index (iv = INT_MIN..INT_MIN+63,
  //    IAdd(iv, INT_MIN) -> 0..63) alongside block math must select the exact
  //    same math schedule in interpreter and JIT.
  {
    constexpr int N = 64;
    auto M = std::make_unique<Model>();
    Builder b(M->m);
    M->lp = b.begin_function(FunctionRole::LogProb);
    const ValueId x = b.param(Type::vec(N), true, false);
    const int32_t imin = std::numeric_limits<int32_t>::min();
    b.for_loop(b.constant_i32(imin), b.constant_i32(imin + N - 1), {},
               [&](ValueId iv, const std::vector<ValueId>&) {
                 const ValueId idx =
                     b.binary(BinaryOp::IAdd, iv, b.constant_i32(imin));
                 const ValueId xi = b.extract(x, {idx});
                 b.target_add(b.unary(UnaryOp::Log, xi));
                 return std::vector<ValueId>{};
               });
    mark_blocks(*M, M->lp);
    M->ad = build_reverse_ad(M->m, M->lp);
    lower_to_core(M->m);
    std::vector<double> pt(N, 0.02096);
    auto r_i = runner(*M);
    const double lp_i = r_i->forward(pt.data());
    if (jit_available()) {
      auto r_j = jit_runner(*M, M->ad.fwd_fn, M->ad.bwd_fn, "wrapped_affine");
      const double lp_j = r_j->forward(pt.data());
      expect_true("wrapped_affine_block_math interp lp bits == JIT (" +
                      std::to_string(lp_i) + " vs " + std::to_string(lp_j) +
                      ")",
                  same_bits(lp_i, lp_j));
    }
  }

  // 6. R3 Must-Fix #3: false kCompensated SelectRoute targeting an outer cell
  //    with -0.0 adjoint and -0.0 compensation must preserve both -0.0 bits in
  //    both interpreter and JIT (reg-fused and SoA).
  for (const bool force_soa : {false, true}) {
    constexpr int N = 64;
    const std::string tag = std::string("select_route_comp_neg_zero soa=") +
                            (force_soa ? "1" : "0");
    Module m;
    Builder b(m);
    const uint32_t fn_idx = b.begin_function(FunctionRole::LogProb);
    const ValueId x = b.param(Type::vec(N));
    const ValueId acc = b.param(Type::scalar());
    const ValueId acc_comp = b.param(Type::scalar());
    const ValueId zero = b.constant(0.0);
    const ValueId one = b.constant(1.0);
    b.for_loop(b.constant_i32(0), b.constant_i32(N - 1), {},
               [&](ValueId iv, const std::vector<ValueId>&) {
                 if (force_soa) (void)b.unary(UnaryOp::Log, one);
                 const ValueId xi = b.extract(x, {iv});
                 const ValueId cond = b.cmp(CmpOp::Lt, xi, zero);
                 b.emit(OpKind::AdjAccum, (uint16_t)AdjMode::SelectRoute,
                        {acc, cond, xi}, {}, 1, 0, kCompensated);
                 return std::vector<ValueId>{};
               });
    for (OpId oi : m.region(m.functions[fn_idx].body).ops)
      if (m.op(oi).kind == OpKind::For) m.or_op_law(oi, kForBlock);
    Function& fn = m.functions[fn_idx];
    fn.val_to_adj_cell.assign(m.types.size(), kNone);
    fn.val_to_adj_cell[acc.v] = 0;
    fn.val_to_adj_cell[acc_comp.v] = 1;
    fn.adj_cell_offset = {0, 1};
    fn.comp_cell = {1, kNone};
    fn.n_adj_cells = 2;
    fn.n_adj = 2;
    layout_values(m);

    std::vector<double> vals_i((size_t)m.n_vals, 0.0);
    for (int k = 0; k < N; ++k)
      vals_i[(size_t)m.val_offset[x.v] + (size_t)k] = 1.0 + k;
    std::vector<double> adj_i(2, -0.0);
    IrFrame fi;
    fi.vals = vals_i.data();
    fi.n_vals = m.n_vals;
    fi.adj = adj_i.data();
    fi.n_adj = fn.n_adj;
    fi.pool = m.pool.data();
    expect_true(tag + " interp rc == 0", interpret(m, fn_idx, fi) == 0);
    expect_true(tag + " interp adj == -0.0", same_bits(adj_i[0], -0.0));
    expect_true(tag + " interp comp == -0.0", same_bits(adj_i[1], -0.0));

    if (jit_available()) {
      JitPolicy pol;
      pol.mode = JitMode::Force;
      JitEntries e;
      e.fwd = fn_idx;
      auto code = JitRunner::compile(m, e, pol, tag.c_str());
      expect_true(tag + " JIT compiles", code && code->compiled());
      std::vector<double> vals_j = vals_i;
      std::vector<double> adj_j(2, -0.0);
      IrFrame fj;
      fj.vals = vals_j.data();
      fj.n_vals = m.n_vals;
      fj.adj = adj_j.data();
      fj.n_adj = fn.n_adj;
      fj.pool = m.pool.data();
      expect_true(tag + " JIT rc == 0", code->run(m, fn_idx, fj) == 0);
      expect_true(tag + " JIT adj == -0.0", same_bits(adj_j[0], -0.0));
      expect_true(tag + " JIT comp == -0.0", same_bits(adj_j[1], -0.0));
    }
  }

  // 7. R3 Should-Fix: outer kAdjOverwrite of 1 over 64 trips starting at 5
  //    must leave 1 (not 69) in both interpreter and JIT.
  {
    constexpr int N = 64;
    Module m;
    Builder b(m);
    const uint32_t fn_idx = b.begin_function(FunctionRole::LogProb);
    const ValueId acc = b.param(Type::scalar());
    const ValueId one = b.constant(1.0);
    b.for_loop(b.constant_i32(0), b.constant_i32(N - 1), {},
               [&](ValueId, const std::vector<ValueId>&) {
                 b.emit(OpKind::AdjAccum, (uint16_t)AdjMode::Whole, {acc, one},
                        {}, 0, 0, kAdjOverwrite);
                 return std::vector<ValueId>{};
               });
    for (OpId oi : m.region(m.functions[fn_idx].body).ops)
      if (m.op(oi).kind == OpKind::For) m.or_op_law(oi, kForBlock);
    Function& fn = m.functions[fn_idx];
    fn.val_to_adj_cell.assign(m.types.size(), kNone);
    fn.val_to_adj_cell[acc.v] = 0;
    fn.adj_cell_offset = {0};
    fn.n_adj_cells = 1;
    fn.n_adj = 1;
    layout_values(m);

    std::vector<double> vals_i((size_t)m.n_vals, 0.0);
    std::vector<double> adj_i = {5.0};
    IrFrame fi;
    fi.vals = vals_i.data();
    fi.n_vals = m.n_vals;
    fi.adj = adj_i.data();
    fi.n_adj = fn.n_adj;
    fi.pool = m.pool.data();
    expect_true("outer_overwrite interp rc == 0",
                interpret(m, fn_idx, fi) == 0);
    expect_true("outer_overwrite interp adj == 1", adj_i[0] == 1.0);

    if (jit_available()) {
      JitPolicy pol;
      pol.mode = JitMode::Force;
      JitEntries e;
      e.fwd = fn_idx;
      auto code = JitRunner::compile(m, e, pol, "outer_overwrite");
      expect_true("outer_overwrite JIT compiles", code && code->compiled());
      std::vector<double> vals_j = vals_i;
      std::vector<double> adj_j = {5.0};
      IrFrame fj;
      fj.vals = vals_j.data();
      fj.n_vals = m.n_vals;
      fj.adj = adj_j.data();
      fj.n_adj = fn.n_adj;
      fj.pool = m.pool.data();
      expect_true("outer_overwrite JIT rc == 0", code->run(m, fn_idx, fj) == 0);
      expect_true("outer_overwrite JIT adj == 1", adj_j[0] == 1.0);
    }
  }

  // 8. R3 Should-Fix: two local values sharing one adjoint cell receiving 1
  //    and 2 per trip over 64 trips must sum to 192 (not 64) in both
  //    interpreter and JIT.
  {
    constexpr int N = 64;
    Module m;
    Builder b(m);
    const uint32_t fn_idx = b.begin_function(FunctionRole::LogProb);
    const ValueId x = b.param(Type::vec(N));
    const ValueId one = b.constant(1.0);
    const ValueId two = b.constant(2.0);
    ValueId z1{}, z2{};
    b.for_loop(
        b.constant_i32(0), b.constant_i32(N - 1), {},
        [&](ValueId iv, const std::vector<ValueId>&) {
          const ValueId xi = b.extract(x, {iv});
          z1 = b.binary(BinaryOp::Add, xi, one);
          z2 = b.binary(BinaryOp::Add, xi, two);
          b.emit(OpKind::AdjZero, 0, {z1}, {});
          b.emit(OpKind::AdjAccum, (uint16_t)AdjMode::Whole, {z1, one}, {});
          b.emit(OpKind::AdjAccum, (uint16_t)AdjMode::Whole, {z2, two}, {});
          b.target_add(b.emit1(OpKind::AdjRead, 0, {z1}, Type::scalar()));
          return std::vector<ValueId>{};
        });
    for (OpId oi : m.region(m.functions[fn_idx].body).ops)
      if (m.op(oi).kind == OpKind::For) m.or_op_law(oi, kForBlock);
    Function& fn = m.functions[fn_idx];
    fn.val_to_adj_cell.assign(m.types.size(), kNone);
    fn.val_to_adj_cell[z1.v] = 0;
    fn.val_to_adj_cell[z2.v] = 0;
    fn.adj_cell_offset = {0};
    fn.n_adj_cells = 1;
    fn.n_adj = 1;
    layout_values(m);

    std::vector<double> vals_i((size_t)m.n_vals, 0.0);
    for (int k = 0; k < N; ++k)
      vals_i[(size_t)m.val_offset[x.v] + (size_t)k] = (double)k;
    std::vector<double> adj_i(1, 0.0);
    IrFrame fi;
    fi.vals = vals_i.data();
    fi.n_vals = m.n_vals;
    fi.adj = adj_i.data();
    fi.n_adj = fn.n_adj;
    fi.pool = m.pool.data();
    expect_true("local_alias interp rc == 0", interpret(m, fn_idx, fi) == 0);
    expect_true("local_alias interp lp == 192", fi.lp == 192.0);

    if (jit_available()) {
      JitPolicy pol;
      pol.mode = JitMode::Force;
      JitEntries e;
      e.fwd = fn_idx;
      auto code = JitRunner::compile(m, e, pol, "local_alias");
      expect_true("local_alias JIT compiles", code && code->compiled());
      std::vector<double> vals_j = vals_i;
      std::vector<double> adj_j(1, 0.0);
      IrFrame fj;
      fj.vals = vals_j.data();
      fj.n_vals = m.n_vals;
      fj.adj = adj_j.data();
      fj.n_adj = fn.n_adj;
      fj.pool = m.pool.data();
      expect_true("local_alias JIT rc == 0", code->run(m, fn_idx, fj) == 0);
      expect_true("local_alias JIT lp == 192", fj.lp == 192.0);
    }
  }

  // 8. Multi-element outer cell overlapping a local scalar cell (dst len 2 at
  //    offset 0..1 overlapping local z len 1 at offset 0) must fall back to
  //    scalar execution in exec_block_for and agree with JIT (lp == 64,
  //    adj == [1, 64, 0]).
  {
    constexpr int N = 64;
    Module m;
    Builder b(m);
    const uint32_t fn_idx = b.begin_function(FunctionRole::LogProb);
    const ValueId x = b.param(Type::vec(N));
    const ValueId dst = b.param(Type::vec(2));
    const ValueId one = b.constant(1.0);
    ValueId z{}, q{};
    b.for_loop(b.constant_i32(0), b.constant_i32(N - 1), {},
               [&](ValueId iv, const std::vector<ValueId>&) {
                 const ValueId xi = b.extract(x, {iv});
                 z = b.binary(BinaryOp::Add, xi, one);
                 q = b.binary(BinaryOp::Add, xi, one);
                 b.emit(OpKind::AdjZero, 0, {z}, {});
                 b.emit(OpKind::AdjZero, 0, {q}, {});
                 b.emit(OpKind::AdjAccum, (uint16_t)AdjMode::Whole, {dst, one},
                        {});
                 b.target_add(b.emit1(OpKind::AdjRead, 0, {z}, Type::scalar()));
                 return std::vector<ValueId>{};
               });
    for (OpId oi : m.region(m.functions[fn_idx].body).ops)
      if (m.op(oi).kind == OpKind::For) m.or_op_law(oi, kForBlock);
    Function& fn = m.functions[fn_idx];
    fn.val_to_adj_cell.assign(m.types.size(), kNone);
    fn.val_to_adj_cell[z.v] = 0;
    fn.val_to_adj_cell[dst.v] = 1;
    fn.val_to_adj_cell[q.v] = 2;
    fn.adj_cell_offset = {0, 0, 2};
    fn.n_adj_cells = 3;
    fn.n_adj = 3;
    layout_values(m);

    std::vector<double> vals_i((size_t)m.n_vals, 0.0);
    std::vector<double> adj_i(3, 0.0);
    IrFrame fi;
    fi.vals = vals_i.data();
    fi.n_vals = m.n_vals;
    fi.adj = adj_i.data();
    fi.n_adj = fn.n_adj;
    fi.pool = m.pool.data();
    expect_true("multi_elem_local_overlap interp rc == 0",
                interpret(m, fn_idx, fi) == 0);
    expect_true("multi_elem_local_overlap interp lp == 64", fi.lp == 64.0);
    expect_true("multi_elem_local_overlap interp adj",
                adj_i[0] == 1.0 && adj_i[1] == 64.0 && adj_i[2] == 0.0);

    if (jit_available()) {
      JitPolicy pol;
      pol.mode = JitMode::Force;
      JitEntries e;
      e.fwd = fn_idx;
      auto code = JitRunner::compile(m, e, pol, "multi_elem_local_overlap");
      expect_true("multi_elem_local_overlap JIT compiles",
                  code && code->compiled());
      std::vector<double> vals_j = vals_i;
      std::vector<double> adj_j(3, 0.0);
      IrFrame fj;
      fj.vals = vals_j.data();
      fj.n_vals = m.n_vals;
      fj.adj = adj_j.data();
      fj.n_adj = fn.n_adj;
      fj.pool = m.pool.data();
      expect_true("multi_elem_local_overlap JIT rc == 0",
                  code->run(m, fn_idx, fj) == 0);
      expect_true("multi_elem_local_overlap JIT lp == 64", fj.lp == 64.0);
      expect_true("multi_elem_local_overlap JIT adj",
                  adj_j[0] == 1.0 && adj_j[1] == 64.0 && adj_j[2] == 0.0);
    }
  }
}

// Unary ops that a block runs as one scalar call per lane (forward and the
// UnaryRule pullback): with a full block and a partial one, the block loop
// gives each element's value and adjoint the scalar loop's bits, and the
// interpreter and the JIT agree on every bit.
void test_block_lane_call_unary() {
  const auto same = [](const std::vector<double>& a,
                       const std::vector<double>& b, size_t from,
                       const std::string& label = "") {
    if (a.size() != b.size()) return false;
    for (size_t i = from; i < a.size(); ++i) {
      uint64_t ua = 0, ub = 0;
      std::memcpy(&ua, &a[i], 8);
      std::memcpy(&ub, &b[i], 8);
      if (ua != ub) {
        if (!label.empty())
          std::fprintf(stderr,
                       "MISMATCH %s [%zu]: %a (0x%016llx) vs %a (0x%016llx)\n",
                       label.c_str(), i, a[i], (unsigned long long)ua, b[i],
                       (unsigned long long)ub);
        return false;
      }
    }
    return true;
  };
  for (const UnaryOp u :
       {UnaryOp::Sin, UnaryOp::Cos, UnaryOp::Tan, UnaryOp::Tanh, UnaryOp::Atan,
        UnaryOp::Erf, UnaryOp::Erfc, UnaryOp::Expm1}) {
    constexpr int N = 70;  // one block of 64 and a partial block of 6
    const std::string tag = std::string("lane_call ") + unary_op_name(u);
    std::vector<double> pt(N + 1);
    pt[0] = 0.37;
    for (int k = 0; k < N; ++k) pt[k + 1] = -1.3 + 0.041 * k;
    std::vector<double> lp(2), g[2][2];
    for (const bool block : {false, true}) {
      auto M = std::make_unique<Model>();
      Builder b(M->m);
      M->lp = b.begin_function(FunctionRole::LogProb);
      const ValueId mu = b.param(Type::scalar());
      const ValueId x = b.param(Type::vec(N));
      b.for_loop(b.constant_i32(0), b.constant_i32(N - 1), {},
                 [&](ValueId iv, const std::vector<ValueId>&) {
                   const ValueId xi = b.extract(x, {iv});
                   const ValueId v = b.binary(BinaryOp::Mul, xi, mu);
                   b.target_add(b.unary(u, v));
                   return std::vector<ValueId>{};
                 });
      if (block)
        for (OpId oi : M->m.region(M->m.functions[M->lp].body).ops)
          if (M->m.op(oi).kind == OpKind::For) M->m.or_op_law(oi, kForBlock);
      AdOptions aopt;
      aopt.joint = true;
      M->ad = build_reverse_ad(M->m, M->lp, aopt);
      lower_to_core(M->m);
      if (block) {
        bool chunked = false;
        for (const Function& fn : M->m.functions)
          for (OpId oi : M->m.region(fn.body).ops)
            chunked = chunked || (M->m.op(oi).kind == OpKind::For &&
                                  (M->m.op(oi).law & kForChunkReduce));
        expect_true(tag + " the plan takes the loop", chunked);
      }
      auto r = runner(*M);
      g[block][0] = gradient(*r, pt, &lp[block]);
      if (jit_available()) {
        JitPolicy pol;
        pol.mode = JitMode::Force;
        JitEntries e;
        e.fwd = M->ad.fwdbwd_fn;
        auto code = JitRunner::compile(M->m, e, pol, tag.c_str());
        expect_true(tag + " JIT compiles", code && code->compiled());
        auto rj = runner(*M);
        rj->set_jit(code);
        double lj = 0.0;
        g[block][1] = gradient(*rj, pt, &lj);
        expect_true(tag + (block ? " block" : " scalar") + " lp interp==JIT",
                    std::memcmp(&lj, &lp[block], sizeof(double)) == 0);
        expect_true(tag + (block ? " block" : " scalar") + " grad interp==JIT",
                    same(g[block][0], g[block][1], 0));
      }
    }
    // The elements' adjoints do not depend on how the loop sums; ops backed
    // by a SIMD forward or adj_slope callout agree to <= 1e-14 rel.
    if (u == UnaryOp::Tanh || u == UnaryOp::Expm1 || u == UnaryOp::Sin ||
        u == UnaryOp::Cos || u == UnaryOp::Tan || u == UnaryOp::Erf) {
      for (size_t k = 1; k < g[0][0].size(); ++k)
        expect_true(tag + " close[" + std::to_string(k) + "]",
                    std::fabs(g[0][0][k] - g[1][0][k]) <=
                        1e-14 * (1.0 + std::fabs(g[0][0][k])));
    } else {
      expect_true(tag + " block x adjoints == scalar",
                  same(g[0][0], g[1][0], 1));
    }
    expect_true(tag + " block lp close to scalar",
                std::fabs(lp[0] - lp[1]) <= 1e-13 * (1.0 + std::fabs(lp[0])));
  }
}

// Binary ops that a block runs as one scalar call per lane (forward and the
// BinaryRule pullback): the block loop gives each element's adjoint the
// scalar loop's bits, and the interpreter and the JIT agree on every bit.
void test_block_lane_call_binary() {
  const auto same = [](const std::vector<double>& a,
                       const std::vector<double>& b, size_t from,
                       const std::string& label = "") {
    if (a.size() != b.size()) return false;
    for (size_t i = from; i < a.size(); ++i) {
      uint64_t ua = 0, ub = 0;
      std::memcpy(&ua, &a[i], 8);
      std::memcpy(&ub, &b[i], 8);
      if (ua != ub) {
        if (!label.empty())
          std::fprintf(stderr,
                       "MISMATCH %s [%zu]: %a (0x%016llx) vs %a (0x%016llx)\n",
                       label.c_str(), i, a[i], (unsigned long long)ua, b[i],
                       (unsigned long long)ub);
        return false;
      }
    }
    return true;
  };
  for (const BinaryOp op : {BinaryOp::MultiplyLog, BinaryOp::LogSumExp,
                            BinaryOp::LogDiffExp, BinaryOp::Atan2}) {
    constexpr int N = 70;  // one block of 64 and a partial block of 6
    const std::string tag = std::string("lane_call ") + binary_op_name(op);
    std::vector<double> pt(N + 1);
    pt[0] = 0.37;
    for (int k = 0; k < N; ++k) pt[k + 1] = -1.3 + 0.041 * k;
    pt[5] = 0.0;  // multiply_log(0, b)
    std::vector<double> lp(2), g[2][2];
    for (const bool block : {false, true}) {
      auto M = std::make_unique<Model>();
      Builder b(M->m);
      M->lp = b.begin_function(FunctionRole::LogProb);
      const ValueId mu = b.param(Type::scalar());
      const ValueId x = b.param(Type::vec(N));
      b.for_loop(b.constant_i32(0), b.constant_i32(N - 1), {},
                 [&](ValueId iv, const std::vector<ValueId>&) {
                   const ValueId xi = b.extract(x, {iv});
                   ValueId l, r;
                   if (op == BinaryOp::MultiplyLog) {
                     l = xi;
                     r = b.binary(BinaryOp::Add,
                                  b.binary(BinaryOp::Mul, mu, mu),
                                  b.constant(0.5));
                   } else if (op == BinaryOp::LogSumExp) {
                     l = b.binary(BinaryOp::Mul, xi, mu);
                     r = mu;
                   } else {
                     l = b.binary(BinaryOp::Add, mu, b.constant(3.0));
                     r = xi;
                   }
                   b.target_add(b.binary(op, l, r));
                   return std::vector<ValueId>{};
                 });
      if (block)
        for (OpId oi : M->m.region(M->m.functions[M->lp].body).ops)
          if (M->m.op(oi).kind == OpKind::For) M->m.or_op_law(oi, kForBlock);
      AdOptions aopt;
      aopt.joint = true;
      M->ad = build_reverse_ad(M->m, M->lp, aopt);
      lower_to_core(M->m);
      if (block) {
        bool chunked = false;
        for (const Function& fn : M->m.functions)
          for (OpId oi : M->m.region(fn.body).ops)
            chunked = chunked || (M->m.op(oi).kind == OpKind::For &&
                                  (M->m.op(oi).law & kForChunkReduce));
        expect_true(tag + " the plan takes the loop", chunked);
      }
      auto r = runner(*M);
      g[block][0] = gradient(*r, pt, &lp[block]);
      if (jit_available()) {
        JitPolicy pol;
        pol.mode = JitMode::Force;
        JitEntries e;
        e.fwd = M->ad.fwdbwd_fn;
        auto code = JitRunner::compile(M->m, e, pol, tag.c_str());
        expect_true(tag + " JIT compiles", code && code->compiled());
        auto rj = runner(*M);
        rj->set_jit(code);
        double lj = 0.0;
        g[block][1] = gradient(*rj, pt, &lj);
        expect_true(tag + (block ? " block" : " scalar") + " lp interp==JIT",
                    std::memcmp(&lj, &lp[block], sizeof(double)) == 0);
        expect_true(tag + (block ? " block" : " scalar") + " grad interp==JIT",
                    same(g[block][0], g[block][1], 0));
      }
    }
    expect_true(tag + " block x adjoints == scalar", same(g[0][0], g[1][0], 1));
    expect_true(tag + " block lp close to scalar",
                std::fabs(lp[0] - lp[1]) <= 1e-13 * (1.0 + std::fabs(lp[0])));
  }
}

// Single-source block-SIMD trait consistency and end-to-end eligibility +
// bitwise interpreter/JIT parity (including NaN-sign edge cases) for ops
// admitted via the centralized stanlir_ops.hpp traits.
void test_block_op_traits_and_plan() {
  const auto same = [](const std::vector<double>& a,
                       const std::vector<double>& b, size_t from,
                       const std::string& label = "") {
    if (a.size() != b.size()) return false;
    for (size_t i = from; i < a.size(); ++i) {
      uint64_t ua = 0, ub = 0;
      std::memcpy(&ua, &a[i], 8);
      std::memcpy(&ub, &b[i], 8);
      if (ua != ub) {
        if (!label.empty())
          std::fprintf(stderr,
                       "MISMATCH %s [%zu]: %a (0x%016llx) vs %a (0x%016llx)\n",
                       label.c_str(), i, a[i], (unsigned long long)ua, b[i],
                       (unsigned long long)ub);
        return false;
      }
    }
    return true;
  };
  const auto has_chunked_loop = [](const Module& m) {
    for (const Function& fn : m.functions)
      for (OpId oi : m.region(fn.body).ops)
        if (m.op(oi).kind == OpKind::For && (m.op(oi).law & kForChunkReduce))
          return true;
    return false;
  };

  // 1. Trait consistency across every UnaryOp and BinaryOp.
  for (uint16_t i = 0; i < (uint16_t)UnaryOp::Count_; ++i) {
    const auto u = (UnaryOp)i;
    const std::string name = unary_op_name(u);
    const bool is_inline = unary_block_inline(u);
    const bool has_co = op_has_block_callout(OpKind::Unary, i, 0);
    const bool is_lc = unary_block_lane_call(u, 0);
    expect_true("trait unary fwd disj " + name,
                unary_block_fwd_ok(u, 0) == (is_inline || has_co || is_lc));
    expect_true("trait unary inline/lc exclusive " + name,
                !(is_inline && is_lc));
    if (unary_block_pb_lane_call(u)) {
      expect_true("trait unary pb_lc implies pb_ok " + name,
                  unary_block_pb_ok(u));
      expect_true("trait unary pb_lc implies has_pb " + name,
                  unary_has_pullback(u));
    }
    Op dummy{};
    dummy.kind = OpKind::Unary;
    dummy.sub = i;
    dummy.aux = 0;
    expect_true("trait block_lane_call unary " + name,
                block_lane_call(dummy) == is_lc);
    expect_true("trait block_pullback_lane_call unary " + name,
                block_pullback_lane_call(dummy) == unary_block_pb_lane_call(u));
  }
  for (uint16_t i = 0; i < (uint16_t)BinaryOp::Count_; ++i) {
    const auto bop = (BinaryOp)i;
    const std::string name = binary_op_name(bop);
    const bool is_inline = binary_block_inline(bop);
    const bool has_co = op_has_block_callout(OpKind::Binary, i, 0);
    const bool is_lc = binary_block_lane_call(bop);
    expect_true("trait binary fwd disj " + name,
                binary_block_fwd_ok(bop) == (is_inline || has_co || is_lc));
    expect_true("trait binary inline/lc exclusive " + name,
                !(is_inline && is_lc));
    if (binary_block_pb_lane_call(bop)) {
      expect_true("trait binary pb_lc implies pb_ok " + name,
                  binary_block_pb_ok(bop));
      expect_true("trait binary pb_lc implies has_pb " + name,
                  binary_has_pullback(bop));
    }
    Op dummy{};
    dummy.kind = OpKind::Binary;
    dummy.sub = i;
    expect_true("trait block_lane_call binary " + name,
                block_lane_call(dummy) == is_lc);
    expect_true(
        "trait block_pullback_lane_call binary " + name,
        block_pullback_lane_call(dummy) == binary_block_pb_lane_call(bop));
  }

  // Throwing/checked lane ops stay gated.
  expect_true("trait Log1p unchecked fwd ok",
              unary_block_fwd_ok(UnaryOp::Log1p, 0));
  expect_true("trait Log1p checked fwd rejected",
              !unary_block_fwd_ok(UnaryOp::Log1p, kLog1pChecked));
  expect_true("trait Log1p marked may_throw_lane",
              unary_block_lane_may_throw(UnaryOp::Log1p));
  expect_true("trait Log1m marked may_throw_lane",
              unary_block_lane_may_throw(UnaryOp::Log1m));
  expect_true("trait Lbeta marked may_throw_lane",
              binary_block_lane_may_throw(BinaryOp::Lbeta));
  expect_true("trait Table fwd rejected",
              !unary_block_fwd_ok(UnaryOp::Table, 0));
  expect_true("trait Table pb rejected", !unary_block_pb_ok(UnaryOp::Table));
  expect_true("trait IDiv fwd/pb rejected",
              !binary_block_fwd_ok(BinaryOp::IDiv) &&
                  !binary_block_pb_ok(BinaryOp::IDiv));
  expect_true("trait IMod fwd/pb rejected",
              !binary_block_fwd_ok(BinaryOp::IMod) &&
                  !binary_block_pb_ok(BinaryOp::IMod));

  // 2. Fused forward+backward kForBlock acceptance & bitwise interp==JIT parity
  //    (with partial block and NaN-sign edge cases) for newly admitted unary
  //    ops (including callout-backed InvLogit & Digamma).
  const double qnan = std::numeric_limits<double>::quiet_NaN();
  const double nnan = -qnan;
  for (const UnaryOp u : {UnaryOp::InvLogit, UnaryOp::Digamma, UnaryOp::Sinh,
                          UnaryOp::Cosh, UnaryOp::Asin, UnaryOp::Acos}) {
    constexpr int N = 70;
    const std::string tag = std::string("traits_unary ") + unary_op_name(u);
    std::vector<double> pt(N + 1);
    pt[0] = 0.29;
    for (int k = 0; k < N; ++k) {
      if (u == UnaryOp::Asin || u == UnaryOp::Acos)
        pt[k + 1] = -0.9 + 0.025 * k;
      else if (u == UnaryOp::Digamma)
        pt[k + 1] = 0.15 + 0.08 * k;
      else
        pt[k + 1] = -1.2 + 0.037 * k;
    }
    // NaN-sign and signed-zero lanes in both full and partial blocks.
    pt[3] = qnan;
    pt[4] = nnan;
    pt[67] = qnan;
    pt[68] = nnan;
    if (u != UnaryOp::Digamma) {
      pt[5] = -0.0;
      pt[6] = 0.0;
    }
    std::vector<double> lp(2), g[2][2];
    for (const bool block : {false, true}) {
      auto M = std::make_unique<Model>();
      Builder b(M->m);
      M->lp = b.begin_function(FunctionRole::LogProb);
      const ValueId mu = b.param(Type::scalar());
      const ValueId x = b.param(Type::vec(N));
      b.for_loop(b.constant_i32(0), b.constant_i32(N - 1), {},
                 [&](ValueId iv, const std::vector<ValueId>&) {
                   const ValueId xi = b.extract(x, {iv});
                   const ValueId v = b.binary(BinaryOp::Add, xi, mu);
                   b.target_add(b.unary(u, v));
                   return std::vector<ValueId>{};
                 });
      if (block)
        for (OpId oi : M->m.region(M->m.functions[M->lp].body).ops)
          if (M->m.op(oi).kind == OpKind::For) M->m.or_op_law(oi, kForBlock);
      AdOptions aopt;
      aopt.joint = true;
      M->ad = build_reverse_ad(M->m, M->lp, aopt);
      lower_to_core(M->m);
      if (block)
        expect_true(tag + " chunk-reduced block plan", has_chunked_loop(M->m));
      auto r = runner(*M);
      g[block][0] = gradient(*r, pt, &lp[block]);
      if (jit_available()) {
        JitPolicy pol;
        pol.mode = JitMode::Force;
        JitEntries e;
        e.fwd = M->ad.fwdbwd_fn;
        auto code = JitRunner::compile(M->m, e, pol, tag.c_str());
        expect_true(tag + " JIT compiles", code && code->compiled());
        auto rj = runner(*M);
        rj->set_jit(code);
        double lj = 0.0;
        g[block][1] = gradient(*rj, pt, &lj);
        expect_true(tag + (block ? " block" : " scalar") + " lp interp==JIT",
                    std::memcmp(&lj, &lp[block], sizeof(double)) == 0);
        // Every element adjoint (including NaN-sign lanes at 3, 4, 67, 68)
        // must match bitwise; mu's aggregate sum over +qnan and -qnan can
        // differ in NaN sign between scalar/JIT engines.
        expect_true(tag + (block ? " block" : " scalar") + " grad interp==JIT",
                    same(g[block][0], g[block][1], 1,
                         tag + (block ? " block" : " scalar")));
        expect_true(tag + (block ? " block" : " scalar") + " mu is NaN",
                    std::isnan(g[block][0][0]) && std::isnan(g[block][1][0]));
      }
    }
    if (u == UnaryOp::InvLogit || u == UnaryOp::Sinh || u == UnaryOp::Cosh) {
      // Callout-backed ops use SIMD approximations (within a few ULP of scalar
      // libm), while NaN signs still match.
      for (size_t k = 1; k < g[0][0].size(); ++k) {
        if (std::isnan(g[0][0][k]) || std::isnan(g[1][0][k])) {
          expect_true(tag + " nan sign[" + std::to_string(k) + "]",
                      std::memcmp(&g[0][0][k], &g[1][0][k], 8) == 0);
        } else {
          expect_true(tag + " close[" + std::to_string(k) + "]",
                      std::fabs(g[0][0][k] - g[1][0][k]) <=
                          1e-14 * (1.0 + std::fabs(g[0][0][k])));
        }
      }
    } else {
      expect_true(tag + " block x adjoints == scalar",
                  same(g[0][0], g[1][0], 1, tag + " blk_vs_sc"));
    }
  }

  // 3. Fused forward+backward kForBlock acceptance & parity for newly admitted
  //    binary ops (Atan2, Hypot, and non-throwing Lbeta).
  for (const BinaryOp op :
       {BinaryOp::Atan2, BinaryOp::Hypot, BinaryOp::Lbeta}) {
    constexpr int N = 70;
    const std::string tag = std::string("traits_binary ") + binary_op_name(op);
    std::vector<double> pt(N + 1);
    pt[0] = op == BinaryOp::Lbeta ? 1.7 : 0.43;
    for (int k = 0; k < N; ++k)
      pt[k + 1] = op == BinaryOp::Lbeta ? 0.25 + 0.06 * k : -1.1 + 0.039 * k;
    if (op != BinaryOp::Lbeta) {
      pt[3] = qnan;
      pt[4] = nnan;
      pt[67] = qnan;
      pt[68] = nnan;
    }
    std::vector<double> lp(2), g[2][2];
    for (const bool block : {false, true}) {
      auto M = std::make_unique<Model>();
      Builder b(M->m);
      M->lp = b.begin_function(FunctionRole::LogProb);
      const ValueId mu = b.param(Type::scalar());
      const ValueId x = b.param(Type::vec(N));
      b.for_loop(b.constant_i32(0), b.constant_i32(N - 1), {},
                 [&](ValueId iv, const std::vector<ValueId>&) {
                   const ValueId xi = b.extract(x, {iv});
                   b.target_add(b.binary(op, xi, mu));
                   return std::vector<ValueId>{};
                 });
      if (block)
        for (OpId oi : M->m.region(M->m.functions[M->lp].body).ops)
          if (M->m.op(oi).kind == OpKind::For) M->m.or_op_law(oi, kForBlock);
      AdOptions aopt;
      aopt.joint = true;
      M->ad = build_reverse_ad(M->m, M->lp, aopt);
      lower_to_core(M->m);
      if (block)
        expect_true(tag + " chunk-reduced block plan", has_chunked_loop(M->m));
      auto r = runner(*M);
      g[block][0] = gradient(*r, pt, &lp[block]);
      if (jit_available()) {
        JitPolicy pol;
        pol.mode = JitMode::Force;
        JitEntries e;
        e.fwd = M->ad.fwdbwd_fn;
        auto code = JitRunner::compile(M->m, e, pol, tag.c_str());
        expect_true(tag + " JIT compiles", code && code->compiled());
        auto rj = runner(*M);
        rj->set_jit(code);
        double lj = 0.0;
        g[block][1] = gradient(*rj, pt, &lj);
        expect_true(tag + (block ? " block" : " scalar") + " lp interp==JIT",
                    std::memcmp(&lj, &lp[block], sizeof(double)) == 0);
        expect_true(tag + (block ? " block" : " scalar") + " grad interp==JIT",
                    same(g[block][0], g[block][1], 1,
                         tag + (block ? " block" : " scalar")));
        if (op == BinaryOp::Lbeta) {
          expect_true(tag + (block ? " block" : " scalar") + " mu interp==JIT",
                      std::memcmp(&g[block][0][0], &g[block][1][0], 8) == 0);
        } else {
          expect_true(tag + (block ? " block" : " scalar") + " mu is NaN",
                      std::isnan(g[block][0][0]) && std::isnan(g[block][1][0]));
        }
      }
    }
    expect_true(tag + " block x adjoints == scalar",
                same(g[0][0], g[1][0], 1, tag + " blk_vs_sc"));
  }

  // 4. Rounding ops (Floor/Ceil/Trunc/Round) are now accepted in forward
  //    kForBlock loops with bitwise scalar/block and interp/JIT parity.
  for (const UnaryOp u :
       {UnaryOp::Floor, UnaryOp::Ceil, UnaryOp::Trunc, UnaryOp::Round}) {
    constexpr int N = 70;
    const std::string tag = std::string("traits_round ") + unary_op_name(u);
    std::vector<double> pt(N);
    for (int k = 0; k < N; ++k) pt[k] = -3.7 + 0.13 * k;
    pt[2] = -0.0;
    pt[3] = 0.5;
    pt[4] = -0.5;
    pt[67] = -2.5;
    std::vector<double> lp(2);
    for (const bool block : {false, true}) {
      auto M = std::make_unique<Model>();
      Builder b(M->m);
      M->lp = b.begin_function(FunctionRole::LogProb);
      const ValueId dummy = b.param(Type::scalar());
      const ValueId x = b.data(Type::vec(N), 0);
      b.for_loop(b.constant_i32(0), b.constant_i32(N - 1), {},
                 [&](ValueId iv, const std::vector<ValueId>&) {
                   b.target_add(b.binary(BinaryOp::Add, dummy,
                                         b.unary(u, b.extract(x, {iv}))));
                   return std::vector<ValueId>{};
                 });
      if (block)
        for (OpId oi : M->m.region(M->m.functions[M->lp].body).ops)
          if (M->m.op(oi).kind == OpKind::For) M->m.or_op_law(oi, kForBlock);
      lower_to_core(M->m);
      layout_values(M->m);
      const auto entries = plan_module_block_loops(M->m);
      expect_true(tag + " plan_module_block_loops",
                  block ? !entries.empty() : entries.empty());
      const double th = 0.0;
      auto r = runner(*M);
      r->set_data(pt.data());
      lp[block] = r->forward_double(&th);
      if (jit_available()) {
        JitPolicy pol;
        pol.mode = JitMode::Force;
        JitEntries e;
        e.fwd = M->lp;
        auto code = JitRunner::compile(M->m, e, pol, tag.c_str());
        expect_true(tag + " JIT compiles", code && code->compiled());
        auto rj = runner(*M);
        rj->set_jit(code);
        rj->set_data(pt.data());
        const double lj = rj->forward_double(&th);
        expect_true(tag + (block ? " block" : " scalar") + " lp interp==JIT",
                    std::memcmp(&lj, &lp[block], sizeof(double)) == 0);
      }
    }
  }

  // 4b. Integer block ops (IAdd/ISub/IMul/INeg) match bitwise between scalar
  //     and block interp/JIT across wrap-around, INT32_MIN/MAX, -0.0, and
  //     fractional truncation (both unknown-range and proven-range fast paths).
  {
    constexpr int N = 70;
    const double imin = (double)std::numeric_limits<int32_t>::min();
    const double imax = (double)std::numeric_limits<int32_t>::max();
    std::vector<double> xs(N, 1.0), ys(N, 1.0);
    const std::vector<std::pair<double, double>> cases = {
        {imax, 1.0},        {imin, -1.0},       {imax, imin},
        {imin, imax},       {imin, 0.0},        {0.0, imin},
        {-0.0, -0.0},       {-0.0, 0.0},        {0.0, -0.0},
        {-0.0, -1.0},       {1.9, 2.7},         {-1.9, -0.9},
        {65536.0, 65536.0}, {50000.0, 50000.0}, {-50000.0, 50000.0},
        {imin, -1.0},       {imin, imin},       {imax, imax},
        {-1.0, 0.0},
    };
    for (size_t k = 0; k < cases.size(); ++k) {
      xs[k] = cases[k].first;
      ys[k] = cases[k].second;
      xs[N - 1 - (k % 6)] = cases[k].first;  // partial tail lanes
      ys[N - 1 - (k % 6)] = cases[k].second;
    }
    std::vector<double> data(xs.begin(), xs.end());
    data.insert(data.end(), ys.begin(), ys.end());

    const auto run_iops = [&](const std::string& tag, auto&& emit_body,
                              const std::vector<double>& d) {
      std::vector<double> lp(2);
      for (const bool block : {false, true}) {
        auto M = std::make_unique<Model>();
        Builder b(M->m);
        M->lp = b.begin_function(FunctionRole::LogProb);
        const ValueId dummy = b.param(Type::scalar());
        const ValueId x = b.data(Type::vec(N), 0);
        const ValueId y = b.data(Type::vec(N), N);
        b.for_loop(b.constant_i32(0), b.constant_i32(N - 1), {},
                   [&](ValueId iv, const std::vector<ValueId>&) {
                     b.target_add(b.binary(BinaryOp::Add, dummy,
                                           emit_body(b, iv, b.extract(x, {iv}),
                                                     b.extract(y, {iv}))));
                     return std::vector<ValueId>{};
                   });
        if (block)
          for (OpId oi : M->m.region(M->m.functions[M->lp].body).ops)
            if (M->m.op(oi).kind == OpKind::For) M->m.or_op_law(oi, kForBlock);
        lower_to_core(M->m);
        layout_values(M->m);
        const auto entries = plan_module_block_loops(M->m);
        expect_true(tag + " plan_module_block_loops",
                    block ? !entries.empty() : entries.empty());
        const double th = 0.0;
        auto r = runner(*M);
        r->set_data(d.data());
        lp[block] = r->forward_double(&th);
        if (jit_available()) {
          JitPolicy pol;
          pol.mode = JitMode::Force;
          JitEntries e;
          e.fwd = M->lp;
          auto code = JitRunner::compile(M->m, e, pol, tag.c_str());
          expect_true(tag + " JIT compiles", code && code->compiled());
          auto rj = runner(*M);
          rj->set_jit(code);
          rj->set_data(d.data());
          const double lj = rj->forward_double(&th);
          expect_true(tag + (block ? " block" : " scalar") + " lp interp==JIT",
                      std::memcmp(&lj, &lp[block], sizeof(double)) == 0);
        }
      }
      expect_true(tag + " block==scalar",
                  std::memcmp(&lp[0], &lp[1], sizeof(double)) == 0);
      return lp[1];
    };

    for (const BinaryOp bop :
         {BinaryOp::IAdd, BinaryOp::ISub, BinaryOp::IMul}) {
      const std::string tag = std::string("traits_iops ") + binary_op_name(bop);
      run_iops(
          tag,
          [bop](Builder& b, ValueId iv, ValueId a, ValueId c) {
            const ValueId r = b.binary(bop, b.cast(CastOp::ToI32, a),
                                       b.cast(CastOp::ToI32, c));
            return b.binary(BinaryOp::Mul, b.cast(CastOp::ToF64, r),
                            b.cast(CastOp::ToF64, b.binary(BinaryOp::IAdd, iv,
                                                           b.constant_i32(1))));
          },
          data);
    }
    run_iops(
        "traits_iops INeg",
        [](Builder& b, ValueId iv, ValueId a, ValueId) {
          const ValueId r = b.unary(UnaryOp::INeg, b.cast(CastOp::ToI32, a));
          return b.binary(BinaryOp::Mul, b.cast(CastOp::ToF64, r),
                          b.cast(CastOp::ToF64, b.binary(BinaryOp::IAdd, iv,
                                                         b.constant_i32(1))));
        },
        data);

    // Check -0.0 -> +0.0 canonicalization directly via signbit.
    std::vector<double> neg0_data(N, -0.0);
    neg0_data.insert(neg0_data.end(), N, -0.0);
    const auto check_pos0 = [&](const std::string& tag, auto&& fn) {
      const double lp = run_iops(tag, fn, neg0_data);
      expect_true(tag + " is +0.0", lp == 0.0 && !std::signbit(lp));
    };
    check_pos0(
        "traits_iops IAdd neg0", [](Builder& b, ValueId, ValueId a, ValueId c) {
          return b.cast(CastOp::ToF64,
                        b.binary(BinaryOp::IAdd, b.cast(CastOp::ToI32, a),
                                 b.cast(CastOp::ToI32, c)));
        });
    check_pos0(
        "traits_iops ISub neg0", [](Builder& b, ValueId, ValueId a, ValueId c) {
          return b.cast(CastOp::ToF64,
                        b.binary(BinaryOp::ISub, b.cast(CastOp::ToI32, a),
                                 b.cast(CastOp::ToI32, c)));
        });
    check_pos0(
        "traits_iops IMul neg0", [](Builder& b, ValueId, ValueId a, ValueId c) {
          return b.cast(CastOp::ToF64,
                        b.binary(BinaryOp::IMul, b.cast(CastOp::ToI32, a),
                                 b.cast(CastOp::ToI32, c)));
        });
    check_pos0(
        "traits_iops INeg neg0", [](Builder& b, ValueId, ValueId a, ValueId) {
          return b.cast(CastOp::ToF64,
                        b.unary(UnaryOp::INeg, b.cast(CastOp::ToI32, a)));
        });

    // Proven-range fast path (CheckIndex + CastI32 + Const + Select).
    std::vector<double> idx_data(2 * N);
    for (int k = 0; k < N; ++k) {
      idx_data[k] = (double)(k % 61 + 1);
      idx_data[N + k] = (double)(k % 17 + 1);
    }
    run_iops(
        "traits_iops proven_range",
        [](Builder& b, ValueId iv, ValueId a, ValueId c) {
          const ValueId ca = b.cast(CastOp::ToI32, b.check_index(a, 61));
          const ValueId cc = b.cast(CastOp::ToI32, b.check_index(c, 17));
          const ValueId a0 = b.binary(BinaryOp::ISub, ca, b.constant_i32(1));
          const ValueId m = b.binary(BinaryOp::IMul, a0, b.constant_i32(5));
          const ValueId s = b.binary(BinaryOp::IAdd, m, cc);
          const ValueId n = b.unary(UnaryOp::INeg, s);
          const ValueId cond = b.cmp(CmpOp::Lt, cc, b.constant_i32(9));
          return b.binary(
              BinaryOp::Add,
              b.binary(BinaryOp::Mul,
                       b.cast(CastOp::ToF64, b.select(cond, s, n)),
                       b.cast(CastOp::ToF64,
                              b.binary(BinaryOp::IAdd, iv, b.constant_i32(1)))),
              b.constant(0.0));
        },
        idx_data);

    // NaN/Inf constants in Select/Copy must be rejected before float->int64
    // casts in int_const / irange_of during JIT compilation.
    run_iops(
        "traits_iops nan_const_select",
        [](Builder& b, ValueId, ValueId a, ValueId) {
          const ValueId nan_c =
              b.constant(std::numeric_limits<double>::quiet_NaN());
          const ValueId inf_c =
              b.constant(std::numeric_limits<double>::infinity());
          const ValueId cond = b.cmp(CmpOp::Lt, a, b.constant(10.0));
          const ValueId picked = b.select(cond, a, nan_c);
          return b.select(cond, picked, b.select(cond, inf_c, b.constant(0.0)));
        },
        idx_data);
  }

  // 5. Throwing / checked ops remain rejected by plan_block_loop.
  {
    auto build_for = [](auto&& emit_body) {
      Model M;
      Builder b(M.m);
      M.lp = b.begin_function(FunctionRole::LogProb);
      const ValueId x = b.data(Type::vec(70), 0);
      const ValueId y = b.data(Type::vec(70), 70);
      b.for_loop(b.constant_i32(0), b.constant_i32(69), {},
                 [&](ValueId iv, const std::vector<ValueId>&) {
                   emit_body(b, b.extract(x, {iv}), b.extract(y, {iv}));
                   return std::vector<ValueId>{};
                 });
      OpId loop_oi{};
      for (OpId oi : M.m.region(M.m.functions[M.lp].body).ops)
        if (M.m.op(oi).kind == OpKind::For) {
          M.m.or_op_law(oi, kForBlock);
          loop_oi = oi;
        }
      return std::make_pair(std::move(M), loop_oi);
    };
    {
      auto [M, oi] = build_for([](Builder& b, ValueId a, ValueId c) {
        const ValueId ia = b.cast(CastOp::ToI32, a);
        const ValueId ic = b.cast(CastOp::ToI32, c);
        b.target_add(b.cast(CastOp::ToF64, b.binary(BinaryOp::IDiv, ia, ic)));
      });
      expect_true(
          "reject IDiv in plan_block_loop",
          !plan_block_loop(M.m, M.m.functions[M.lp], M.m.op(oi).first_region));
    }
    {
      auto [M, oi] = build_for([](Builder& b, ValueId a, ValueId c) {
        const ValueId ia = b.cast(CastOp::ToI32, a);
        const ValueId ic = b.cast(CastOp::ToI32, c);
        b.target_add(b.cast(CastOp::ToF64, b.binary(BinaryOp::IMod, ia, ic)));
      });
      expect_true(
          "reject IMod in plan_block_loop",
          !plan_block_loop(M.m, M.m.functions[M.lp], M.m.op(oi).first_region));
    }
    {
      auto [M, oi] = build_for([](Builder& b, ValueId a, ValueId) {
        const ValueId v = b.emit1(OpKind::Unary, (uint16_t)UnaryOp::Log1p, {a},
                                  Type::scalar(), kLog1pChecked);
        b.target_add(v);
      });
      expect_true(
          "reject checked Log1p in plan_block_loop",
          !plan_block_loop(M.m, M.m.functions[M.lp], M.m.op(oi).first_region));
    }
    {
      auto [M, oi] = build_for([](Builder& b, ValueId a, ValueId) {
        const ValueId v = b.emit1(OpKind::Unary, (uint16_t)UnaryOp::Log1m, {a},
                                  Type::scalar(), 0, 0, kMayThrow);
        b.target_add(v);
      });
      expect_true(
          "reject throwing Log1m in plan_block_loop",
          !plan_block_loop(M.m, M.m.functions[M.lp], M.m.op(oi).first_region));
    }
    {
      auto [M, oi] = build_for([](Builder& b, ValueId a, ValueId c) {
        const ValueId v = b.emit1(OpKind::Binary, (uint16_t)BinaryOp::Lbeta,
                                  {a, c}, Type::scalar(), 0, 0, kMayThrow);
        b.target_add(v);
      });
      expect_true(
          "reject throwing Lbeta in plan_block_loop",
          !plan_block_loop(M.m, M.m.functions[M.lp], M.m.op(oi).first_region));
    }
    {
      auto [M, oi] = build_for([](Builder& b, ValueId a, ValueId) {
        const ValueId v = b.emit1(OpKind::Unary, (uint16_t)UnaryOp::Table, {a},
                                  Type::scalar(), OP_INV_SQRT);
        b.target_add(v);
      });
      expect_true(
          "reject Table in plan_block_loop",
          !plan_block_loop(M.m, M.m.functions[M.lp], M.m.op(oi).first_region));
    }
    // Aliased active adjoint cells for non-inline BinaryRule pullbacks
    // (Lbeta/Atan2/Hypot) must be rejected by plan_block_loop directly.
    for (const BinaryOp op :
         {BinaryOp::Atan2, BinaryOp::Hypot, BinaryOp::Lbeta}) {
      Model M;
      Builder b(M.m);
      M.lp = b.begin_function(FunctionRole::LogProb);
      const ValueId mu = b.param(Type::scalar());
      const ValueId y_val = b.constant(0.5);
      const ValueId seed = b.constant(1.0);
      const uint32_t aux =
          (uint32_t)op | (1u << 16) | (1u << 17);  // act_a & act_b
      b.for_loop(b.constant_i32(0), b.constant_i32(69), {},
                 [&](ValueId, const std::vector<ValueId>&) {
                   b.emit(OpKind::AdjAccum, (uint16_t)AdjMode::BinaryRule,
                          {mu, mu, mu, mu, y_val, seed}, {}, aux, 0, 0);
                   return std::vector<ValueId>{};
                 });
      OpId loop_oi{};
      for (OpId oi : M.m.region(M.m.functions[M.lp].body).ops)
        if (M.m.op(oi).kind == OpKind::For) {
          M.m.or_op_law(oi, kForBlock);
          loop_oi = oi;
        }
      layout_values(M.m);
      Function& fn = M.m.functions[M.lp];
      fn.val_to_adj_cell.assign(M.m.types.size(), kNone);
      fn.val_to_adj_cell[mu.v] = 0;
      fn.adj_cell_offset = {0};
      fn.n_adj = 1;
      expect_true(
          std::string("reject aliased BinaryRule ") + binary_op_name(op),
          !plan_block_loop(M.m, fn, M.m.op(loop_oi).first_region));
    }
  }
}

// A loop that only sums or Ors one term per trip becomes a block loop that
// adds into a scalar cell, and its reverse a block loop that recomputes the
// terms (ReverseAd::plan_reduce_loops), or the forward loop itself when the
// sums' adjoint is the seed (`lp` reaches the target only through Adds;
// `lp * 1.0` does not). Committed lane by lane in trip
// order, the forward gives the scalar loop's bits: the compensated TwoSum
// pair, the plain sum and the Or, for trip counts around the 64-lane block
// and a non-finite term. The interpreter and the JIT agree bit for bit.
void test_reduce_loop_block() {
  const double inf = std::numeric_limits<double>::infinity();
  constexpr int kMax = 130;
  for (const int n : {0, 1, 8, 9, 64, 65, 128, 130}) {
    for (const int variant : {0, 1, 2}) {
      const bool nonfinite = variant == 1, fused = variant != 2;
      if (nonfinite && n < 9) continue;
      const std::string tag = "reduce_loop n=" + std::to_string(n) +
                              (nonfinite ? " inf" : "") +
                              (fused ? "" : " unfused");
      std::vector<double> pt(kMax + 1);
      pt[0] = 1.7;  // mu
      for (int k = 0; k < kMax; ++k)
        // Large terms that cancel and small ones that a plain sum would
        // round away.
        pt[k + 1] = k % 4 == 1   ? 3.0e15 + 7.0 * k
                    : k % 4 == 3 ? -3.0e15 - 5.0 * k
                                 : 0.25 + 0.37 * k;
      // The Or is true only in the last trip, the tail of a block.
      if (n > 0) pt[n] = 1000.0;
      if (nonfinite) pt[n / 2 + 1] = inf;
      auto M = std::make_unique<Model>();
      Builder b(M->m);
      M->lp = b.begin_function(FunctionRole::LogProb);
      const ValueId mu = b.param(Type::scalar());
      const ValueId x = b.param(Type::vec(kMax));
      const ValueId zero = b.constant(0.0), inf_c = b.constant(inf);
      const ValueId half = b.constant(0.5);
      Type i1 = Type::scalar(Elem::I1);
      i1.flags = kData;
      const uint32_t at = (uint32_t)M->m.pool.size();
      M->m.pool.push_back(0.0);
      const ValueId no = b.emit1(OpKind::Const, 0, {}, i1, at);
      const ValueId r = b.binary(BinaryOp::Add, mu, b.constant(3.0));
      const auto out = b.for_loop(
          b.constant_i32(0), b.constant_i32(n - 1), {zero, zero, zero, no},
          [&](ValueId iv, const std::vector<ValueId>& c) {
            const ValueId xi = b.extract(x, {iv});
            // The compensated TwoSum step (emit_twosum_step).
            const ValueId t = b.binary(BinaryOp::MultiplyLog, xi, r);
            const ValueId s = b.binary(BinaryOp::Add, c[0], t);
            const ValueId v = b.binary(BinaryOp::Sub, s, c[0]);
            const ValueId sv = b.binary(BinaryOp::Sub, s, v);
            const ValueId e =
                b.binary(BinaryOp::Add, b.binary(BinaryOp::Sub, c[0], sv),
                         b.binary(BinaryOp::Sub, t, v));
            const ValueId fin =
                b.cmp(CmpOp::Lt, b.unary(UnaryOp::Fabs, s), inf_c);
            const ValueId cc =
                b.binary(BinaryOp::Add, c[1], b.select(fin, e, zero));
            const ValueId p = b.binary(BinaryOp::Add, c[2],
                                       b.binary(BinaryOp::Sub, mu, half));
            const ValueId o = b.binary(
                BinaryOp::Or, c[3], b.cmp(CmpOp::Eq, xi, b.constant(1000.0)));
            return std::vector<ValueId>{s, cc, p, o};
          });
      const ValueId lp =
          b.binary(BinaryOp::Add,
                   b.binary(BinaryOp::Add,
                            b.binary(BinaryOp::Add, out[0], out[1]), out[2]),
                   b.select(out[3], mu, b.unary(UnaryOp::Neg, mu)));
      b.target_add(fused ? lp : b.binary(BinaryOp::Mul, lp, b.constant(1.0)));
      AdOptions aopt;
      aopt.joint = true;
      M->ad = build_reverse_ad(M->m, M->lp, aopt);
      lower_to_core(M->m);
      // The forward has a block loop and nothing goes on the tape.
      bool block = false, tape = false;
      std::function<void(RegionId)> scan = [&](RegionId rg) {
        for (OpId oi : M->m.region(rg).ops) {
          const stanli::ir::Op op = M->m.op(oi);
          block = block || (op.kind == OpKind::For && op.n_out == 0 &&
                            (op.law & kForBlock));
          tape = tape || op.kind == OpKind::TapePushF64;
          for (int k = 0; k < op.n_regions; ++k) scan(op.region_id(k));
        }
      };
      scan(M->m.functions[M->ad.fwdbwd_fn].body);
      // Every engine runs the loops in blocks: one when the forward pulls
      // back each trip itself, else the forward and the reverse. A loop
      // shorter than one block stays a scalar loop (plan_reduce_loops).
      size_t planned = 0;
      for (const BlockLoopPlanEntry& e : plan_module_block_loops(M->m))
        planned += e.fn_idx == M->ad.fwdbwd_fn;
      if (n >= 64) {
        expect_true(tag + " block loop", block);
        expect_true(tag + " no tape", !tape);
        expect_true(tag + " loops planned", planned == (fused ? 1u : 2u));
      }

      // The scalar loop's value.
      double s = 0.0, c = 0.0, p = 0.0, dmu = 0.0, dmu_c = 0.0, scale = 1.0;
      bool any = false;
      const double rv = pt[0] + 3.0;
      for (int k = 0; k < n; ++k) {
        const double xi = pt[k + 1];
        const double t = binary_value(BinaryOp::MultiplyLog, xi, rv);
        const double s2 = s + t, v = s2 - s;
        const double e = (s - (s2 - v)) + (t - v);
        c = c + (std::fabs(s2) < inf ? e : 0.0);
        s = s2;
        p = p + (pt[0] - 0.5);
        any = any || xi == 1000.0;
        const double d = xi / rv + 1.0, d2 = dmu + d, dv = d2 - dmu;
        dmu_c += (dmu - (d2 - dv)) + (d - dv);
        dmu = d2;
        scale += std::fabs(d);
      }
      const double want = ((s + c) + p) + (any ? pt[0] : -pt[0]);
      dmu += dmu_c + (any ? 1.0 : -1.0);
      // The joint forward and reverse (ad.fwdbwd_fn).
      auto run = runner(*M);
      std::vector<double> g(pt.size());
      const double got = run->gradient(pt.data(), 1.0, g.data());
      expect_true(tag + " lp == scalar loop",
                  std::memcmp(&got, &want, sizeof(double)) == 0);
      if (!nonfinite)
        expect_true(tag + " d/dmu", std::fabs(g[0] - dmu) <= 1e-14 * scale);
      if (jit_available()) {
        JitPolicy pol;
        pol.mode = JitMode::Force;
        JitEntries en;
        en.fwd = M->ad.fwdbwd_fn;
        auto code = JitRunner::compile(M->m, en, pol, tag.c_str());
        expect_true(tag + " JIT compiles", code && code->compiled());
        auto rj = runner(*M);
        rj->set_jit(code);
        std::vector<double> gj(pt.size());
        const double lj = rj->gradient(pt.data(), 1.0, gj.data());
        expect_true(tag + " lp interp==JIT",
                    std::memcmp(&lj, &got, sizeof(double)) == 0);
        expect_true(tag + " grad interp==JIT",
                    gj.size() == g.size() &&
                        std::memcmp(gj.data(), g.data(),
                                    g.size() * sizeof(double)) == 0);
      }
    }
  }
}

// A loop that writes one term per trip at the trip's own index (a map)
// becomes a forward block loop that adds each term into a vector cell
// holding -0.0, and a reverse block loop that recomputes the terms with the
// element's adjoint as the seed (ReverseAd::plan_reduce_loops). The vector
// has the scalar loop's bits, a -0.0 term included, for trip counts around
// the 64-lane block; the interpreter and the JIT agree bit for bit.
void test_map_loop_block() {
  for (const int n : {1, 9, 64, 65, 130}) {
    const std::string tag = "map_loop n=" + std::to_string(n);
    std::vector<double> pt((size_t)n + 1);
    pt[0] = 1.7;  // mu
    for (int k = 0; k < n; ++k) pt[(size_t)k + 1] = 0.25 + 0.37 * k - 9.0;
    pt[1] = -0.0;  // a -0.0 term: 1 / out[0] is -inf
    auto M = std::make_unique<Model>();
    Builder b(M->m);
    M->lp = b.begin_function(FunctionRole::LogProb);
    const ValueId mu = b.param(Type::scalar());
    const ValueId x = b.param(Type::vec(n));
    const ValueId r = b.binary(BinaryOp::Add, mu, b.constant(3.0));
    const auto out = b.for_loop(
        b.constant_i32(0), b.constant_i32(n - 1),
        {b.constant_vec(std::vector<double>((size_t)n, 5.0))},
        [&](ValueId iv, const std::vector<ValueId>& c) {
          const ValueId t = b.binary(BinaryOp::Mul, b.extract(x, {iv}), r);
          return std::vector<ValueId>{b.insert(c[0], {iv}, t)};
        });
    ValueId lp = b.constant(0.0);
    for (int k = 0; k < n; ++k)
      lp = b.binary(
          BinaryOp::Add, lp,
          b.binary(BinaryOp::Mul, b.extract(out[0], {b.constant_i32(k)}),
                   b.constant(k + 1.0)));
    const ValueId neg0 = b.cmp(CmpOp::Lt,
                               b.binary(BinaryOp::Div, b.constant(1.0),
                                        b.extract(out[0], {b.constant_i32(0)})),
                               b.constant(0.0));
    lp = b.binary(BinaryOp::Add, lp, b.select(neg0, mu, b.constant(0.0)));
    b.target_add(lp);
    AdOptions aopt;
    aopt.joint = true;
    M->ad = build_reverse_ad(M->m, M->lp, aopt);
    lower_to_core(M->m);
    bool tape = false;
    std::function<void(RegionId)> scan = [&](RegionId rg) {
      for (OpId oi : M->m.region(rg).ops) {
        const stanli::ir::Op op = M->m.op(oi);
        tape = tape || op.kind == OpKind::TapePushF64;
        for (int k = 0; k < op.n_regions; ++k) scan(op.region_id(k));
      }
    };
    scan(M->m.functions[M->ad.fwdbwd_fn].body);
    size_t planned = 0;
    for (const BlockLoopPlanEntry& e : plan_module_block_loops(M->m))
      planned += e.fn_idx == M->ad.fwdbwd_fn;
    if (n >= 64) {  // a shorter loop stays a scalar loop
      expect_true(tag + " no tape", !tape);
      expect_true(tag + " both loops planned", planned == 2);
    }

    const double rv = pt[0] + 3.0;
    double want = 0.0, dmu = 0.0;
    for (int k = 0; k < n; ++k) {
      want = want + (pt[(size_t)k + 1] * rv) * (k + 1.0);
      dmu += pt[(size_t)k + 1] * (k + 1.0);
    }
    want = want + pt[0];  // out[0] is -0.0
    dmu += 1.0;
    auto run = runner(*M);
    std::vector<double> g(pt.size());
    const double got = run->gradient(pt.data(), 1.0, g.data());
    // The passes may reassociate the long sum after the loop; a lost sign
    // of zero would move lp by mu.
    expect_true(tag + " lp",
                std::fabs(got - want) <= 1e-15 * n * std::fabs(want));
    expect_true(tag + " d/dmu", std::fabs(g[0] - dmu) <= 1e-12 * n * n);
    for (int k = 0; k < n; ++k)
      expect_true(tag + " d/dx", g[(size_t)k + 1] == rv * (k + 1.0));
    if (jit_available()) {
      JitPolicy pol;
      pol.mode = JitMode::Force;
      JitEntries en;
      en.fwd = M->ad.fwdbwd_fn;
      auto code = JitRunner::compile(M->m, en, pol, tag.c_str());
      expect_true(tag + " JIT compiles", code && code->compiled());
      auto rj = runner(*M);
      rj->set_jit(code);
      std::vector<double> gj(pt.size());
      const double lj = rj->gradient(pt.data(), 1.0, gj.data());
      expect_true(tag + " lp interp==JIT",
                  std::memcmp(&lj, &got, sizeof(double)) == 0);
      expect_true(
          tag + " grad interp==JIT",
          std::memcmp(gj.data(), g.data(), g.size() * sizeof(double)) == 0);
    }
  }
}

// Uniform-arm skipping (plan_arm_skips): where a Select's condition is the
// same on every lane of a block, the interpreter skips the ops of the arm
// that no lane takes, and a skipped write to a shadow leaves the bits that
// it would have written. The JIT never skips, so the two agree bit for bit
// when every block is uniformly true, uniformly false or mixed, on the
// partial block at the tail, with a negative invariant and with an infinite
// one. These fills assume nothing finite; test_block_arm_skip_finite covers
// a guard whose fill does (ArmGuard::finite).
void test_block_logit_hypot_phi_inv_phi() {
  constexpr int N = 135;  // two full blocks + tail of 7
  auto M = std::make_unique<Model>();
  Builder b(M->m);
  M->lp = b.begin_function(FunctionRole::LogProb);
  const ValueId a = b.param(Type::scalar());
  const ValueId bp = b.param(Type::scalar());
  const ValueId ps = b.param(Type::vec(N));
  const ValueId xs = b.param(Type::vec(N));
  b.for_loop(
      b.constant_i32(0), b.constant_i32(N - 1), {},
      [&](ValueId iv, const std::vector<ValueId>&) {
        const ValueId pi = b.extract(ps, {iv});
        const ValueId xi = b.extract(xs, {iv});
        const ValueId lg = b.unary(UnaryOp::Logit, pi);
        const ValueId hy =
            b.binary(BinaryOp::Hypot, b.binary(BinaryOp::Add, a, xi),
                     b.binary(BinaryOp::Add, bp, xi));
        const ValueId ph = b.unary(UnaryOp::Phi, xi);
        const ValueId ip = b.unary(UnaryOp::InvPhi, pi);
        b.target_add(b.binary(BinaryOp::Add, b.binary(BinaryOp::Add, lg, hy),
                              b.binary(BinaryOp::Add, ph, ip)));
        return std::vector<ValueId>{};
      });
  OpId loop_oi{};
  for (OpId oi : M->m.region(M->m.functions[M->lp].body).ops)
    if (M->m.op(oi).kind == OpKind::For) {
      M->m.or_op_law(oi, kForBlock);
      loop_oi = oi;
    }
  AdOptions aopt;
  aopt.joint = true;
  M->ad = build_reverse_ad(M->m, M->lp, aopt);
  lower_to_core(M->m);
  bool eligible = false;
  for (OpId oi : M->m.region(M->m.functions[M->ad.fwdbwd_fn].body).ops)
    if (M->m.op(oi).kind == OpKind::For && (M->m.op(oi).law & kForBlock))
      eligible |= plan_block_loop(M->m, M->m.functions[M->ad.fwdbwd_fn],
                                  M->m.op(oi).first_region);
  (void)loop_oi;
  expect_true("logit_hypot_phi_inv_phi block loop eligible", eligible);

  std::shared_ptr<const JitRunner> code;
  if (jit_available()) {
    JitPolicy pol;
    pol.mode = JitMode::Force;
    JitEntries en;
    en.fwd = M->ad.fwdbwd_fn;
    code = JitRunner::compile(M->m, en, pol, "logit_hypot_phi_inv_phi");
    expect_true("logit_hypot_phi_inv_phi JIT compiles",
                code && code->compiled());
  }

  std::vector<double> pt(2 + 2 * N);
  pt[0] = 0.3;
  pt[1] = -0.4;
  for (int k = 0; k < N; ++k) {
    pt[2 + (size_t)k] = 0.05 + 0.9 * ((double)k / (double)(N - 1));
    pt[2 + N + (size_t)k] = -2.0 + 4.0 * ((double)k / (double)(N - 1));
  }
  {
    auto run = runner(*M);
    std::vector<double> g(pt.size());
    const double lp = run->gradient(pt.data(), 1.0, g.data());
    expect_true("logit_hypot_phi_inv_phi finite lp", std::isfinite(lp));
    if (code) {
      auto rj = runner(*M);
      rj->set_jit(code);
      std::vector<double> gj(pt.size());
      const double lpj = rj->gradient(pt.data(), 1.0, gj.data());
      expect_true("logit_hypot_phi_inv_phi lp interp==JIT",
                  std::memcmp(&lpj, &lp, sizeof(double)) == 0);
      expect_true(
          "logit_hypot_phi_inv_phi grad interp==JIT",
          std::memcmp(gj.data(), g.data(), g.size() * sizeof(double)) == 0);
    }
  }

  // Domain rejection / NaN lane fallback (Phi NaN, inv_Phi < 0, inv_Phi > 1).
  const double nan = std::numeric_limits<double>::quiet_NaN();
  for (int case_id = 0; case_id < 3; ++case_id) {
    auto bad = pt;
    if (case_id == 0) bad[2 + N + 70] = nan;  // Phi(NaN) in 2nd full block
    if (case_id == 1) bad[2 + 10] = -0.1;     // inv_Phi(-0.1) in 1st block
    if (case_id == 2) bad[2 + 132] = 1.1;     // inv_Phi(1.1) in tail
    bool vm_threw = false, jit_threw = false;
    try {
      auto run = runner(*M);
      std::vector<double> g(bad.size());
      (void)run->gradient(bad.data(), 1.0, g.data());
    } catch (const std::exception&) {
      vm_threw = true;
    }
    expect_true("logit_hypot_phi_inv_phi invalid lane VM throws", vm_threw);
    if (code) {
      try {
        auto rj = runner(*M);
        rj->set_jit(code);
        std::vector<double> gj(bad.size());
        (void)rj->gradient(bad.data(), 1.0, gj.data());
      } catch (const std::exception&) {
        jit_threw = true;
      }
      expect_true("logit_hypot_phi_inv_phi invalid lane JIT throws", jit_threw);
    }
  }

  // Verify LogMix domain-error preservation (theta = -0.1 throws identically
  // in blocked and scalar execution).
  for (bool blk : {false, true}) {
    auto LM = std::make_unique<Model>();
    Builder lb(LM->m);
    LM->lp = lb.begin_function(FunctionRole::LogProb);
    const ValueId th = lb.param(Type::vec(70));
    const ValueId a0 = lb.constant(-1.0);
    const ValueId b0 = lb.constant(-2.0);
    lb.for_loop(lb.constant_i32(0), lb.constant_i32(69), {},
                [&](ValueId iv, const std::vector<ValueId>&) {
                  const ValueId ti = lb.extract(th, {iv});
                  const ValueId lm =
                      lb.emit1(OpKind::Ternary, (uint16_t)TernaryOp::LogMix,
                               {ti, a0, b0}, Type::scalar());
                  lb.target_add(lm);
                  return std::vector<ValueId>{};
                });
    if (blk) {
      for (OpId oi : LM->m.region(LM->m.functions[LM->lp].body).ops)
        if (LM->m.op(oi).kind == OpKind::For) LM->m.or_op_law(oi, kForBlock);
    }
    AdOptions la;
    la.joint = true;
    LM->ad = build_reverse_ad(LM->m, LM->lp, la);
    lower_to_core(LM->m);
    std::vector<double> thv(70, 0.4);
    thv[12] = -0.1;
    bool threw = false;
    try {
      auto run = runner(*LM);
      std::vector<double> g(thv.size());
      (void)run->gradient(thv.data(), 1.0, g.data());
    } catch (const std::exception&) {
      threw = true;
    }
    expect_true(blk ? "log_mix theta=-0.1 blocked throws"
                    : "log_mix theta=-0.1 scalar throws",
                threw);
  }
}

void test_block_fmax_fmin_and_callouts() {
  constexpr int N = 135;  // two full 64-lane blocks + partial/tail
  auto M = std::make_unique<Model>();
  Builder b(M->m);
  M->lp = b.begin_function(FunctionRole::LogProb);
  const ValueId a = b.param(Type::scalar());
  const ValueId b_p = b.param(Type::scalar());
  const ValueId th = b.param(Type::scalar());
  const ValueId xs = b.param(Type::vec(N));
  const ValueId ys = b.param(Type::vec(N));
  b.for_loop(
      b.constant_i32(0), b.constant_i32(N - 1), {},
      [&](ValueId iv, const std::vector<ValueId>&) {
        const ValueId xi = b.extract(xs, {iv});
        const ValueId yi = b.extract(ys, {iv});
        const ValueId ax = b.binary(BinaryOp::Add, a, xi);
        const ValueId by = b.binary(BinaryOp::Add, b_p, yi);
        const ValueId mx = b.binary(BinaryOp::Fmax, ax, by);
        const ValueId mn = b.binary(BinaryOp::Fmin, ax, by);
        const ValueId lse = b.binary(BinaryOp::LogSumExp, mx, mn);
        const ValueId lde =
            b.binary(BinaryOp::LogDiffExp,
                     b.binary(BinaryOp::Add, mx, b.constant(2.0)), mn);
        const ValueId pos_y = b.binary(BinaryOp::Fmax, by, b.constant(0.25));
        const ValueId ml = b.binary(BinaryOp::MultiplyLog, ax, pos_y);
        const ValueId lm = b.emit1(OpKind::Ternary, (uint16_t)TernaryOp::LogMix,
                                   {th, lse, lde}, Type::scalar());
        b.target_add(b.binary(BinaryOp::Add, lm, ml));
        return std::vector<ValueId>{};
      });
  for (OpId oi : M->m.region(M->m.functions[M->lp].body).ops)
    if (M->m.op(oi).kind == OpKind::For) M->m.or_op_law(oi, kForBlock);
  AdOptions aopt;
  aopt.joint = true;
  M->ad = build_reverse_ad(M->m, M->lp, aopt);
  lower_to_core(M->m);

  std::shared_ptr<const JitRunner> code;
  if (jit_available()) {
    JitPolicy pol;
    pol.mode = JitMode::Force;
    JitEntries en;
    en.fwd = M->ad.fwdbwd_fn;
    code = JitRunner::compile(M->m, en, pol, "fmax_fmin_callouts");
    expect_true("fmax_fmin_callouts JIT compiles", code && code->compiled());
  }

  const double inf = std::numeric_limits<double>::infinity();
  const double nan = std::numeric_limits<double>::quiet_NaN();
  for (int mode : {0, 1}) {  // 0 finite, 1 with NaN/Inf/signed-zero lanes
    std::vector<double> pt(3 + 2 * N);
    pt[0] = 0.7;
    pt[1] = -0.3;
    pt[2] = 0.4;
    for (int k = 0; k < N; ++k) {
      pt[3 + (size_t)k] = 0.5 + 0.02 * (k % 17);
      pt[3 + N + (size_t)k] = -0.2 + 0.015 * (k % 13);
    }
    if (mode == 1) {
      pt[3 + 5] = nan;
      pt[3 + N + 5] = 1.0;
      pt[3 + 11] = 1.0;
      pt[3 + N + 11] = nan;
      pt[3 + 17] = nan;
      pt[3 + N + 17] = nan;
      pt[3 + 23] = -0.7;     // ax = 0.0
      pt[3 + N + 23] = 0.3;  // by = 0.0
      pt[3 + 29] = inf;
      pt[3 + N + 29] = 2.0;
    }
    if (mode == 0) {
      auto run = runner(*M);
      std::vector<double> g(pt.size());
      const double lp = run->gradient(pt.data(), 1.0, g.data());
      expect_true("fmax_fmin_callouts finite lp", std::isfinite(lp));
      if (code) {
        auto rj = runner(*M);
        rj->set_jit(code);
        std::vector<double> gj(pt.size());
        const double lpj = rj->gradient(pt.data(), 1.0, gj.data());
        expect_true("fmax_fmin_callouts lp interp==JIT",
                    std::memcmp(&lpj, &lp, sizeof(double)) == 0);
        expect_true(
            "fmax_fmin_callouts grad interp==JIT",
            std::memcmp(gj.data(), g.data(), g.size() * sizeof(double)) == 0);
      }
    } else {
      // NaN log-density fed into log_mix must throw identically in VM and JIT.
      bool vm_threw = false, jit_threw = false;
      try {
        auto run = runner(*M);
        std::vector<double> g(pt.size());
        (void)run->gradient(pt.data(), 1.0, g.data());
      } catch (const std::exception&) {
        vm_threw = true;
      }
      expect_true("fmax_fmin_callouts log_mix NaN VM throws", vm_threw);
      if (code) {
        try {
          auto rj = runner(*M);
          rj->set_jit(code);
          std::vector<double> gj(pt.size());
          (void)rj->gradient(pt.data(), 1.0, gj.data());
        } catch (const std::exception&) {
          jit_threw = true;
        }
        expect_true("fmax_fmin_callouts log_mix NaN JIT throws", jit_threw);
      }
    }
  }
}

void test_block_arm_skip() {
  constexpr int N = 130;  // two full blocks and a tail of two
  auto M = std::make_unique<Model>();
  Builder b(M->m);
  M->lp = b.begin_function(FunctionRole::LogProb);
  const ValueId mu = b.param(Type::scalar());
  const ValueId sg = b.param(Type::scalar());
  const ValueId x = b.param(Type::vec(N));
  b.for_loop(b.constant_i32(0), b.constant_i32(N - 1), {},
             [&](ValueId iv, const std::vector<ValueId>&) {
               const ValueId xi = b.extract(x, {iv});
               const ValueId cond = b.cmp(CmpOp::Gt, xi, b.constant(0.0));
               // Each arm does its own work. mu enters the first through an
               // addition, so a skipped pullback into it adds exactly 0.
               const ValueId hi = b.binary(
                   BinaryOp::Add,
                   b.unary(UnaryOp::Exp, b.binary(BinaryOp::Mul, xi, xi)), mu);
               const ValueId w = b.binary(BinaryOp::Mul, xi, sg);
               const ValueId lo =
                   b.binary(BinaryOp::Add, b.binary(BinaryOp::Mul, w, mu),
                            b.unary(UnaryOp::Log1pExp, w));
               b.target_add(b.select(cond, hi, lo));
               return std::vector<ValueId>{};
             });
  for (OpId oi : M->m.region(M->m.functions[M->lp].body).ops)
    if (M->m.op(oi).kind == OpKind::For) M->m.or_op_law(oi, kForBlock);
  AdOptions aopt;
  aopt.joint = true;
  M->ad = build_reverse_ad(M->m, M->lp, aopt);
  lower_to_core(M->m);
  size_t guards = 0, fills = 0;
  for (const BlockLoopPlanEntry& e : plan_module_block_loops(M->m)) {
    guards += e.plan.arm_guards.size();
    for (const auto& sk : e.plan.arm_skips) fills += sk.fill_mask != 0;
  }
  expect_true("arm_skip planned guards", guards >= 2);
  expect_true("arm_skip planned shadow fills", fills >= 1);

  std::shared_ptr<const JitRunner> code;
  if (jit_available()) {
    JitPolicy pol;
    pol.mode = JitMode::Force;
    JitEntries en;
    en.fwd = M->ad.fwdbwd_fn;
    code = JitRunner::compile(M->m, en, pol, "arm_skip");
    expect_true("arm_skip JIT compiles", code && code->compiled());
  }
  const double inf = std::numeric_limits<double>::infinity();
  struct Case {
    const char* name;
    double mu;
    int pattern;  // 0 true, 1 false, 2 mixed block 0, 3 mixed tail
  };
  for (const Case c :
       {Case{"all true", 0.3, 0}, Case{"all false", 0.3, 1},
        Case{"mixed first block", 0.3, 2}, Case{"mixed tail", 0.3, 3},
        Case{"negative mu", -0.7, 1}, Case{"infinite mu", inf, 1}}) {
    const std::string tag = std::string("arm_skip ") + c.name;
    std::vector<double> pt(N + 2);
    pt[0] = c.mu;
    pt[1] = 1.3;
    for (int k = 0; k < N; ++k) {
      const double mag = 0.05 + 0.01 * k;
      bool pos = c.pattern == 0;
      if (c.pattern == 2) pos = k < 64 ? (k % 3 == 0) : false;
      if (c.pattern == 3) pos = k >= 128 && k == 129;
      pt[(size_t)k + 2] = pos ? mag : -mag;
    }
    // The scalar loop's value.
    double want = 0.0, dmu = 0.0;
    for (int k = 0; k < N; ++k) {
      const double xi = pt[(size_t)k + 2];
      const double w = xi * pt[1];
      dmu += xi > 0.0 ? 1.0 : w;
      const double t = xi > 0.0 ? std::exp(xi * xi) + pt[0]
                                : w * pt[0] + std::log1p(std::exp(w));
      want += t;
    }
    auto run = runner(*M);
    std::vector<double> g(pt.size());
    const double got = run->gradient(pt.data(), 1.0, g.data());
    if (std::isfinite(want)) {
      expect_true(tag + " lp",
                  std::fabs(got - want) <= 1e-13 * (1.0 + std::fabs(want)));
      expect_true(tag + " d/dmu", std::fabs(g[0] - dmu) <= 1e-13 * N);
    } else
      expect_true(tag + " lp non-finite", !std::isfinite(got));
    if (code) {
      auto rj = runner(*M);
      rj->set_jit(code);
      std::vector<double> gj(pt.size());
      const double lj = rj->gradient(pt.data(), 1.0, gj.data());
      expect_true(tag + " lp interp==JIT",
                  std::memcmp(&lj, &got, sizeof(double)) == 0);
      expect_true(
          tag + " grad interp==JIT",
          std::memcmp(gj.data(), g.data(), g.size() * sizeof(double)) == 0);
    }
  }
}

// A skipped arm whose fill holds only while an invariant is finite
// (ArmGuard::finite): where cond is false on every lane, s is 0, so the
// untaken arm sg * exp(s * mu) would add t * exp(0 * mu) = t to sg's
// shadow. That holds for a finite mu; for an infinite one 0 * mu is NaN,
// the arm's pullback adds NaN, and the guard must not hold. The JIT never
// skips, so the interpreter must agree with it bit for bit in both cases.
void test_block_arm_skip_finite() {
  constexpr int N = 130;
  auto M = std::make_unique<Model>();
  Builder b(M->m);
  M->lp = b.begin_function(FunctionRole::LogProb);
  const ValueId mu = b.param(Type::scalar());
  const ValueId sg = b.param(Type::scalar());
  const ValueId x = b.param(Type::vec(N));
  b.for_loop(b.constant_i32(0), b.constant_i32(N - 1), {},
             [&](ValueId iv, const std::vector<ValueId>&) {
               const ValueId xi = b.extract(x, {iv});
               const ValueId cond = b.cmp(CmpOp::Gt, xi, b.constant(0.0));
               const ValueId sv = b.select(cond, xi, b.constant(0.0));
               const ValueId hi = b.binary(
                   BinaryOp::Mul, sg,
                   b.unary(UnaryOp::Exp, b.binary(BinaryOp::Mul, sv, mu)));
               const ValueId w = b.binary(BinaryOp::Mul, xi, sg);
               const ValueId lo =
                   b.binary(BinaryOp::Add, b.binary(BinaryOp::Mul, w, mu),
                            b.unary(UnaryOp::Log1pExp, w));
               b.target_add(b.select(cond, hi, lo));
               return std::vector<ValueId>{};
             });
  for (OpId oi : M->m.region(M->m.functions[M->lp].body).ops)
    if (M->m.op(oi).kind == OpKind::For) M->m.or_op_law(oi, kForBlock);
  AdOptions aopt;
  aopt.joint = true;
  M->ad = build_reverse_ad(M->m, M->lp, aopt);
  lower_to_core(M->m);
  size_t finite_guards = 0;
  for (const BlockLoopPlanEntry& e : plan_module_block_loops(M->m))
    for (const auto& g : e.plan.arm_guards)
      finite_guards +=
          std::find(g.finite.begin(), g.finite.end(), mu.v) != g.finite.end();
  expect_true("arm_skip_finite plans a guard on a finite mu",
              finite_guards >= 1);

  std::shared_ptr<const JitRunner> code;
  if (jit_available()) {
    JitPolicy pol;
    pol.mode = JitMode::Force;
    JitEntries en;
    en.fwd = M->ad.fwdbwd_fn;
    code = JitRunner::compile(M->m, en, pol, "arm_skip_finite");
    expect_true("arm_skip_finite JIT compiles", code && code->compiled());
  }
  const double inf = std::numeric_limits<double>::infinity();
  for (const double m0 : {0.4, inf}) {
    const std::string tag =
        std::string("arm_skip_finite mu=") + (std::isinf(m0) ? "inf" : "0.4");
    std::vector<double> pt(N + 2);
    pt[0] = m0;
    pt[1] = 1.3;
    for (int k = 0; k < N; ++k) pt[(size_t)k + 2] = -(0.05 + 0.01 * k);
    auto run = runner(*M);
    std::vector<double> g(pt.size());
    const double got = run->gradient(pt.data(), 1.0, g.data());
    if (std::isinf(m0)) {
      // The untaken arm's pullback adds t * exp(0 * inf) = NaN to sg.
      expect_true(tag + " d/dsg is NaN", std::isnan(g[1]));
    } else {
      double want = 0.0, dsg = 0.0;
      for (int k = 0; k < N; ++k) {
        const double xi = pt[(size_t)k + 2], w = xi * pt[1];
        want += w * m0 + std::log1p(std::exp(w));
        dsg += xi * (m0 + 1.0 / (1.0 + std::exp(-w)));
      }
      expect_true(tag + " lp",
                  std::fabs(got - want) <= 1e-13 * (1.0 + std::fabs(want)));
      expect_true(tag + " d/dsg",
                  std::fabs(g[1] - dsg) <= 1e-12 * (1.0 + std::fabs(dsg)));
    }
    if (code) {
      auto rj = runner(*M);
      rj->set_jit(code);
      std::vector<double> gj(pt.size());
      const double lj = rj->gradient(pt.data(), 1.0, gj.data());
      expect_true(tag + " lp interp==JIT",
                  std::memcmp(&lj, &got, sizeof(double)) == 0);
      expect_true(
          tag + " grad interp==JIT",
          std::memcmp(gj.data(), g.data(), g.size() * sizeof(double)) == 0);
    }
  }
}

void test_chunk_reduce_64() {
  const auto same_bits = [](double a, double b) {
    uint64_t ba = 0, bb = 0;
    std::memcpy(&ba, &a, sizeof(ba));
    std::memcpy(&bb, &b, sizeof(bb));
    return ba == bb;
  };

  // 1. Bitwise interp == JIT parity on 64-lane chunk reduction across
  //    N in {1, 7, 63, 64, 65, 128, 1000}, both reg-fused and SoA,
  //    both kCompensated and non-kCompensated (TargetAdd + outer scalar
  //    shadow).
  for (const bool force_soa : {false, true}) {
    for (const bool comp : {false, true}) {
      for (const int N : {1, 7, 63, 64, 65, 128, 1000}) {
        const std::string tag =
            "chunk64_parity soa=" + std::to_string((int)force_soa) +
            " comp=" + std::to_string((int)comp) + " N=" + std::to_string(N);
        Module m;
        Builder b(m);
        const uint32_t fn_idx = b.begin_function(FunctionRole::LogProb);
        const ValueId x = b.param(Type::vec(N));
        const ValueId s = b.param(Type::scalar());
        const ValueId s_comp = b.param(Type::scalar());
        const ValueId half = b.constant(0.5);
        b.for_loop(
            b.constant_i32(0), b.constant_i32(N - 1), {},
            [&](ValueId iv, const std::vector<ValueId>&) {
              const ValueId xi = b.extract(x, {iv});
              const ValueId term = force_soa
                                       ? b.unary(UnaryOp::Log, xi)
                                       : b.binary(BinaryOp::Mul, xi, half);
              b.target_add(term);
              if (comp)
                m.or_op_flags(OpId{(uint32_t)m.num_ops() - 1}, kCompensated);
              b.emit(OpKind::AdjAccum, (uint16_t)AdjMode::Whole, {s, term}, {},
                     0, 0, comp ? (kEffect | kCompensated) : kEffect);
              return std::vector<ValueId>{};
            });
        for (OpId oi : m.region(m.functions[fn_idx].body).ops)
          if (m.op(oi).kind == OpKind::For)
            m.or_op_law(oi, kForBlock | kForChunkReduce);
        Function& fn = m.functions[fn_idx];
        fn.val_to_adj_cell.assign(m.types.size(), kNone);
        fn.val_to_adj_cell[s.v] = 0;
        fn.val_to_adj_cell[s_comp.v] = 1;
        fn.adj_cell_offset = {0, 1};
        fn.comp_cell = {1, kNone};
        fn.n_adj_cells = 2;
        fn.n_adj = 2;
        layout_values(m);

        std::vector<double> vals_i((size_t)m.n_vals, 0.0);
        for (int k = 0; k < N; ++k)
          vals_i[(size_t)m.val_offset[x.v] + (size_t)k] =
              1.125 + 0.0137 * (double)k;
        std::vector<double> adj_i(2, 0.0);
        IrFrame fi;
        fi.vals = vals_i.data();
        fi.n_vals = m.n_vals;
        fi.adj = adj_i.data();
        fi.n_adj = fn.n_adj;
        fi.pool = m.pool.data();
        expect_true(tag + " interp rc == 0", interpret(m, fn_idx, fi) == 0);

        if (jit_available()) {
          JitPolicy pol;
          pol.mode = JitMode::Force;
          JitEntries e;
          e.fwd = fn_idx;
          auto code = JitRunner::compile(m, e, pol, tag.c_str());
          expect_true(tag + " JIT compiles", code && code->compiled());
          std::vector<double> vals_j = vals_i;
          std::vector<double> adj_j(2, 0.0);
          IrFrame fj;
          fj.vals = vals_j.data();
          fj.n_vals = m.n_vals;
          fj.adj = adj_j.data();
          fj.n_adj = fn.n_adj;
          fj.pool = m.pool.data();
          expect_true(tag + " JIT rc == 0", code->run(m, fn_idx, fj) == 0);
          expect_true(tag + " lp bits", same_bits(fi.lp, fj.lp));
          expect_true(tag + " lp_comp bits", same_bits(fi.lp_comp, fj.lp_comp));
          expect_true(tag + " adj[0] bits", same_bits(adj_i[0], adj_j[0]));
          expect_true(tag + " adj[1] bits", same_bits(adj_i[1], adj_j[1]));
        }
      }
    }
  }

  // 2. SelectRoute: all-false chunk preserves -0.0 in BOTH compensated and
  //    non-compensated modes (reg-fused and SoA); mixed chunk matches bitwise.
  for (const bool force_soa : {false, true}) {
    for (const bool comp : {false, true}) {
      for (const bool all_false : {true, false}) {
        constexpr int N = 128;
        const std::string tag =
            "chunk64_select_route soa=" + std::to_string((int)force_soa) +
            " comp=" + std::to_string((int)comp) +
            " all_false=" + std::to_string((int)all_false);
        Module m;
        Builder b(m);
        const uint32_t fn_idx = b.begin_function(FunctionRole::LogProb);
        const ValueId x = b.param(Type::vec(N));
        const ValueId acc = b.param(Type::scalar());
        const ValueId acc_comp = b.param(Type::scalar());
        const ValueId zero = b.constant(0.0);
        const ValueId one = b.constant(1.0);
        b.for_loop(b.constant_i32(0), b.constant_i32(N - 1), {},
                   [&](ValueId iv, const std::vector<ValueId>&) {
                     if (force_soa) (void)b.unary(UnaryOp::Log, one);
                     const ValueId xi = b.extract(x, {iv});
                     const ValueId cond = b.cmp(CmpOp::Lt, xi, zero);
                     b.emit(OpKind::AdjAccum, (uint16_t)AdjMode::SelectRoute,
                            {acc, cond, xi}, {}, 1, 0,
                            comp ? (kEffect | kCompensated) : kEffect);
                     return std::vector<ValueId>{};
                   });
        for (OpId oi : m.region(m.functions[fn_idx].body).ops)
          if (m.op(oi).kind == OpKind::For)
            m.or_op_law(oi, kForBlock | kForChunkReduce);
        Function& fn = m.functions[fn_idx];
        fn.val_to_adj_cell.assign(m.types.size(), kNone);
        fn.val_to_adj_cell[acc.v] = 0;
        fn.val_to_adj_cell[acc_comp.v] = 1;
        fn.adj_cell_offset = {0, 1};
        fn.comp_cell = {1, kNone};
        fn.n_adj_cells = 2;
        fn.n_adj = 2;
        layout_values(m);

        std::vector<double> vals_i((size_t)m.n_vals, 0.0);
        for (int k = 0; k < N; ++k) {
          // If !all_false, chunk 0 is all-false and chunk 1 has mixed signs.
          const double v = (!all_false && k >= 64 && (k % 3 == 0))
                               ? -(0.3 + 0.01 * k)
                               : (1.0 + 0.01 * k);
          vals_i[(size_t)m.val_offset[x.v] + (size_t)k] = v;
        }
        std::vector<double> adj_i(2, -0.0);
        IrFrame fi;
        fi.vals = vals_i.data();
        fi.n_vals = m.n_vals;
        fi.adj = adj_i.data();
        fi.n_adj = fn.n_adj;
        fi.pool = m.pool.data();
        expect_true(tag + " interp rc == 0", interpret(m, fn_idx, fi) == 0);
        if (all_false) {
          expect_true(tag + " interp adj == -0.0", same_bits(adj_i[0], -0.0));
          expect_true(tag + " interp comp == -0.0", same_bits(adj_i[1], -0.0));
        }
        if (jit_available()) {
          JitPolicy pol;
          pol.mode = JitMode::Force;
          JitEntries e;
          e.fwd = fn_idx;
          auto code = JitRunner::compile(m, e, pol, tag.c_str());
          expect_true(tag + " JIT compiles", code && code->compiled());
          std::vector<double> vals_j = vals_i;
          std::vector<double> adj_j(2, -0.0);
          IrFrame fj;
          fj.vals = vals_j.data();
          fj.n_vals = m.n_vals;
          fj.adj = adj_j.data();
          fj.n_adj = fn.n_adj;
          fj.pool = m.pool.data();
          expect_true(tag + " JIT rc == 0", code->run(m, fn_idx, fj) == 0);
          expect_true(tag + " adj[0] bits", same_bits(adj_i[0], adj_j[0]));
          expect_true(tag + " adj[1] bits", same_bits(adj_i[1], adj_j[1]));
        }
      }
    }
  }

  // 3. cold_replay on a throwing lane inside chunk 1 (lanes 81 and 95 of
  // N=130):
  //    chunk 0 [0..64) commits via 64-lane chunk reduction, chunk 1 replays
  //    in exact scalar order up to first failing lane 81 (not 95), keeping the
  //    pre-throw writes (target, shadow, and indexed adjoint) of lane 81 and
  //    none of its post-throw writes or later lanes.
  for (const bool force_soa : {false, true}) {
    constexpr int N = 130;
    const std::string tag =
        std::string("chunk64_cold_replay soa=") + (force_soa ? "1" : "0");
    Module m;
    Builder b(m);
    const uint32_t fn_idx = b.begin_function(FunctionRole::LogProb);
    const ValueId x = b.param(Type::vec(N));
    const ValueId s = b.param(Type::scalar());
    const ValueId s_comp = b.param(Type::scalar());
    const ValueId a_vec = b.param(Type::vec(N));
    const ValueId zero = b.constant(0.0);
    const ValueId half = b.constant(0.5);
    const ValueId one = b.constant(1.0);
    b.for_loop(b.constant_i32(0), b.constant_i32(N - 1), {},
               [&](ValueId iv, const std::vector<ValueId>&) {
                 const ValueId xi = b.extract(x, {iv});
                 // Pre-throw writes (must commit for lane 81, not lane 82+).
                 const ValueId pre = b.binary(BinaryOp::Add, xi, one);
                 b.target_add(pre);
                 m.or_op_flags(OpId{(uint32_t)m.num_ops() - 1}, kCompensated);
                 b.emit(OpKind::AdjAccum, (uint16_t)AdjMode::Whole, {s, pre},
                        {}, 0, 0, kEffect | kCompensated);
                 const ValueId bad = b.cmp(CmpOp::Le, xi, zero);
                 b.if_else(
                     bad,
                     [&]() {
                       b.reject("x must be positive");
                       return std::vector<ValueId>{};
                     },
                     [&]() { return std::vector<ValueId>{}; });
                 const ValueId term = force_soa
                                          ? b.unary(UnaryOp::Log, xi)
                                          : b.binary(BinaryOp::Mul, xi, half);
                 b.target_add(term);
                 m.or_op_flags(OpId{(uint32_t)m.num_ops() - 1}, kCompensated);
                 b.emit(OpKind::AdjAccum, (uint16_t)AdjMode::Whole, {s, term},
                        {}, 0, 0, kEffect | kCompensated);
                 b.emit(OpKind::AdjAccum, (uint16_t)AdjMode::Index,
                        {a_vec, term, iv}, {}, 0, 0, kEffect);
                 return std::vector<ValueId>{};
               });
    for (OpId oi : m.region(m.functions[fn_idx].body).ops)
      if (m.op(oi).kind == OpKind::For)
        m.or_op_law(oi, kForBlock | kForChunkReduce);
    Function& fn = m.functions[fn_idx];
    fn.val_to_adj_cell.assign(m.types.size(), kNone);
    fn.val_to_adj_cell[s.v] = 0;
    fn.val_to_adj_cell[s_comp.v] = 1;
    fn.val_to_adj_cell[a_vec.v] = 2;
    fn.adj_cell_offset = {0, 1, 2};
    fn.comp_cell = {1, kNone, kNone};
    fn.n_adj_cells = 3;
    fn.n_adj = 2 + N;
    layout_values(m);

    std::vector<double> vals_i((size_t)m.n_vals, 0.0);
    for (int k = 0; k < N; ++k)
      vals_i[(size_t)m.val_offset[x.v] + (size_t)k] =
          (k == 81) ? -1.5 : (k == 95 ? -2.5 : (1.1 + 0.02 * (double)k));
    std::vector<double> adj_i((size_t)fn.n_adj, 0.0);
    IrFrame fi;
    fi.vals = vals_i.data();
    fi.n_vals = m.n_vals;
    fi.adj = adj_i.data();
    fi.n_adj = fn.n_adj;
    fi.pool = m.pool.data();
    expect_true(tag + " interp throws (rc != 0)",
                interpret(m, fn_idx, fi) != 0);
    expect_true(tag + " interp exception set", (bool)fi.exception);
    // Lanes 0..80 wrote a_vec[k]; lane 81 threw before writing a_vec[81], and
    // lanes 82..129 (including second failing lane 95) must remain 0.0.
    expect_true(tag + " interp a_vec[80] != 0.0", adj_i[2 + 80] != 0.0);
    expect_true(tag + " interp a_vec[81] == 0.0",
                same_bits(adj_i[2 + 81], 0.0));
    expect_true(tag + " interp a_vec[95] == 0.0",
                same_bits(adj_i[2 + 95], 0.0));

    if (jit_available()) {
      JitPolicy pol;
      pol.mode = JitMode::Force;
      JitEntries e;
      e.fwd = fn_idx;
      auto code = JitRunner::compile(m, e, pol, tag.c_str());
      expect_true(tag + " JIT compiles", code && code->compiled());
      std::vector<double> vals_j = vals_i;
      std::vector<double> adj_j((size_t)fn.n_adj, 0.0);
      IrFrame fj;
      fj.vals = vals_j.data();
      fj.n_vals = m.n_vals;
      fj.adj = adj_j.data();
      fj.n_adj = fn.n_adj;
      fj.pool = m.pool.data();
      expect_true(tag + " JIT throws (rc != 0)", code->run(m, fn_idx, fj) != 0);
      expect_true(tag + " JIT exception set", (bool)fj.exception);
      expect_true(tag + " lp bits", same_bits(fi.lp, fj.lp));
      expect_true(tag + " lp_comp bits", same_bits(fi.lp_comp, fj.lp_comp));
      expect_true(tag + " shadow adj bits", same_bits(adj_i[0], adj_j[0]));
      expect_true(tag + " shadow comp bits", same_bits(adj_i[1], adj_j[1]));
      for (int k = 0; k < N; ++k) {
        if (!same_bits(adj_i[(size_t)(2 + k)], adj_j[(size_t)(2 + k)])) {
          expect_true(tag + " indexed adj[" + std::to_string(k) + "] bits",
                      false);
          break;
        }
      }
    }
  }

  // 4. Cancellation / cross-chunk accuracy at N = 1024:
  //    16 chunks of 64 lanes each; within-chunk error <= 11 u and cross-chunk
  //    compensated fold keeps total error O(1) independent of N.
  {
    constexpr int N = 1024;
    Module m;
    Builder b(m);
    const uint32_t fn_idx = b.begin_function(FunctionRole::LogProb);
    const ValueId x = b.param(Type::vec(N));
    b.for_loop(b.constant_i32(0), b.constant_i32(N - 1), {},
               [&](ValueId iv, const std::vector<ValueId>&) {
                 const ValueId xi = b.extract(x, {iv});
                 b.target_add(xi);
                 m.or_op_flags(OpId{(uint32_t)m.num_ops() - 1}, kCompensated);
                 return std::vector<ValueId>{};
               });
    for (OpId oi : m.region(m.functions[fn_idx].body).ops)
      if (m.op(oi).kind == OpKind::For)
        m.or_op_law(oi, kForBlock | kForChunkReduce);
    layout_values(m);

    // Exact sum over N=1024 positive terms with non-dyadic fractions, plus
    // a large initial lp offset (1e6) to exercise cross-chunk compensation.
    std::vector<double> vals_i((size_t)m.n_vals, 0.0);
    double exact_hi = 1e6, exact_lo = 0.0;
    for (int k = 0; k < N; ++k) {
      const double v = 1.0 / (double)(k + 1) + 0.1 * std::sin((double)k);
      vals_i[(size_t)m.val_offset[x.v] + (size_t)k] = v;
      // Priest / Knuth exact running sum for reference truth.
      const double s = exact_hi + v;
      const double vp = s - exact_hi;
      exact_lo += (exact_hi - (s - vp)) + (v - vp);
      exact_hi = s;
    }
    const double exact = exact_hi + exact_lo;

    IrFrame fi;
    fi.vals = vals_i.data();
    fi.n_vals = m.n_vals;
    fi.lp = 1e6;
    fi.pool = m.pool.data();
    expect_true("chunk64_accuracy interp rc == 0",
                interpret(m, fn_idx, fi) == 0);
    const double u = std::numeric_limits<double>::epsilon() * 0.5;
    const double rel_err = std::fabs(fi.lp - exact) / (std::fabs(exact) * u);
    expect_true("chunk64_accuracy interp rel_err <= 2 u (" +
                    std::to_string(rel_err) + " u)",
                rel_err <= 2.0);

    if (jit_available()) {
      JitPolicy pol;
      pol.mode = JitMode::Force;
      JitEntries e;
      e.fwd = fn_idx;
      auto code = JitRunner::compile(m, e, pol, "chunk64_accuracy");
      expect_true("chunk64_accuracy JIT compiles", code && code->compiled());
      std::vector<double> vals_j = vals_i;
      IrFrame fj;
      fj.vals = vals_j.data();
      fj.n_vals = m.n_vals;
      fj.lp = 1e6;
      fj.pool = m.pool.data();
      expect_true("chunk64_accuracy JIT rc == 0",
                  code->run(m, fn_idx, fj) == 0);
      expect_true("chunk64_accuracy interp == JIT bits",
                  same_bits(fi.lp, fj.lp));
    }
  }

  // 5. Must-Fix #1 (R1 + R2): LogProb (value-only) vs FwdBwd (gradient)
  //    bit-identical lp on `target += x[i]`, `target += x[i] * theta`, and
  //    retained `if (theta > i) reject("stop"); target += theta * x[i]`, at
  //    N=64 and N=256, on:
  //      pat 0: DBL_MAX/-DBL_MAX at adjacent lanes (0,1,8,9) -> exact 0.0
  //      pat 1: DBL_MAX/-DBL_MAX at split-acc lanes (0,2,8,10) -> exact 0.0
  //      pat 2: N=256 cross-chunk (1e16 in chunk 0, -1e16 in chunk 1, 1.0 in
  //             chunk 2) -> exact 1.0 via outer two_sum (N=64: finite parity)
  //      pat 3: N=256 cross-chunk (1e16 in chunk 0, 1.0 in chunk 1, -1e16 in
  //             chunk 2) -> exact 1.0 via outer two_sum (N=64: finite parity)
  //    (Per TESTING.md PR #752 contract `|y - t| <= 20 * U * S`, intra-chunk
  //    64-lane 4xF64X2 plain fadd is ~10x more accurate than sequential sum;
  //    outer two_sum once per 64 lanes preserves cross-chunk cancellation.)
  //    Tested in Default & Fast modes, Interp & JIT.
  for (const int mode : {0, 1, 2}) {
    const bool with_theta = (mode >= 1);
    const bool with_guard = (mode == 2);
    for (const int N : {64, 256}) {
      for (const int pattern : {0, 1, 2, 3}) {
        const std::string tag =
            "mf1_lp_vs_fwdbwd mode=" + std::to_string(mode) +
            " N=" + std::to_string(N) + " pat=" + std::to_string(pattern);
        Module m;
        Builder b(m);
        const uint32_t plain_fn = b.begin_function(FunctionRole::LogProb);
        Type xt = Type::vec(N);
        xt.flags = kStaticVar;
        const ValueId x = b.param(xt);
        ValueId theta{};
        if (with_theta) {
          Type tt = Type::scalar();
          tt.flags = kStaticVar;
          theta = b.param(tt);
        }
        const ValueId one_i = b.constant_i32(1);
        b.for_loop(b.constant_i32(0), b.constant_i32(N - 1), {},
                   [&](ValueId iv, const std::vector<ValueId>&) {
                     if (with_guard) {
                       const ValueId i1 = b.binary(BinaryOp::IAdd, iv, one_i);
                       const ValueId i1f = b.cast(CastOp::ToF64, i1);
                       const ValueId gt = b.cmp(CmpOp::Gt, theta, i1f);
                       b.if_else(
                           gt,
                           [&]() {
                             b.reject("stop", {});
                             return std::vector<ValueId>{};
                           },
                           [&]() { return std::vector<ValueId>{}; });
                     }
                     const ValueId xi = b.extract(x, {iv});
                     const ValueId term =
                         with_theta ? b.binary(BinaryOp::Mul, xi, theta) : xi;
                     b.target_add(term);
                     return std::vector<ValueId>{};
                   });
        for (OpId oi : m.region(m.functions[plain_fn].body).ops)
          if (m.op(oi).kind == OpKind::For) m.or_op_law(oi, kForBlock);
        AdOptions opt;
        opt.joint = true;
        const AdResult ad = build_reverse_ad(m, plain_fn, opt);
        const uint32_t fb_fn = ad.fwdbwd_fn;

        std::vector<double> vals((size_t)m.n_vals, 0.0);
        const int64_t xoff = m.val_offset[x.v];
        bool check_exact_want = true;
        double want_lp = 0.0;
        if (pattern == 0) {
          vals[(size_t)(xoff + 0)] = std::numeric_limits<double>::max();
          vals[(size_t)(xoff + 1)] = -std::numeric_limits<double>::max();
          vals[(size_t)(xoff + 8)] = std::numeric_limits<double>::max();
          vals[(size_t)(xoff + 9)] = -std::numeric_limits<double>::max();
          want_lp = 0.0;
        } else if (pattern == 1) {
          vals[(size_t)(xoff + 0)] = std::numeric_limits<double>::max();
          vals[(size_t)(xoff + 2)] = -std::numeric_limits<double>::max();
          vals[(size_t)(xoff + 8)] = std::numeric_limits<double>::max();
          vals[(size_t)(xoff + 10)] = -std::numeric_limits<double>::max();
          want_lp = 0.0;
        } else if (pattern == 2 && N == 256) {
          vals[(size_t)(xoff + 0)] = 1e16;
          vals[(size_t)(xoff + 64)] = -1e16;
          vals[(size_t)(xoff + 128)] = 1.0;
          want_lp = 1.0;
        } else if (pattern == 3 && N == 256) {
          vals[(size_t)(xoff + 0)] = 1e16;
          vals[(size_t)(xoff + 64)] = 1.0;
          vals[(size_t)(xoff + 128)] = -1e16;
          want_lp = 1.0;
        } else {
          for (int k = 0; k < N; ++k)
            vals[(size_t)(xoff + k)] = 0.125 + 0.0137 * (double)k;
          check_exact_want = false;
        }
        if (with_theta) vals[(size_t)m.val_offset[theta.v]] = 1.0;
        fill_consts(m, vals);

        auto run_interp = [&](uint32_t fn_id) {
          std::vector<double> v = vals;
          std::vector<double> a(
              (size_t)std::max<int64_t>(1, m.functions[fn_id].n_adj), 0.0);
          IrFrame fr;
          fr.vals = v.data();
          fr.n_vals = m.n_vals;
          fr.adj = a.data();
          fr.n_adj = m.functions[fn_id].n_adj;
          fr.lp_adj = 1.0;
          fr.pool = m.pool.data();
          expect_true(tag + " interp rc == 0", interpret(m, fn_id, fr) == 0);
          return fr.lp;
        };
        const double lp_plain_i = run_interp(plain_fn);
        const double lp_fb_i = run_interp(fb_fn);
        if (check_exact_want) {
          expect_true(tag + " interp plain == want",
                      same_bits(lp_plain_i, want_lp));
        }
        expect_true(tag + " interp plain == fwdbwd",
                    same_bits(lp_plain_i, lp_fb_i));

        if (jit_available()) {
          JitPolicy pol;
          pol.mode = JitMode::Force;
          JitEntries e;
          e.fwd = plain_fn;
          e.bwd = fb_fn;
          auto code = JitRunner::compile(m, e, pol, tag.c_str());
          expect_true(tag + " JIT compiles", code && code->compiled());
          auto run_jit = [&](uint32_t fn_id) {
            std::vector<double> v = vals;
            std::vector<double> a(
                (size_t)std::max<int64_t>(1, m.functions[fn_id].n_adj), 0.0);
            IrFrame fr;
            fr.vals = v.data();
            fr.n_vals = m.n_vals;
            fr.adj = a.data();
            fr.n_adj = m.functions[fn_id].n_adj;
            fr.lp_adj = 1.0;
            fr.pool = m.pool.data();
            expect_true(tag + " JIT rc == 0", code->run(m, fn_id, fr) == 0);
            return fr.lp;
          };
          const double lp_plain_j = run_jit(plain_fn);
          const double lp_fb_j = run_jit(fb_fn);
          expect_true(tag + " JIT plain == interp",
                      same_bits(lp_plain_i, lp_plain_j));
          expect_true(tag + " JIT plain == fwdbwd",
                      same_bits(lp_plain_j, lp_fb_j));
        }
      }
    }
  }

  // 5b. Codex R2 Must-Fix #2: Repeated compensated destinations outside
  //     chunk-eligible bodies (`sin(theta / (i + 1))` prevents chunk reduction,
  //     followed by `fma(theta, z[i], theta)` with N=256, theta=0, z=±1e16).
  //     Interp and JIT must agree bit-for-bit in Default and Fast modes.
  {
    constexpr int N = 256;
    Module m;
    Builder b(m);
    const uint32_t plain_fn = b.begin_function(FunctionRole::LogProb);
    Type tt = Type::scalar();
    tt.flags = kStaticVar;
    const ValueId theta = b.param(tt);
    const ValueId z = b.param(Type::vec(N));
    const ValueId one_i = b.constant_i32(1);
    b.for_loop(b.constant_i32(0), b.constant_i32(N - 1), {},
               [&](ValueId iv, const std::vector<ValueId>&) {
                 const ValueId i1 = b.binary(BinaryOp::IAdd, iv, one_i);
                 const ValueId i1f = b.cast(CastOp::ToF64, i1);
                 const ValueId gt = b.cmp(CmpOp::Gt, theta, i1f);
                 b.if_else(
                     gt,
                     [&]() {
                       b.reject("stop", {});
                       return std::vector<ValueId>{};
                     },
                     [&]() { return std::vector<ValueId>{}; });
                 const ValueId ip1 = b.binary(BinaryOp::IAdd, i1, one_i);
                 const ValueId ip1f = b.cast(CastOp::ToF64, ip1);
                 const ValueId q = b.binary(BinaryOp::Div, theta, ip1f);
                 b.target_add(b.unary(UnaryOp::Sin, q));
                 const ValueId zi = b.extract(z, {iv});
                 const ValueId fma_out = b.new_value(Type::scalar());
                 b.emit(OpKind::Ternary, (uint16_t)TernaryOp::Fma,
                        {theta, zi, theta}, {fma_out}, kFmaContracted);
                 b.target_add(fma_out);
                 return std::vector<ValueId>{};
               });
    for (OpId oi : m.region(m.functions[plain_fn].body).ops)
      if (m.op(oi).kind == OpKind::For) m.or_op_law(oi, kForBlock);
    AdOptions opt;
    opt.joint = true;
    const AdResult ad = build_reverse_ad(m, plain_fn, opt);
    const uint32_t fb_fn = ad.fwdbwd_fn;

    std::vector<double> vals((size_t)m.n_vals, 0.0);
    vals[(size_t)m.val_offset[theta.v]] = 0.0;
    const int64_t zoff = m.val_offset[z.v];
    for (int k = 0; k < N; ++k)
      vals[(size_t)(zoff + k)] = (k % 2 == 0) ? 1e16 : -1e16;
    fill_consts(m, vals);

    const Function& fb = m.functions[fb_fn];
    const int64_t toff = fb.adj_cell_offset[fb.val_to_adj_cell[theta.v]];
    std::vector<double> vi = vals;
    std::vector<double> ai((size_t)fb.n_adj, 0.0);
    IrFrame fi;
    fi.vals = vi.data();
    fi.n_vals = m.n_vals;
    fi.adj = ai.data();
    fi.n_adj = fb.n_adj;
    fi.lp_adj = 1.0;
    fi.pool = m.pool.data();
    expect_true("mf2_non_chunk_repeated_fma interp rc == 0",
                interpret(m, fb_fn, fi) == 0);
    // Expected gradient: sum_{i=1}^{256} 1/(i+1) + 256 ≈ 261.1282360134008.
    expect_true("mf2_non_chunk_repeated_fma interp grad > 260",
                ai[(size_t)toff] > 260.0 && ai[(size_t)toff] < 262.0);
    if (jit_available()) {
      const std::string tag = "mf2_non_chunk_repeated_fma";
      JitPolicy pol;
      pol.mode = JitMode::Force;
      JitEntries e;
      e.bwd = fb_fn;
      auto code = JitRunner::compile(m, e, pol, tag.c_str());
      expect_true(tag + " JIT compiles", code && code->compiled());
      std::vector<double> vj = vals;
      std::vector<double> aj((size_t)fb.n_adj, 0.0);
      IrFrame fj;
      fj.vals = vj.data();
      fj.n_vals = m.n_vals;
      fj.adj = aj.data();
      fj.n_adj = fb.n_adj;
      fj.lp_adj = 1.0;
      fj.pool = m.pool.data();
      expect_true(tag + " JIT rc == 0", code->run(m, fb_fn, fj) == 0);
      expect_true(tag + " grad bits match interp",
                  same_bits(ai[(size_t)toff], aj[(size_t)toff]));
    }
  }

  // 6. Must-Fix #2: Repeated shadow destinations (`fma(theta, z, theta)` with
  //    z = ±1e16, theta = 0 at N=64 and N=256, reg-fused & SoA, Default & Fast)
  //    AND broadcast shadow seeds (Whole & partially/all-untaken SelectRoute).
  for (const bool force_soa : {false, true}) {
    for (const int N : {64, 256}) {
      const bool comp = (N >= 256);
      const std::string tag =
          "mf2_repeated_fma soa=" + std::to_string((int)force_soa) +
          " N=" + std::to_string(N);
      Module m;
      Builder b(m);
      const uint32_t fn_idx = b.begin_function(FunctionRole::LogProb);
      const ValueId z = b.param(Type::vec(N));
      const ValueId theta = b.param(Type::scalar());
      const ValueId theta_comp = b.param(Type::scalar());
      const ValueId one = b.constant(1.0);
      b.for_loop(b.constant_i32(0), b.constant_i32(N - 1), {},
                 [&](ValueId iv, const std::vector<ValueId>&) {
                   if (force_soa) (void)b.unary(UnaryOp::Log, one);
                   const ValueId zi = b.extract(z, {iv});
                   const ValueId y = b.new_value(Type::scalar());
                   b.emit(OpKind::Ternary, (uint16_t)TernaryOp::Fma,
                          {theta, zi, theta}, {y}, kFmaContracted);
                   // Repeated destination `theta` in operands 0 and 2 (act_a |
                   // act_c).
                   const uint32_t aux =
                       (uint32_t)TernaryOp::Fma | (1u << 16) | (1u << 18);
                   b.emit(OpKind::AdjAccum, (uint16_t)AdjMode::TernaryRule,
                          {theta, zi, theta, theta, zi, theta, y, one}, {}, aux,
                          0, comp ? (kEffect | kCompensated) : kEffect);
                   return std::vector<ValueId>{};
                 });
      for (OpId oi : m.region(m.functions[fn_idx].body).ops)
        if (m.op(oi).kind == OpKind::For)
          m.or_op_law(oi, kForBlock | kForChunkReduce);
      Function& fn = m.functions[fn_idx];
      fn.val_to_adj_cell.assign(m.types.size(), kNone);
      fn.val_to_adj_cell[theta.v] = 0;
      fn.val_to_adj_cell[theta_comp.v] = 1;
      fn.adj_cell_offset = {0, 1};
      fn.comp_cell = {1, kNone};
      fn.n_adj_cells = 2;
      fn.n_adj = 2;
      layout_values(m);

      std::vector<double> vals_i((size_t)m.n_vals, 0.0);
      for (int k = 0; k < N; ++k)
        vals_i[(size_t)m.val_offset[z.v] + (size_t)k] =
            (k % 2 == 0) ? 1e16 : -1e16;
      vals_i[(size_t)m.val_offset[theta.v]] = 0.0;
      std::vector<double> adj_i(2, 0.0);
      IrFrame fi;
      fi.vals = vals_i.data();
      fi.n_vals = m.n_vals;
      fi.adj = adj_i.data();
      fi.n_adj = fn.n_adj;
      fi.pool = m.pool.data();
      expect_true(tag + " interp rc == 0", interpret(m, fn_idx, fi) == 0);
      if (jit_available() || comp) {
        expect_true(tag + " interp grad == N",
                    same_bits(adj_i[0] + adj_i[1], (double)N));
      }

      if (jit_available()) {
        JitPolicy pol;
        pol.mode = JitMode::Force;
        JitEntries e;
        e.fwd = fn_idx;
        auto code = JitRunner::compile(m, e, pol, tag.c_str());
        expect_true(tag + " JIT compiles", code && code->compiled());
        std::vector<double> vals_j = vals_i;
        std::vector<double> adj_j(2, 0.0);
        IrFrame fj;
        fj.vals = vals_j.data();
        fj.n_vals = m.n_vals;
        fj.adj = adj_j.data();
        fj.n_adj = fn.n_adj;
        fj.pool = m.pool.data();
        expect_true(tag + " JIT rc == 0", code->run(m, fn_idx, fj) == 0);
        expect_true(tag + " adj[0] bits", same_bits(adj_i[0], adj_j[0]));
        expect_true(tag + " adj[1] bits", same_bits(adj_i[1], adj_j[1]));
      }
    }
  }

  // Broadcast shadow seeds: Whole + partially taken / all-untaken SelectRoute.
  for (const bool force_soa : {false, true}) {
    for (const bool all_false : {false, true}) {
      constexpr int N = 64;
      const std::string tag =
          "mf2_broadcast_seed soa=" + std::to_string((int)force_soa) +
          " all_false=" + std::to_string((int)all_false);
      Module m;
      Builder b(m);
      const uint32_t fn_idx = b.begin_function(FunctionRole::LogProb);
      const ValueId x = b.param(Type::vec(N));
      const ValueId seed = b.param(Type::scalar());
      const ValueId dst_w = b.param(Type::scalar());
      const ValueId dst_s = b.param(Type::scalar());
      const ValueId zero = b.constant(0.0);
      const ValueId one = b.constant(1.0);
      b.for_loop(b.constant_i32(0), b.constant_i32(N - 1), {},
                 [&](ValueId iv, const std::vector<ValueId>&) {
                   if (force_soa) (void)b.unary(UnaryOp::Log, one);
                   const ValueId xi = b.extract(x, {iv});
                   const ValueId cond = b.cmp(CmpOp::Lt, xi, zero);
                   b.emit(OpKind::AdjAccum, (uint16_t)AdjMode::Whole,
                          {dst_w, seed}, {}, 0, 0, kEffect);
                   b.emit(OpKind::AdjAccum, (uint16_t)AdjMode::SelectRoute,
                          {dst_s, cond, seed}, {}, 1, 0, kEffect);
                   return std::vector<ValueId>{};
                 });
      for (OpId oi : m.region(m.functions[fn_idx].body).ops)
        if (m.op(oi).kind == OpKind::For)
          m.or_op_law(oi, kForBlock | kForChunkReduce);
      Function& fn = m.functions[fn_idx];
      fn.val_to_adj_cell.assign(m.types.size(), kNone);
      fn.val_to_adj_cell[dst_w.v] = 0;
      fn.val_to_adj_cell[dst_s.v] = 1;
      fn.adj_cell_offset = {0, 1};
      fn.n_adj_cells = 2;
      fn.n_adj = 2;
      layout_values(m);

      std::vector<double> vals_i((size_t)m.n_vals, 0.0);
      for (int k = 0; k < N; ++k)
        vals_i[(size_t)m.val_offset[x.v] + (size_t)k] =
            (!all_false && (k % 3 == 0)) ? -1.0 : 1.0;
      vals_i[(size_t)m.val_offset[seed.v]] = 0.13;
      std::vector<double> adj_i(2, -0.0);
      IrFrame fi;
      fi.vals = vals_i.data();
      fi.n_vals = m.n_vals;
      fi.adj = adj_i.data();
      fi.n_adj = fn.n_adj;
      fi.pool = m.pool.data();
      expect_true(tag + " interp rc == 0", interpret(m, fn_idx, fi) == 0);
      if (all_false)
        expect_true(tag + " interp dst_s == -0.0", same_bits(adj_i[1], -0.0));

      if (jit_available()) {
        JitPolicy pol;
        pol.mode = JitMode::Force;
        JitEntries e;
        e.fwd = fn_idx;
        auto code = JitRunner::compile(m, e, pol, tag.c_str());
        expect_true(tag + " JIT compiles", code && code->compiled());
        std::vector<double> vals_j = vals_i;
        std::vector<double> adj_j(2, -0.0);
        IrFrame fj;
        fj.vals = vals_j.data();
        fj.n_vals = m.n_vals;
        fj.adj = adj_j.data();
        fj.n_adj = fn.n_adj;
        fj.pool = m.pool.data();
        expect_true(tag + " JIT rc == 0", code->run(m, fn_idx, fj) == 0);
        expect_true(tag + " dst_w bits", same_bits(adj_i[0], adj_j[0]));
        expect_true(tag + " dst_s bits", same_bits(adj_i[1], adj_j[1]));
      }
    }
  }

  // 7. Must-Fix #3: Deferred AdjAccum::Index failure order: A[i] (len 105)
  //    followed by B[i+20] (len 100) over 128 trips. In chunk 2
  //    (lanes 64..127), BOTH Interp and JIT must fail on B at lane 80 (not A at
  // 7. Must-Fix #3 (R1 + R2): Deferred indexed-write OOB pre-validation +
  //    scalar shadow prefix flushing across Interp, JIT O0, and JIT O2.
  for (const bool force_soa : {false, true}) {
    constexpr int N = 128;
    constexpr int LA = 105;
    constexpr int LB = 100;
    const std::string tag =
        "mf3_deferred_index_oob soa=" + std::to_string((int)force_soa);
    Module m;
    Builder b(m);
    const uint32_t fn_idx = b.begin_function(FunctionRole::LogProb);
    const ValueId x = b.param(Type::vec(N));
    const ValueId a_vec = b.param(Type::vec(LA));
    const ValueId b_vec = b.param(Type::vec(LB));
    const ValueId s_dst = b.param(Type::scalar());
    const ValueId c20 = b.constant_i32(20);
    const ValueId one = b.constant(1.0);
    b.for_loop(b.constant_i32(0), b.constant_i32(N - 1), {},
               [&](ValueId iv, const std::vector<ValueId>&) {
                 if (force_soa) (void)b.unary(UnaryOp::Log, one);
                 const ValueId xi = b.extract(x, {iv});
                 b.target_add(xi);
                 const OpId wop =
                     b.emit(OpKind::AdjAccum, (uint16_t)AdjMode::Whole,
                            {s_dst, xi}, {}, 0, 0, kEffect);
                 m.or_op_flags(wop, kCompensated);
                 b.emit(OpKind::AdjAccum, (uint16_t)AdjMode::Index,
                        {a_vec, xi, iv}, {}, 0, 0, kEffect);
                 const ValueId iv20 = b.binary(BinaryOp::IAdd, iv, c20);
                 b.emit(OpKind::AdjAccum, (uint16_t)AdjMode::Index,
                        {b_vec, xi, iv20}, {}, 0, 0, kEffect);
                 return std::vector<ValueId>{};
               });
    for (OpId oi : m.region(m.functions[fn_idx].body).ops)
      if (m.op(oi).kind == OpKind::For)
        m.or_op_law(oi, kForBlock | kForChunkReduce);
    Function& fn = m.functions[fn_idx];
    fn.val_to_adj_cell.assign(m.types.size(), kNone);
    fn.val_to_adj_cell[a_vec.v] = 0;
    fn.val_to_adj_cell[b_vec.v] = 1;
    fn.val_to_adj_cell[s_dst.v] = 2;
    fn.adj_cell_offset = {0, LA, LA + LB, LA + LB + 1};
    fn.comp_cell = {kNone, kNone, 3, kNone};
    fn.n_adj_cells = 4;
    fn.n_adj = LA + LB + 2;
    layout_values(m);

    std::vector<double> vals_i((size_t)m.n_vals, 0.0);
    for (int k = 0; k < N; ++k)
      vals_i[(size_t)m.val_offset[x.v] + (size_t)k] = 1.1 + 0.07 * (double)k;
    std::vector<double> adj_i((size_t)fn.n_adj, 0.0);
    IrFrame fi;
    fi.vals = vals_i.data();
    fi.n_vals = m.n_vals;
    fi.adj = adj_i.data();
    fi.n_adj = fn.n_adj;
    fi.pool = m.pool.data();
    expect_true(tag + " interp throws (rc != 0)",
                interpret(m, fn_idx, fi) != 0);
    expect_true(tag + " interp exception set", (bool)fi.exception);
    // Lane 80 wrote s_dst and A[80] before B[100] threw; A[81..104] untouched.
    expect_true(tag + " interp s_dst non-zero", adj_i[LA + LB] > 0.0);
    expect_true(tag + " interp A[80] written",
                same_bits(adj_i[80], 1.1 + 0.07 * 80.0));
    expect_true(tag + " interp A[81] untouched", same_bits(adj_i[81], 0.0));
    expect_true(tag + " interp A[104] untouched", same_bits(adj_i[104], 0.0));
    expect_true(tag + " interp B[99] written",
                same_bits(adj_i[LA + 99], 1.1 + 0.07 * 79.0));

    if (jit_available()) {
      JitPolicy pol;
      pol.mode = JitMode::Force;
      JitEntries e;
      e.fwd = fn_idx;
      auto code = JitRunner::compile(m, e, pol, tag.c_str());
      expect_true(tag + " JIT compiles", code && code->compiled());
      std::vector<double> vals_j = vals_i;
      std::vector<double> adj_j((size_t)fn.n_adj, 0.0);
      IrFrame fj;
      fj.vals = vals_j.data();
      fj.n_vals = m.n_vals;
      fj.adj = adj_j.data();
      fj.n_adj = fn.n_adj;
      fj.pool = m.pool.data();
      expect_true(tag + " JIT throws (rc != 0)", code->run(m, fn_idx, fj) != 0);
      expect_true(tag + " JIT exception set", (bool)fj.exception);
      expect_true(tag + " lp bits", same_bits(fi.lp, fj.lp));
      for (int k = 0; k < LA + LB + 2; ++k) {
        if (!same_bits(adj_i[(size_t)k], adj_j[(size_t)k])) {
          expect_true(tag + " adj[" + std::to_string(k) + "] bits", false);
          break;
        }
      }
    }
    // 7c. Indirect (non-affine) AdjAccum::Index inside kForBlock |
    // kForChunkReduce:
    //     bitwise Interp == JIT O0 == JIT O2 on unique partition indices,
    //     duplicate indices, and OOB replay (with BLOCK_LOG / BLOCK_LOG1M).
    for (int mode = 0; mode < 3; ++mode) {
      constexpr int N = 140;
      constexpr int PLEN = 200;
      const std::string tag = "indirect_adj_index mode=" + std::to_string(mode);
      Module m;
      Builder b(m);
      const uint32_t fn_idx = b.begin_function(FunctionRole::LogProb);
      const ValueId p_vec = b.param(Type::vec(PLEN));
      const ValueId idx_vec = b.param(Type::vec(N));
      const ValueId one = b.constant(1.0);
      ValueId pi_v{};
      b.for_loop(
          b.constant_i32(0), b.constant_i32(N - 1), {},
          [&](ValueId iv, const std::vector<ValueId>&) {
            const ValueId k = b.extract(idx_vec, {iv});
            const ValueId pi = b.extract(p_vec, {k});
            pi_v = pi;
            const ValueId y1 = b.unary(UnaryOp::Log, pi);
            const ValueId y2 = b.emit1(OpKind::Unary, (uint16_t)UnaryOp::Log1m,
                                       {pi}, Type::scalar(), 0, 0, 0u);
            const ValueId s = b.binary(BinaryOp::Add, y1, y2);
            b.target_add(s);
            b.emit(OpKind::AdjZero, 0, {pi}, {}, 0, 0, kEffect);
            b.emit(OpKind::AdjAccum, (uint16_t)AdjMode::UnaryRule,
                   {pi, pi, y1, one}, {}, (uint32_t)UnaryOp::Log, 0, kEffect);
            b.emit(OpKind::AdjAccum, (uint16_t)AdjMode::UnaryRule,
                   {pi, pi, y2, one}, {}, (uint32_t)UnaryOp::Log1m, 0, kEffect);
            const ValueId dp =
                b.emit1(OpKind::AdjRead, 0, {pi}, Type::scalar());
            b.emit(OpKind::AdjAccum, (uint16_t)AdjMode::Index, {p_vec, dp, k},
                   {}, 0, 0, kEffect);
            return std::vector<ValueId>{};
          });
      for (OpId oi : m.region(m.functions[fn_idx].body).ops)
        if (m.op(oi).kind == OpKind::For)
          m.or_op_law(oi, kForBlock | kForChunkReduce);
      Function& fn = m.functions[fn_idx];
      fn.val_to_adj_cell.assign(m.types.size(), kNone);
      fn.val_to_adj_cell[p_vec.v] = 0;
      fn.val_to_adj_cell[pi_v.v] = 1;
      fn.adj_cell_offset = {0, PLEN};
      fn.comp_cell = {kNone, kNone};
      fn.n_adj_cells = 2;
      fn.n_adj = PLEN + 1;
      layout_values(m);

      std::vector<double> vals_i((size_t)m.n_vals, 0.0);
      for (int i = 0; i < PLEN; ++i)
        vals_i[(size_t)m.val_offset[p_vec.v] + (size_t)i] =
            0.05 + 0.004 * (double)i;
      for (int k = 0; k < N; ++k) {
        double ix =
            mode == 0
                ? (double)(PLEN - 1 - k)
                : (mode == 1 ? (double)((k * 7) % 19)
                             : (k == 75 ? (double)PLEN : (double)(k % 37)));
        vals_i[(size_t)m.val_offset[idx_vec.v] + (size_t)k] = ix;
      }
      std::vector<double> adj_i((size_t)fn.n_adj, 0.0);
      IrFrame fi;
      fi.vals = vals_i.data();
      fi.n_vals = m.n_vals;
      fi.adj = adj_i.data();
      fi.n_adj = fn.n_adj;
      fi.pool = m.pool.data();
      const int32_t rc_i = interpret(m, fn_idx, fi);
      expect_true(tag + " interp rc matches expected",
                  mode == 2 ? rc_i != 0 : rc_i == 0);

      if (jit_available()) {
        JitPolicy pol;
        pol.mode = JitMode::Force;
        JitEntries e;
        e.fwd = fn_idx;
        auto code = JitRunner::compile(m, e, pol, tag.c_str());
        expect_true(tag + " JIT compiles", code && code->compiled());
        std::vector<double> vals_j = vals_i;
        std::vector<double> adj_j((size_t)fn.n_adj, 0.0);
        IrFrame fj;
        fj.vals = vals_j.data();
        fj.n_vals = m.n_vals;
        fj.adj = adj_j.data();
        fj.n_adj = fn.n_adj;
        fj.pool = m.pool.data();
        const int32_t rc_j = code->run(m, fn_idx, fj);
        expect_true(tag + " JIT rc == Interp rc", (rc_j != 0) == (rc_i != 0));
        expect_true(tag + " lp bits", same_bits(fi.lp, fj.lp));
        for (int i = 0; i < PLEN; ++i) {
          if (!same_bits(adj_i[(size_t)i], adj_j[(size_t)i])) {
            expect_true(tag + " adj[" + std::to_string(i) + "] bits", false);
            break;
          }
        }
      }
    }
  }

  // 7b. Codex R2 Should-Fix: non-chunk SoA SelectRoute shadow flush must use
  //     per-lane masking so untaken lane 0 does not overwrite comp=-0.0 with
  //     +0.0 before a later taken +Inf lane.
  {
    constexpr int N = 64;
    Module m;
    Builder b(m);
    const uint32_t fn_idx = b.begin_function(FunctionRole::LogProb);
    const ValueId cond = b.param(Type::vec(N));
    const ValueId seed = b.param(Type::vec(N));
    const ValueId dst = b.param(Type::scalar());
    const ValueId one = b.constant(1.0);
    b.for_loop(b.constant_i32(0), b.constant_i32(N - 1), {},
               [&](ValueId iv, const std::vector<ValueId>&) {
                 (void)b.unary(UnaryOp::Log, one);  // force SoA
                 const ValueId ci = b.extract(cond, {iv});
                 const ValueId si = b.extract(seed, {iv});
                 const OpId sop =
                     b.emit(OpKind::AdjAccum, (uint16_t)AdjMode::SelectRoute,
                            {dst, ci, si}, {}, 1, 0, kEffect);
                 m.or_op_flags(sop, kCompensated);
                 return std::vector<ValueId>{};
               });
    for (OpId oi : m.region(m.functions[fn_idx].body).ops)
      if (m.op(oi).kind == OpKind::For) m.or_op_law(oi, kForBlock);
    Function& fn = m.functions[fn_idx];
    fn.val_to_adj_cell.assign(m.types.size(), kNone);
    fn.val_to_adj_cell[dst.v] = 0;
    fn.adj_cell_offset = {0, 1};
    fn.comp_cell = {1, kNone};
    fn.n_adj_cells = 2;
    fn.n_adj = 2;
    layout_values(m);

    std::vector<double> vals((size_t)m.n_vals, 0.0);
    vals[(size_t)m.val_offset[cond.v] + 1] = 1.0;
    vals[(size_t)m.val_offset[seed.v] + 1] =
        std::numeric_limits<double>::infinity();
    std::vector<double> adj_i = {1.0, -0.0};
    IrFrame fi;
    fi.vals = vals.data();
    fi.n_vals = m.n_vals;
    fi.adj = adj_i.data();
    fi.n_adj = fn.n_adj;
    fi.pool = m.pool.data();
    expect_true("sf_non_chunk_select_route_mask interp rc == 0",
                interpret(m, fn_idx, fi) == 0);
    expect_true("sf_non_chunk_select_route_mask interp dst == +Inf",
                same_bits(adj_i[0], std::numeric_limits<double>::infinity()));
    expect_true("sf_non_chunk_select_route_mask interp comp == -0.0",
                same_bits(adj_i[1], -0.0));
    if (jit_available()) {
      const std::string tag = "sf_non_chunk_select_route_mask";
      JitPolicy pol;
      pol.mode = JitMode::Force;
      JitEntries e;
      e.fwd = fn_idx;
      auto code = JitRunner::compile(m, e, pol, tag.c_str());
      expect_true(tag + " JIT compiles", code && code->compiled());
      std::vector<double> vj = vals;
      std::vector<double> aj = {1.0, -0.0};
      IrFrame fj;
      fj.vals = vj.data();
      fj.n_vals = m.n_vals;
      fj.adj = aj.data();
      fj.n_adj = fn.n_adj;
      fj.pool = m.pool.data();
      expect_true(tag + " JIT rc == 0", code->run(m, fn_idx, fj) == 0);
      expect_true(tag + " dst bits", same_bits(adj_i[0], aj[0]));
      expect_true(tag + " comp bits (-0.0 preserved)",
                  same_bits(adj_i[1], aj[1]));
    }
  }

  // 8. Should-Fix parity matrix:
  //    (a) Mixed compensation on aliased shadow destinations (two ValueIds
  //        sharing one adj_cell_offset, one plain and one kCompensated).
  for (const bool force_soa : {false, true}) {
    constexpr int N = 64;
    const std::string tag =
        "sf_aliased_mixed_comp soa=" + std::to_string((int)force_soa);
    Module m;
    Builder b(m);
    const uint32_t fn_idx = b.begin_function(FunctionRole::LogProb);
    const ValueId x = b.param(Type::vec(N));
    const ValueId a1 = b.param(Type::scalar());
    const ValueId a2 = b.param(Type::scalar());
    const ValueId acomp = b.param(Type::scalar());
    const ValueId one = b.constant(1.0);
    b.for_loop(b.constant_i32(0), b.constant_i32(N - 1), {},
               [&](ValueId iv, const std::vector<ValueId>&) {
                 if (force_soa) (void)b.unary(UnaryOp::Log, one);
                 const ValueId xi = b.extract(x, {iv});
                 b.emit(OpKind::AdjAccum, (uint16_t)AdjMode::Whole, {a1, xi},
                        {}, 0, 0, kEffect);
                 b.emit(OpKind::AdjAccum, (uint16_t)AdjMode::Whole, {a2, xi},
                        {}, 0, 0, kEffect | kCompensated);
                 return std::vector<ValueId>{};
               });
    for (OpId oi : m.region(m.functions[fn_idx].body).ops)
      if (m.op(oi).kind == OpKind::For)
        m.or_op_law(oi, kForBlock | kForChunkReduce);
    Function& fn = m.functions[fn_idx];
    fn.val_to_adj_cell.assign(m.types.size(), kNone);
    fn.val_to_adj_cell[a1.v] = 0;
    fn.val_to_adj_cell[a2.v] = 1;
    fn.val_to_adj_cell[acomp.v] = 2;
    fn.adj_cell_offset = {0, 0, 1};
    fn.comp_cell = {kNone, 2, kNone};
    fn.n_adj_cells = 3;
    fn.n_adj = 2;
    layout_values(m);

    std::vector<double> vals_i((size_t)m.n_vals, 0.0);
    for (int k = 0; k < N; ++k)
      vals_i[(size_t)m.val_offset[x.v] + (size_t)k] = 0.13 + 0.017 * (double)k;
    std::vector<double> adj_i = {1e16, 0.0};
    IrFrame fi;
    fi.vals = vals_i.data();
    fi.n_vals = m.n_vals;
    fi.adj = adj_i.data();
    fi.n_adj = fn.n_adj;
    fi.pool = m.pool.data();
    expect_true(tag + " interp rc == 0", interpret(m, fn_idx, fi) == 0);

    if (jit_available()) {
      JitPolicy pol;
      pol.mode = JitMode::Force;
      JitEntries e;
      e.fwd = fn_idx;
      auto code = JitRunner::compile(m, e, pol, tag.c_str());
      expect_true(tag + " JIT compiles", code && code->compiled());
      std::vector<double> vals_j = vals_i;
      std::vector<double> adj_j = {1e16, 0.0};
      IrFrame fj;
      fj.vals = vals_j.data();
      fj.n_vals = m.n_vals;
      fj.adj = adj_j.data();
      fj.n_adj = fn.n_adj;
      fj.pool = m.pool.data();
      expect_true(tag + " JIT rc == 0", code->run(m, fn_idx, fj) == 0);
      expect_true(tag + " adj[0] bits", same_bits(adj_i[0], adj_j[0]));
      expect_true(tag + " adj[1] bits", same_bits(adj_i[1], adj_j[1]));
    }
  }

  //    (b) Mixed-sign infinities and NaNs in kForChunkReduce.
  for (const bool comp : {false, true}) {
    for (const int kind : {0, 1, 2}) {
      constexpr int N = 64;
      const std::string tag = "sf_inf_nan comp=" + std::to_string((int)comp) +
                              " kind=" + std::to_string(kind);
      Module m;
      Builder b(m);
      const uint32_t fn_idx = b.begin_function(FunctionRole::LogProb);
      const ValueId x = b.param(Type::vec(N));
      b.for_loop(b.constant_i32(0), b.constant_i32(N - 1), {},
                 [&](ValueId iv, const std::vector<ValueId>&) {
                   const ValueId xi = b.extract(x, {iv});
                   b.target_add(xi);
                   if (comp)
                     m.or_op_flags(OpId{(uint32_t)m.num_ops() - 1},
                                   kCompensated);
                   return std::vector<ValueId>{};
                 });
      for (OpId oi : m.region(m.functions[fn_idx].body).ops)
        if (m.op(oi).kind == OpKind::For)
          m.or_op_law(oi, kForBlock | kForChunkReduce);
      layout_values(m);

      std::vector<double> vals_i((size_t)m.n_vals, 0.0);
      const int64_t xoff = m.val_offset[x.v];
      if (kind == 0) {
        vals_i[(size_t)(xoff + 0)] = std::numeric_limits<double>::infinity();
        vals_i[(size_t)(xoff + 1)] = -std::numeric_limits<double>::infinity();
      } else if (kind == 1) {
        vals_i[(size_t)(xoff + 3)] = std::numeric_limits<double>::quiet_NaN();
      } else {
        for (int k = 0; k < N; ++k)
          vals_i[(size_t)(xoff + k)] = -std::numeric_limits<double>::infinity();
      }
      IrFrame fi;
      fi.vals = vals_i.data();
      fi.n_vals = m.n_vals;
      fi.pool = m.pool.data();
      expect_true(tag + " interp rc == 0", interpret(m, fn_idx, fi) == 0);
      if (jit_available()) {
        JitPolicy pol;
        pol.mode = JitMode::Force;
        JitEntries e;
        e.fwd = fn_idx;
        auto code = JitRunner::compile(m, e, pol, tag.c_str());
        expect_true(tag + " JIT compiles", code && code->compiled());
        std::vector<double> vals_j = vals_i;
        IrFrame fj;
        fj.vals = vals_j.data();
        fj.n_vals = m.n_vals;
        fj.pool = m.pool.data();
        expect_true(tag + " JIT rc == 0", code->run(m, fn_idx, fj) == 0);
        if (kind == 2) {
          expect_true(tag + " -Inf bits", same_bits(fi.lp, fj.lp));
        } else {
          expect_true(tag + " both NaN",
                      std::isnan(fi.lp) && std::isnan(fj.lp));
        }
        expect_true(tag + " lp_comp bits", same_bits(fi.lp_comp, fj.lp_comp));
      }
    }
  }

  //    (c) Reverse block loop (kForReverse | kForBlock) with order-sensitive
  //        inputs retains descending trip order bit-for-bit across Interp &
  //        JIT.
  {
    constexpr int N = 70;
    Module m;
    Builder b(m);
    const uint32_t fn_idx = b.begin_function(FunctionRole::LogProb);
    const ValueId x = b.param(Type::vec(N));
    const ValueId s = b.param(Type::scalar());
    // Forward loop pushes x[i] to tape; reverse kForBlock pops in descending
    // order and adds to shadow s (order-sensitive 1e16 / 1.0 / -1e16 pattern).
    b.for_loop(b.constant_i32(0), b.constant_i32(N - 1), {},
               [&](ValueId iv, const std::vector<ValueId>&) {
                 const ValueId xi = b.extract(x, {iv});
                 b.emit(OpKind::TapePushF64, 0, {xi}, {}, 0, 0, kEffect);
                 return std::vector<ValueId>{};
               });
    const RegionId rev_body{(uint32_t)m.regions.size()};
    m.regions.emplace_back();
    const RegionId saved = b.current_region();
    b.set_region(rev_body);
    const ValueId popped = b.new_value(Type::scalar());
    b.emit(OpKind::TapePopF64, 0, {}, {popped}, 0, 0, kEffect);
    b.emit(OpKind::AdjAccum, (uint16_t)AdjMode::Whole, {s, popped}, {}, 0, 0,
           kEffect);
    b.emit(OpKind::Yield, 0, {}, {});
    b.set_region(saved);
    b.emit(OpKind::For, 0, {b.constant_i32(N)}, {}, 0,
           (uint8_t)(kForReverse | kForBlock), 0, 1, rev_body);
    Function& fn = m.functions[fn_idx];
    fn.val_to_adj_cell.assign(m.types.size(), kNone);
    fn.val_to_adj_cell[s.v] = 0;
    fn.adj_cell_offset = {0};
    fn.n_adj_cells = 1;
    fn.n_adj = 1;
    layout_values(m);

    std::vector<double> vals_i((size_t)m.n_vals, 0.0);
    for (int k = 0; k < N; ++k)
      vals_i[(size_t)m.val_offset[x.v] + (size_t)k] =
          (k == N - 1) ? 1e16 : (k == N - 2 ? 1.0 : (k == 0 ? -1e16 : 0.0));
    std::vector<double> adj_i(1, 0.0);
    IrFrame fi;
    fi.vals = vals_i.data();
    fi.n_vals = m.n_vals;
    fi.adj = adj_i.data();
    fi.n_adj = 1;
    fi.pool = m.pool.data();
    expect_true("sf_reverse_block interp rc == 0",
                interpret(m, fn_idx, fi) == 0);
    // Descending order pops 1e16, then 1.0 (absorbed into 1e16), then -1e16 ->
    // 0.0.
    expect_true("sf_reverse_block interp descending == 0.0",
                same_bits(adj_i[0], 0.0));
    if (jit_available()) {
      JitPolicy pol;
      pol.mode = JitMode::Force;
      JitEntries e;
      e.fwd = fn_idx;
      auto code = JitRunner::compile(m, e, pol, "sf_reverse_block");
      expect_true("sf_reverse_block JIT compiles", code && code->compiled());
      std::vector<double> vals_j = vals_i;
      std::vector<double> adj_j(1, 0.0);
      IrFrame fj;
      fj.vals = vals_j.data();
      fj.n_vals = m.n_vals;
      fj.adj = adj_j.data();
      fj.n_adj = 1;
      fj.pool = m.pool.data();
      expect_true("sf_reverse_block JIT rc == 0",
                  code->run(m, fn_idx, fj) == 0);
      expect_true("sf_reverse_block adj bits", same_bits(adj_i[0], adj_j[0]));
    }
  }

  // 8. Codex R4 Must-Fix #1: Outer two_sum producing non-finite compensation
  //    even when ns = dst + cs is finite (N=256, lane 0 = -3 * 2^970,
  //    lanes 64 & 65 = DBL_MAX / 2, all others 0). Both Interp and forced JIT
  //    (reg-fused & SoA, before & after post-AD passes) must replay chunk 1
  //    and return exact finite 0x1.ffffffffffffep+1023 for both value and
  //    gradient.
  for (const bool force_soa : {false, true}) {
    for (const bool post_ad : {false, true}) {
      constexpr int N = 256;
      const double want = 0x1.ffffffffffffep+1023;
      const std::string tag =
          "r4_mf1_twosum_comp_ovf soa=" + std::to_string((int)force_soa) +
          " post_ad=" + std::to_string((int)post_ad);
      Module m;
      Builder b(m);
      const uint32_t plain_fn = b.begin_function(FunctionRole::LogProb);
      Type xt = Type::vec(N);
      xt.flags = kStaticVar;
      const ValueId x = b.param(xt);
      Type tt = Type::scalar();
      tt.flags = kStaticVar;
      const ValueId theta = b.param(tt);
      Type ot = Type::vec(N);
      const ValueId ones = b.param(ot);
      b.for_loop(b.constant_i32(0), b.constant_i32(N - 1), {},
                 [&](ValueId iv, const std::vector<ValueId>&) {
                   const ValueId xi = b.extract(x, {iv});
                   ValueId term = b.binary(BinaryOp::Mul, xi, theta);
                   if (force_soa) {
                     // Live lane UnaryOp::Log that survives post-AD DCE/LICM,
                     // forcing the 64-lane SoA path in both LogProb and FwdBwd.
                     const ValueId oi = b.extract(ones, {iv});
                     const ValueId lgo = b.unary(UnaryOp::Log, oi);
                     term = b.binary(BinaryOp::Add, term, lgo);
                   }
                   b.target_add(term);
                   return std::vector<ValueId>{};
                 });
      for (OpId oi : m.region(m.functions[plain_fn].body).ops)
        if (m.op(oi).kind == OpKind::For) m.or_op_law(oi, kForBlock);
      AdOptions opt;
      opt.joint = true;
      const AdResult ad = build_reverse_ad(m, plain_fn, opt);
      const uint32_t fb_fn = ad.fwdbwd_fn;
      if (post_ad) {
        run_post_ad_passes(m, plain_fn);
        run_post_ad_passes(m, fb_fn);
        layout_values(m);
      }

      // Direct IR law assertion: both LogProb and FwdBwd carry kForChunkReduce,
      // and force_soa keeps a live UnaryOp::Log inside the FwdBwd For body.
      auto has_chunk_reduce = [&](uint32_t fn_id) {
        for (OpId oi : m.region(m.functions[fn_id].body).ops)
          if (m.op(oi).kind == OpKind::For &&
              (m.op(oi).law & kForChunkReduce) != 0)
            return true;
        return false;
      };
      auto has_loop_log = [&](uint32_t fn_id) {
        for (OpId oi : m.region(m.functions[fn_id].body).ops) {
          if (m.op(oi).kind != OpKind::For) continue;
          for (OpId bi : m.region(m.op(oi).region_id(0)).ops)
            if (m.op(bi).kind == OpKind::Unary &&
                (UnaryOp)m.op(bi).sub == UnaryOp::Log)
              return true;
        }
        return false;
      };
      expect_true(tag + " plain has kForChunkReduce",
                  has_chunk_reduce(plain_fn));
      expect_true(tag + " fwdbwd has kForChunkReduce", has_chunk_reduce(fb_fn));
      if (force_soa) {
        expect_true(tag + " fwdbwd retains live Log for SoA",
                    has_loop_log(fb_fn));
      }

      std::vector<double> vals((size_t)m.n_vals, 0.0);
      const int64_t xoff = m.val_offset[x.v];
      vals[(size_t)(xoff + 0)] = -3.0 * std::ldexp(1.0, 970);
      vals[(size_t)(xoff + 64)] = std::numeric_limits<double>::max() / 2.0;
      vals[(size_t)(xoff + 65)] = std::numeric_limits<double>::max() / 2.0;
      vals[(size_t)m.val_offset[theta.v]] = 1.0;
      const int64_t ooff = m.val_offset[ones.v];
      for (int i = 0; i < N; ++i) vals[(size_t)(ooff + i)] = 1.0;

      const Function& fb = m.functions[fb_fn];
      const int64_t toff = fb.adj_cell_offset[fb.val_to_adj_cell[theta.v]];

      auto run_interp = [&](uint32_t fn_id, double& out_grad) {
        std::vector<double> v = vals;
        std::vector<double> a(
            (size_t)std::max<int64_t>(1, m.functions[fn_id].n_adj), 0.0);
        IrFrame fr;
        fr.vals = v.data();
        fr.n_vals = m.n_vals;
        fr.adj = a.data();
        fr.n_adj = m.functions[fn_id].n_adj;
        fr.lp_adj = 1.0;
        fr.pool = m.pool.data();
        expect_true(tag + " interp rc == 0", interpret(m, fn_id, fr) == 0);
        if (fn_id == fb_fn) out_grad = a[(size_t)toff];
        return fr.lp;
      };
      double grad_i = 0.0;
      const double lp_plain_i = run_interp(plain_fn, grad_i);
      const double lp_fb_i = run_interp(fb_fn, grad_i);
      expect_true(tag + " interp plain == want", same_bits(lp_plain_i, want));
      expect_true(tag + " interp fb == want", same_bits(lp_fb_i, want));
      expect_true(tag + " interp grad == want", same_bits(grad_i, want));

      if (jit_available()) {
        JitPolicy pol;
        pol.mode = JitMode::Force;
        JitEntries e;
        e.fwd = plain_fn;
        e.bwd = fb_fn;
        auto code = JitRunner::compile(m, e, pol, tag.c_str());
        expect_true(tag + " JIT compiles", code && code->compiled());
        auto run_jit = [&](uint32_t fn_id, double& out_grad) {
          std::vector<double> v = vals;
          std::vector<double> a(
              (size_t)std::max<int64_t>(1, m.functions[fn_id].n_adj), 0.0);
          IrFrame fr;
          fr.vals = v.data();
          fr.n_vals = m.n_vals;
          fr.adj = a.data();
          fr.n_adj = m.functions[fn_id].n_adj;
          fr.lp_adj = 1.0;
          fr.pool = m.pool.data();
          expect_true(tag + " JIT rc == 0", code->run(m, fn_id, fr) == 0);
          if (fn_id == fb_fn) out_grad = a[(size_t)toff];
          return fr.lp;
        };
        double grad_j = 0.0;
        const double lp_plain_j = run_jit(plain_fn, grad_j);
        const double lp_fb_j = run_jit(fb_fn, grad_j);
        expect_true(tag + " JIT plain == want", same_bits(lp_plain_j, want));
        expect_true(tag + " JIT fb == want", same_bits(lp_fb_j, want));
        expect_true(tag + " JIT grad == want", same_bits(grad_j, want));
      }
    }
  }

  // 9. Codex R4 Should-Fix #2 & Must-Fix #2: Direct IR law assertions for
  //    kForChunkReduce pair marking. Both partners carry kForChunkReduce or
  //    neither does. Sin (a scalar call per lane) and a top-level explicit
  //    Fma (one rounding in every engine) are eligible; an explicit Fma in a
  //    pure If arm is not, and then NEITHER LogProb nor FwdBwd may carry
  //    kForChunkReduce.
  for (const int case_id : {0, 1, 2}) {
    constexpr int N = 128;
    const std::string tag =
        "r4_sf2_ineligible_pair case=" + std::to_string(case_id);
    Module m;
    Builder b(m);
    const uint32_t plain_fn = b.begin_function(FunctionRole::LogProb);
    Type xt = Type::vec(N);
    xt.flags = kStaticVar;
    const ValueId x = b.param(xt);
    Type tt = Type::scalar();
    tt.flags = kStaticVar;
    const ValueId theta = b.param(tt);
    const ValueId zero = b.constant(0.0);
    b.for_loop(b.constant_i32(0), b.constant_i32(N - 1), {},
               [&](ValueId iv, const std::vector<ValueId>&) {
                 const ValueId xi = b.extract(x, {iv});
                 if (case_id == 0) {
                   // Eligible: Sin runs as a scalar call per lane.
                   b.target_add(b.unary(UnaryOp::Sin,
                                        b.binary(BinaryOp::Mul, xi, theta)));
                 } else if (case_id == 1) {
                   // Eligible: top-level explicit non-contracted Fma (aux =
                   // 0).
                   const ValueId y = b.new_value(Type::scalar());
                   b.emit(OpKind::Ternary, (uint16_t)TernaryOp::Fma,
                          {theta, xi, theta}, {y}, 0);
                   b.target_add(y);
                 } else {
                   // Ineligible: explicit non-contracted Fma (aux = 0) inside
                   // pure If arm.
                   const ValueId cond = b.cmp(CmpOp::Gt, xi, zero);
                   const auto out = b.if_else(
                       cond,
                       [&]() {
                         const ValueId y = b.new_value(Type::scalar());
                         b.emit(OpKind::Ternary, (uint16_t)TernaryOp::Fma,
                                {theta, xi, theta}, {y}, 0);
                         return std::vector<ValueId>{y};
                       },
                       [&]() { return std::vector<ValueId>{xi}; });
                   b.target_add(out[0]);
                 }
                 return std::vector<ValueId>{};
               });
    for (OpId oi : m.region(m.functions[plain_fn].body).ops)
      if (m.op(oi).kind == OpKind::For) m.or_op_law(oi, kForBlock);
    AdOptions opt;
    opt.joint = true;
    const AdResult ad = build_reverse_ad(m, plain_fn, opt);
    const uint32_t fb_fn = ad.fwdbwd_fn;
    auto has_chunk_reduce = [&](uint32_t fn_id) {
      for (OpId oi : m.region(m.functions[fn_id].body).ops)
        if (m.op(oi).kind == OpKind::For &&
            (m.op(oi).law & kForChunkReduce) != 0)
          return true;
      return false;
    };
    const bool want = case_id != 2;
    expect_true(tag + " plain kForChunkReduce",
                has_chunk_reduce(plain_fn) == want);
    expect_true(tag + " fwdbwd kForChunkReduce",
                has_chunk_reduce(fb_fn) == want);
  }
}

void test_m2_expanded_block_simd_parity() {
  const auto mark_blocks = [](Model& M, uint32_t fn) {
    for (OpId oi : M.m.region(M.m.functions[fn].body).ops)
      if (M.m.op(oi).kind == OpKind::For) M.m.or_op_law(oi, kForBlock);
  };
  const auto jit_runner_for = [&](Model& M, bool joint, const char* label) {
    JitPolicy pol;
    pol.mode = JitMode::Force;
    JitEntries e;
    if (joint) {
      e.fwd = M.ad.fwdbwd_fn;
    } else {
      e.fwd = M.ad.fwd_fn;
      e.bwd = M.ad.bwd_fn;
    }
    auto code = JitRunner::compile(M.m, e, pol, label);
    expect_true(std::string(label) + " JIT compiles", code && code->compiled());
    auto r = runner(M);
    r->set_jit(code);
    return r;
  };
  const auto same_bits = [](double a, double b) {
    return std::memcmp(&a, &b, sizeof(double)) == 0;
  };

  // All 6 new BLOCK_* ops (Log1m, Lgamma, Digamma, Erfc, Log1pExp, InvLogit)
  // surrounded by algebraic ops (exercising SoA sub-loop register fusion!)
  // over N = 131 (2 full 64-lane blocks + 3-lane scalar tail), checking exact
  // bitwise Interp == JIT parity for value + gradient in both Default and Fast
  // modes (both Fwd/Bwd and Joint FwdBwd), including edge values.
  constexpr int N = 131;
  const std::vector<UnaryOp> ops = {UnaryOp::Log1m,    UnaryOp::Lgamma,
                                    UnaryOp::Digamma,  UnaryOp::Erfc,
                                    UnaryOp::Log1pExp, UnaryOp::InvLogit};
  for (const UnaryOp u : ops) {
    for (const bool fast : {false, true}) {
      for (const bool joint : {false, true}) {
        const std::string tag = std::string("m2_block_simd ") +
                                unary_op_name(u) + (fast ? " fast" : " def") +
                                (joint ? " joint" : " split");
        auto M = std::make_unique<Model>();
        Builder b(M->m);
        M->lp = b.begin_function(FunctionRole::LogProb);
        const ValueId x = b.param(Type::vec(N));
        const ValueId s = b.param(Type::scalar());
        b.for_loop(b.constant_i32(0), b.constant_i32(N - 1), {},
                   [&](ValueId iv, const std::vector<ValueId>&) {
                     const ValueId xi = b.extract(x, {iv});
                     // Feed `xi` directly into BLOCK_* callout (no algebraic
                     // masking so exact edge operands like -0.0, 1.0, 0.999999
                     // reach the op!).
                     const ValueId y = b.unary(u, xi);
                     // Post-callout algebraic run (exercises sub-loop fusion +
                     // live `xi` crossing the BLOCK_* barrier).
                     const ValueId t1 =
                         b.binary(BinaryOp::Mul, y, b.constant(1.25));
                     const ValueId t2 = b.binary(BinaryOp::Sub, t1, xi);
                     const ValueId t3 = b.binary(BinaryOp::Add, t2, s);
                     b.target_add(t3);
                     return std::vector<ValueId>{};
                   });
        mark_blocks(*M, M->lp);
        PassOptions popt;
        run_stanlir_passes(M->m, M->lp, popt);
        AdOptions aopt;
        aopt.joint = joint;
        M->ad = build_reverse_ad(M->m, M->lp, aopt);
        lower_to_core(M->m);

        // Regular point + independent single-lane exceptional edge points at
        // both full-block (idx = 0, 63, 64) and scalar-tail (idx = 130) lanes,
        // so NaN in one lane never masks forward/backward discrepancies in
        // another lane.
        const double inf = std::numeric_limits<double>::infinity();
        const double qnan = std::numeric_limits<double>::quiet_NaN();
        std::vector<double> base_pt(N + 1);
        for (int k = 0; k < N; ++k) {
          if (u == UnaryOp::Log1m)
            base_pt[k] = -1.5 + 0.015 * k;  // <= 0.45 < 1.0
          else if (u == UnaryOp::Lgamma || u == UnaryOp::Digamma)
            base_pt[k] = 0.25 + 0.05 * k;
          else
            base_pt[k] = -3.0 + 0.05 * k;
        }
        base_pt[N] = 0.1;

        std::vector<std::vector<double>> pts;
        pts.push_back(base_pt);
        const std::vector<double> edge_vals = {0.0,      -0.0, 1.0,   -1.0,
                                               0.999999, 50.0, -50.0, 100.0,
                                               -100.0,   inf,  -inf,  qnan};
        const int edge_lanes[] = {0, 63, 64, 130};
        for (const int lane : edge_lanes) {
          for (const double ev : edge_vals) {
            if (u == UnaryOp::Log1m && ev > 1.0) continue;  // out of domain
            std::vector<double> pt = base_pt;
            pt[lane] = ev;
            pts.push_back(std::move(pt));
          }
        }

        auto r_i = runner(*M);
        std::unique_ptr<InterpRunner> r_j;
        if (jit_available()) r_j = jit_runner_for(*M, joint, tag.c_str());
        for (size_t pi = 0; pi < pts.size(); ++pi) {
          double lp_i = 0.0, lp_j = 0.0;
          std::vector<double> g_i = gradient(*r_i, pts[pi], &lp_i);
          if (r_j) {
            std::vector<double> g_j = gradient(*r_j, pts[pi], &lp_j);
            const auto bits_or_nan = [&](double a, double b) {
              return (std::isnan(a) && std::isnan(b)) || same_bits(a, b);
            };
            expect_true(tag + " pt" + std::to_string(pi) + " lp bits",
                        bits_or_nan(lp_i, lp_j));
            for (int k = 0; k <= N; ++k) {
              expect_true(tag + " pt" + std::to_string(pi) + " g[" +
                              std::to_string(k) + "] bits",
                          bits_or_nan(g_i[k], g_j[k]));
            }
          }
        }
      }
    }
  }
}

// The pullbacks of log1p_exp and erfc outside block loops. log1p_exp's slope
// is inv_logit_lane, which the JIT's block path computes 64 lanes at a time
// for vectors of 4 or more and element by element otherwise; erfc's slope is
// computed inline by the JIT. Both must have the interpreter's bits,
// including at the 700 cutoff, erfc's |x| = 2 switch and underflow, a
// finite x whose square overflows (1e200), a nonzero subnormal slope (27),
// the infinities and NaN, and nonfinite seeds. A NaN result must be NaN on
// both paths; its sign and payload may differ. Every other value must have
// the same bits.
void test_jit_vector_log1p_exp_erfc() {
  const auto same_bits = [](double a, double b) {
    if (std::isnan(a) || std::isnan(b)) return std::isnan(a) && std::isnan(b);
    return std::memcmp(&a, &b, sizeof(double)) == 0;
  };
  {
    // The x = 27 point is meant to give erfc a subnormal, nonzero slope.
    const double slope =
        1.1283791670955126 * std::exp(-27.0 * 27.0);  // 2/sqrt(pi)
    expect_true("erfc slope at 27 is subnormal",
                slope > 0.0 && slope < std::numeric_limits<double>::min());
  }
  for (const UnaryOp u : {UnaryOp::Log1pExp, UnaryOp::Erfc})
    for (const int N : {70, 5, 3, 1})
      for (const bool joint : {false, true}) {
        const std::string tag =
            std::string("jit ") + (u == UnaryOp::Erfc ? "erfc" : "log1p_exp") +
            " n" + std::to_string(N) + (joint ? " joint" : " split");
        auto M = std::make_unique<Model>();
        Builder b(M->m);
        M->lp = b.begin_function(FunctionRole::LogProb);
        const Type ty = N == 1 ? Type::scalar() : Type::vec(N);
        const ValueId x = b.param(ty);
        const ValueId s = b.param(ty);
        const ValueId y = b.unary(u, x);
        const ValueId ys = b.binary(BinaryOp::Mul, y, s);
        b.target_add(N == 1 ? ys : b.reduce(ReduceOp::Sum, ys));
        AdOptions aopt;
        aopt.joint = joint;
        M->ad = build_reverse_ad(M->m, M->lp, aopt);
        lower_to_core(M->m);
        auto r_i = runner(*M);
        if (!jit_available()) continue;
        JitPolicy pol;
        pol.mode = JitMode::Force;
        JitEntries e;
        if (joint) {
          e.fwd = M->ad.fwdbwd_fn;
        } else {
          e.fwd = M->ad.fwd_fn;
          e.bwd = M->ad.bwd_fn;
        }
        auto code = JitRunner::compile(M->m, e, pol, tag.c_str());
        expect_true(tag + " compiles", code && code->compiled());
        auto r_j = runner(*M);
        r_j->set_jit(code);
        std::vector<double> base(2 * N);
        for (int k = 0; k < N; ++k) {
          base[k] = -3.0 + 6.0 * k / std::max(N - 1, 1);
          base[N + k] = 0.75 - 0.01 * k;
        }
        const double inf = std::numeric_limits<double>::infinity();
        const double qnan = std::numeric_limits<double>::quiet_NaN();
        std::vector<std::vector<double>> pts{base};
        for (const double ev :
             {0.0,    -0.0,  2.0,   -2.0,   2.0000000000000004,
              -2.5,   6.0,   27.5,  30.0,   -36.0,
              699.9,  700.0, 700.5, -700.5, -744.0,
              -746.0, 800.0, 27.0,  1e200,  -1e200,
              inf,    -inf,  qnan,  -qnan})
          for (const double sv : {1.25, -0.0, inf, -inf, qnan})
            for (const int lane : {0, N - 1}) {
              std::vector<double> pt = base;
              pt[lane] = ev;
              pt[N + lane] = sv;
              pts.push_back(std::move(pt));
            }
        for (size_t pi = 0; pi < pts.size(); ++pi) {
          double lp_i = 0.0, lp_j = 0.0;
          const std::vector<double> g_i = gradient(*r_i, pts[pi], &lp_i);
          const std::vector<double> g_j = gradient(*r_j, pts[pi], &lp_j);
          expect_true(tag + " pt" + std::to_string(pi) + " lp bits",
                      same_bits(lp_i, lp_j));
          for (size_t k = 0; k < g_i.size(); ++k)
            expect_true(tag + " pt" + std::to_string(pi) + " g[" +
                            std::to_string(k) + "] bits",
                        same_bits(g_i[k], g_j[k]));
        }
      }
}

// log1m outside a loop: the JIT computes log1p(-x) itself and calls the
// runtime only for x > 1, where Stan Math's log1m throws. Its value and
// pullback must have the interpreter's bits.
//
// The model is target += sum(log1m(x .* w) .* (s .* v)) with w = v = 1, so
// u = x .* w is an intermediate whose adjoint the log1m rule writes first
// (kAdjOverwrite), and s sets the seed t of that rule lane by lane. The
// test checks that t = -0.0 reaches the rule as -0.0. The interpreter
// overwrites a cell with 0.0 + t / (u - 1), so t = ±0.0 at u = 0.0 or
// u = -inf gives +0.0, not the -0.0 of t / (u - 1) alone. The points also
// cover u = 1.0 and NaN, where t = 0 gives NaN. The test reads log1m's
// value and the adjoints of u and y from the frame, since adding into x's
// adjoint would turn -0.0 into +0.0. A vector of 70 runs the JIT's block
// path, and a scalar its element-by-element rule.
void test_jit_vector_log1m() {
  const auto bits = [](double a) {
    uint64_t u;
    std::memcpy(&u, &a, sizeof(double));
    return u;
  };
  const auto same_bits = [&](double a, double b) { return bits(a) == bits(b); };
  for (const int N : {70, 1})
    for (const bool joint : {false, true}) {
      const std::string tag = std::string("jit log1m n") + std::to_string(N) +
                              (joint ? " joint" : " split");
      auto M = std::make_unique<Model>();
      Builder b(M->m);
      M->lp = b.begin_function(FunctionRole::LogProb);
      const Type ty = N == 1 ? Type::scalar() : Type::vec(N);
      const ValueId x = b.param(ty);
      const ValueId w = b.param(ty);
      const ValueId s = b.param(ty);
      const ValueId v = b.param(ty);
      const ValueId u = b.binary(BinaryOp::Mul, x, w);
      const ValueId y = b.unary(UnaryOp::Log1m, u);
      const ValueId sc = b.binary(BinaryOp::Mul, s, v);
      const ValueId ys = b.binary(BinaryOp::Mul, y, sc);
      b.target_add(N == 1 ? ys : b.reduce(ReduceOp::Sum, ys));
      AdOptions aopt;
      aopt.joint = joint;
      M->ad = build_reverse_ad(M->m, M->lp, aopt);
      lower_to_core(M->m);
      // The log1m rule overwrites u's adjoint rather than adding to it. Find
      // that adjoint's offset in the frame, to read its raw bits, and the
      // offset of the rule's seed t (operand 3), which a vector reads from
      // y's adjoint and a scalar keeps as a value.
      int64_t u_off = -1, t_off = -1;
      for (const uint32_t fn : {M->ad.bwd_fn, M->ad.fwdbwd_fn}) {
        if (fn == kNone) continue;
        const Function& f = M->m.functions[fn];
        for (OpId oi : M->m.region(f.body).ops) {
          const ir::Op& op = M->m.op(oi);
          if (op.kind != OpKind::AdjAccum ||
              (AdjMode)op.sub != AdjMode::UnaryRule ||
              (UnaryOp)(op.aux & 0xFFFFu) != UnaryOp::Log1m ||
              (op.flags & kAdjOverwrite) == 0)
            continue;
          const ValueId dst = M->m.in(op, 0);
          const uint32_t c = dst.v < f.val_to_adj_cell.size()
                                 ? f.val_to_adj_cell[dst.v]
                                 : kNone;
          if (c != kNone) u_off = f.adj_cell_offset[c];
          t_off = M->m.val_offset[M->m.in(op, 3).v];
        }
      }
      expect_true(tag + " log1m rule overwrites a cell", u_off >= 0);
      // y's adjoint is the log1m rule's seed t. The Mul rule of ys = y * sc
      // must overwrite it with 1.0 * sc, so that s = -0.0 gives t = -0.0. An
      // add into a zeroed cell would give 0.0 + -0.0 = +0.0 instead. The
      // rule overwrites only when every cell that it writes is fresh, and a
      // parameter's cell is always zeroed, hence sc = s .* v and not s. A
      // scalar y's adjoint is a value, not a cell, and needs no overwrite.
      for (const uint32_t fn : {M->ad.bwd_fn, M->ad.fwdbwd_fn}) {
        if (fn == kNone) continue;
        const Function& f = M->m.functions[fn];
        const uint32_t c =
            y.v < f.val_to_adj_cell.size() ? f.val_to_adj_cell[y.v] : kNone;
        if (c == kNone) continue;
        bool y_overwritten = false;
        for (OpId oi : M->m.region(f.body).ops) {
          const ir::Op& op = M->m.op(oi);
          if (op.kind != OpKind::AdjAccum ||
              (AdjMode)op.sub != AdjMode::BinaryRule)
            continue;
          for (int k = 0; k < 2; ++k)
            if (M->m.in(op, k) == y && (op.flags & kAdjOverwrite))
              y_overwritten = true;
        }
        expect_true(tag + " Mul rule overwrites y's adjoint", y_overwritten);
      }
      expect_true(tag + " log1m rule has a seed", t_off >= 0);
      const int64_t y_off = M->m.val_offset[y.v];
      auto r_i = runner(*M);
      if (!jit_available()) continue;
      JitPolicy pol;
      pol.mode = JitMode::Force;
      JitEntries e;
      if (joint) {
        e.fwd = M->ad.fwdbwd_fn;
      } else {
        e.fwd = M->ad.fwd_fn;
        e.bwd = M->ad.bwd_fn;
      }
      auto code = JitRunner::compile(M->m, e, pol, tag.c_str());
      expect_true(tag + " compiles", code && code->compiled());
      auto r_j = runner(*M);
      r_j->set_jit(code);
      // Parameters: x[0, N), w[N, 2N), s[2N, 3N), v[3N, 4N).
      std::vector<double> base(4 * N);
      for (int k = 0; k < N; ++k) {
        base[k] = -2.0 + 0.04 * k;  // up to 0.76
        base[N + k] = 1.0;
        base[2 * N + k] = 1.25;
        base[3 * N + k] = 1.0;
      }
      const double qnan = std::numeric_limits<double>::quiet_NaN();
      const double inf = std::numeric_limits<double>::infinity();
      struct Pt {
        std::vector<double> v;
        int lane;  // -1: none
        double x, seed;
      };
      std::vector<Pt> pts{{base, -1, 0.0, 0.0}};
      const std::vector<int> lanes =
          N == 1 ? std::vector<int>{0} : std::vector<int>{0, 63, N - 1};
      for (const double ev :
           {0.0, -0.0, 1.0, 0.999999, -1e300, -inf, qnan, -qnan})
        for (const double sv : {1.25, 0.0, -0.0})
          for (const int lane : lanes) {
            std::vector<double> pt = base;
            pt[lane] = ev;
            pt[2 * N + lane] = sv;
            pts.push_back({pt, lane, ev, sv});
          }
      // A NaN payload that no rule computes marks u's adjoint cell, y's
      // value and the seed t before each JIT call. The scalar joint function
      // keeps them in registers and never stores them; every other case
      // must store them.
      double unwritten;
      const uint64_t unwritten_bits = 0x7FF4DEADBEEF0001ull;
      std::memcpy(&unwritten, &unwritten_bits, sizeof(double));
      bool stored = true, y_stored = true, t_stored = true;
      // Joint mode compares the lp that the joint gradient entry returns; a
      // separate forward() would run a different function.
      const auto grad = [&](InterpRunner& r, const std::vector<double>& v,
                            double* lp) {
        if (!joint) return gradient(r, v, lp);
        std::vector<double> g(v.size());
        *lp = r.gradient(v.data(), 1.0, g.data());
        return g;
      };
      for (size_t pi = 0; pi < pts.size(); ++pi) {
        const Pt& p = pts[pi];
        const std::string at = tag + " pt" + std::to_string(pi);
        double lp_i = 0.0, lp_j = 0.0;
        const std::vector<double> g_i = grad(*r_i, p.v, &lp_i);
        if (u_off >= 0) std::fill_n(r_j->frame().adj + u_off, N, unwritten);
        if (t_off >= 0) std::fill_n(r_j->frame().vals + t_off, N, unwritten);
        std::fill_n(r_j->frame().vals + y_off, N, unwritten);
        const std::vector<double> g_j = grad(*r_j, p.v, &lp_j);
        expect_true(at + " lp bits", same_bits(lp_i, lp_j));
        for (int k = 0; k < 4 * N; ++k)
          expect_true(at + " g[" + std::to_string(k) + "] bits",
                      same_bits(g_i[k], g_j[k]));
        // log1m's raw output: +0.0 -> -0.0, -0.0 -> +0.0, and a NaN keeps
        // its payload with the sign flipped, since log1m(x) is log1p(-x).
        const double* y_i = r_i->frame().vals + y_off;
        const double* y_j = r_j->frame().vals + y_off;
        const auto check_y = [&](const char* who, const double* yv) {
          if (p.lane < 0) return;
          const double yl = yv[p.lane];
          const std::string w =
              at + " " + who + " log1m(" + std::to_string(p.x) + ") bits";
          if (p.x == 0.0)
            expect_true(w, bits(yl) == bits(-p.x));
          else if (std::isnan(p.x))
            expect_true(
                w, std::isnan(yl) && std::signbit(yl) != std::signbit(p.x));
        };
        const auto is_unwritten = [&](double v) {
          return same_bits(v, unwritten) || (stanli::poison_scratch_enabled() &&
                                             bits(v) == stanli::kPoisonU64);
        };
        check_y("interpreter", y_i);
        if (is_unwritten(y_j[0])) {
          y_stored = false;
        } else {
          for (int k = 0; k < N; ++k)
            expect_true(at + " y[" + std::to_string(k) + "] bits",
                        same_bits(y_i[k], y_j[k]));
          check_y("JIT", y_j);
        }
        // The seed that reaches log1m's rule is s itself, -0.0 included.
        if (t_off >= 0 && p.lane >= 0) {
          const double* t_i = r_i->frame().vals + t_off;
          const double* t_j = r_j->frame().vals + t_off;
          expect_true(at + " interpreter log1m seed bits",
                      bits(t_i[p.lane]) == bits(p.seed));
          if (is_unwritten(t_j[0]))
            t_stored = false;
          else
            expect_true(at + " JIT log1m seed bits",
                        bits(t_j[p.lane]) == bits(p.seed));
        }
        if (u_off < 0) continue;
        const double* adj_i = r_i->frame().adj + u_off;
        const double* adj_j = r_j->frame().adj + u_off;
        if (is_unwritten(adj_j[0])) {
          stored = false;
          continue;
        }
        for (int k = 0; k < N; ++k)
          expect_true(at + " adj u[" + std::to_string(k) + "] bits",
                      same_bits(adj_i[k], adj_j[k]));
        if (p.lane < 0 || p.seed != 0.0) continue;
        // A zero seed: +0.0 at u = 0 and u = -inf whatever the seed's sign,
        // and NaN at u = 1 and u = NaN.
        const double au = adj_j[p.lane];
        if (p.x == 0.0 || p.x == -inf)
          expect_true(at + " adj u is +0.0", bits(au) == bits(0.0));
        else if (p.x == 1.0 || std::isnan(p.x))
          expect_true(at + " adj u is NaN", std::isnan(au));
      }
      if (N != 1 || !joint) {
        expect_true(tag + " JIT stores u's adjoint", stored);
        expect_true(tag + " JIT stores y", y_stored);
        // Inlined scalar log1m pullback keeps seed t in a register even in
        // split mode.
        if (N != 1) expect_true(tag + " JIT stores log1m's seed", t_stored);
      }
      // x > 1 must raise log1m's error from the gradient entry, which runs
      // the compiled joint function in joint mode.
      std::vector<double> above = base;
      above[N - 1] = 1.5;
      std::vector<double> g_above(4 * N);
      expect_true(tag + " interpreter gradient raises above 1",
                  throws<std::domain_error>(
                      [&] { r_i->gradient(above.data(), 1.0, g_above.data()); },
                      "log1m"));
      expect_true(tag + " JIT gradient raises above 1",
                  throws<std::domain_error>(
                      [&] { r_j->gradient(above.data(), 1.0, g_above.data()); },
                      "log1m"));
    }
}

void test_m2_speculative_checked_block_loop() {
  constexpr int N = 131;
  const auto jit_runner_for = [&](Model& M, bool joint, const char* label) {
    JitPolicy pol;
    pol.mode = JitMode::Force;
    JitEntries e;
    if (joint) {
      e.fwd = M.ad.fwdbwd_fn;
    } else {
      e.fwd = M.ad.fwd_fn;
      e.bwd = M.ad.bwd_fn;
    }
    auto code = JitRunner::compile(M.m, e, pol, label);
    expect_true(std::string(label) + " JIT compiles", code && code->compiled());
    auto r = runner(M);
    r->set_jit(code);
    return r;
  };
  const auto same_bits = [](double a, double b) {
    return std::memcmp(&a, &b, sizeof(double)) == 0;
  };

  auto count_for_with_law = [](const Module& m, uint32_t fn, uint8_t law_bit) {
    int n = 0;
    std::function<void(RegionId)> walk = [&](RegionId r) {
      for (OpId oi : m.region(r).ops) {
        const ir::Op op = m.op(oi);
        if (op.kind == OpKind::For && (op.law & law_bit) != 0) ++n;
        for (int k = 0; k < op.n_regions; ++k) walk(op.region_id(k));
      }
    };
    walk(m.functions[fn].body);
    return n;
  };

  auto build_model = [&](bool fast, bool joint, const std::string& tag) {
    auto M = std::make_unique<Model>();
    Builder b(M->m);
    M->lp = b.begin_function(FunctionRole::LogProb);
    const ValueId a = b.param(Type::vec(N));
    const ValueId bv = b.param(Type::vec(N));
    const ValueId y = b.param(Type::vec(N));
    const ValueId prior_p = b.param(Type::scalar());

    // Active prior contribution: 123.5 - 0.5 * prior_p^2 + 2.0 * a[0].
    // Must stay untouched on any_bad reject AND preserve gradients on any_oos!
    const ValueId a0 = b.extract(a, {b.constant_i32(0)});
    const ValueId prior_lp =
        b.binary(BinaryOp::Add, b.constant(123.5),
                 b.binary(BinaryOp::Add,
                          b.binary(BinaryOp::Mul, b.constant(-0.5),
                                   b.unary(UnaryOp::Square, prior_p)),
                          b.binary(BinaryOp::Mul, b.constant(2.0), a0)));
    b.target_add(prior_lp);

    auto is_not_pos = [](Builder& bd, ValueId vec, ValueId iv) -> ValueId {
      const ValueId v = bd.extract(vec, {iv});
      const ValueId ok = bd.cmp(CmpOp::Gt, v, bd.constant(0.0));
      return bd.unary(UnaryOp::Not, ok);  // true for <= 0 OR NaN
    };

    SpeculativeCheckedLoopSpec spec;
    spec.lo = b.constant_i32(0);
    spec.hi = b.constant_i32(N - 1);
    spec.is_var = true;
    spec.target_add_flags = fast ? 0 : kCompensated;
    spec.checks.push_back(
        {[&](Builder& bd, ValueId iv) { return is_not_pos(bd, a, iv); },
         [&](Builder& bd, ValueId iv) {
           const ValueId idx1 =
               bd.binary(BinaryOp::IAdd, iv, bd.constant_i32(1));
           bd.reject("arg0_bad", {idx1});
         }});
    spec.checks.push_back(
        {[&](Builder& bd, ValueId iv) { return is_not_pos(bd, bv, iv); },
         [&](Builder& bd, ValueId iv) {
           const ValueId idx1 =
               bd.binary(BinaryOp::IAdd, iv, bd.constant_i32(1));
           bd.reject("arg1_bad", {idx1});
         }});
    spec.is_outside_support = [&](Builder& bd, ValueId iv) -> ValueId {
      const ValueId yi = bd.extract(y, {iv});
      return bd.cmp(CmpOp::Lt, yi, bd.constant(0.0));
    };
    spec.emit_body = [&](Builder& bd, ValueId iv) -> ValueId {
      const ValueId ai = bd.extract(a, {iv});
      const ValueId bi = bd.extract(bv, {iv});
      const ValueId yi = bd.extract(y, {iv});
      const ValueId ly = bd.unary(UnaryOp::Log, yi);
      const ValueId lb = bd.unary(UnaryOp::Log, bi);
      const ValueId alb = bd.binary(BinaryOp::Mul, ai, lb);
      const ValueId lg = bd.unary(UnaryOp::Lgamma, ai);
      return bd.binary(BinaryOp::Sub, bd.binary(BinaryOp::Add, ly, alb), lg);
    };
    emit_speculative_checked_block_loop(b, spec);

    PassOptions popt;
    run_stanlir_passes(M->m, M->lp, popt);
    // 2 runtime vector check loops + Loop 2 are all marked kForBlock, in
    // every build: the interpreter runs them as tiles without the JIT.
    expect_true(tag + " check loops + Loop 2 marked kForBlock",
                count_for_with_law(M->m, M->lp, kForBlock) == 3);

    AdOptions aopt;
    aopt.joint = joint;
    M->ad = build_reverse_ad(M->m, M->lp, aopt);
    if (joint && !fast) {
      expect_true(
          tag + " check loops + Loop 2 marked kForChunkReduce",
          count_for_with_law(M->m, M->ad.fwdbwd_fn, kForChunkReduce) == 3);
    }

    lower_to_core(M->m);
    assert_module_valid(M->m, IrStage::Core, "speculative_checked_block_loop");
    return M;
  };

  auto ref_eval = [&](const std::vector<double>& pt,
                      std::vector<double>& ref_g) {
    const double prior_p = pt[3 * N];
    double lp = 123.5 - 0.5 * prior_p * prior_p + 2.0 * pt[0];
    ref_g.assign(3 * N + 1, 0.0);
    ref_g[0] += 2.0;
    ref_g[3 * N] = -prior_p;
    for (int i = 0; i < N; ++i) {
      const double ai = pt[i], bi = pt[N + i], yi = pt[2 * N + i];
      lp += (std::log(yi) + ai * std::log(bi)) -
            unary_value_of<UnaryOp::Lgamma>(0u, ai);
      ref_g[i] += std::log(bi) - unary_value_of<UnaryOp::Digamma>(0u, ai);
      ref_g[N + i] += ai / bi;
      ref_g[2 * N + i] += 1.0 / yi;
    }
    return lp;
  };

  for (const bool fast : {false, true}) {
    for (const bool joint : {false, true}) {
      const std::string tag = std::string("spec_checked ") +
                              (fast ? "fast" : "def") +
                              (joint ? " joint" : " split");
      auto M = build_model(fast, joint, tag);
      auto r_i = runner(*M);
      std::unique_ptr<InterpRunner> r_j;
      if (jit_available()) r_j = jit_runner_for(*M, joint, tag.c_str());

      // (a) Competing multi-arg errors: arg0 fails at i=5 (1-based 6),
      //     arg1 fails earlier at i=2 (1-based 3) -> MUST throw arg0's error
      //     at 1-based index 6 AND leave frame.lp untouched at the prior lp!
      {
        std::vector<double> pt(3 * N + 1, 1.5);
        pt[5] = -1.0;      // arg0 fails at i=5 (1-based 6)
        pt[N + 2] = -2.0;  // arg1 fails earlier at i=2 (1-based 3)
        pt[3 * N] = 3.0;  // prior_p = 3.0 -> prior_lp = 123.5 - 4.5 + 3.0 = 122
        const double expected_prefix_lp = 123.5 - 0.5 * 3.0 * 3.0 + 2.0 * 1.5;
        for (InterpRunner* r : {r_i.get(), r_j.get()}) {
          if (!r) continue;
          const std::string eng = (r == r_i.get()) ? "interp" : "jit";
          bool threw = false;
          std::string msg;
          try {
            (void)gradient(*r, pt);
          } catch (const std::domain_error& e) {
            threw = true;
            msg = e.what();
          }
          expect_true(tag + " " + eng + " competing error throws", threw);
          expect_true(tag + " " + eng + " throws arg0_bad (got: " + msg + ")",
                      msg.find("arg0_bad") != std::string::npos);
          expect_true(tag + " " + eng + " throws index 6 (got: " + msg + ")",
                      msg.find("6") != std::string::npos);
          expect_true(tag + " " + eng + " frame.lp untouched",
                      r->frame().lp == expected_prefix_lp);
        }
      }

      // (b) Whole-density any_outside_support with singular lanes:
      //     y[7] = -0.5 COMBINED with y[8] = 0.0 (log(0) -> 0/0), y[9] = NaN,
      //     y[10] = +Inf, y[11] = 1e308 -> returns -inf, ALL density-only
      //     gradients are exact 0.0 (never NaN!), AND prior gradients
      //     (d/d(prior_p) == -prior_p, d/d(a[0]) == 2.0) are 100% preserved!
      {
        std::vector<double> pt(3 * N + 1);
        for (int i = 0; i < N; ++i) {
          pt[i] = 1.2 + 0.01 * i;
          pt[N + i] = 0.8 + 0.02 * i;
          pt[2 * N + i] = 0.5 + 0.03 * i;
        }
        pt[2 * N + 7] = -0.5;
        pt[2 * N + 8] = 0.0;
        pt[2 * N + 9] = std::numeric_limits<double>::quiet_NaN();
        pt[2 * N + 10] = std::numeric_limits<double>::infinity();
        pt[2 * N + 11] = 1e308;
        pt[3 * N] = 2.75;

        for (InterpRunner* r : {r_i.get(), r_j.get()}) {
          if (!r) continue;
          const std::string eng = (r == r_i.get()) ? "interp" : "jit";
          double lp = 0.0;
          std::vector<double> g = gradient(*r, pt, &lp);
          expect_true(tag + " oos " + eng + " lp == -inf",
                      std::isinf(lp) && lp < 0.0);
          expect_true(tag + " oos " + eng + " prior g[a[0]] == 2.0",
                      g[0] == 2.0);
          expect_true(tag + " oos " + eng + " prior g[prior_p] == -2.75",
                      g[3 * N] == -2.75);
          for (int k = 1; k < 3 * N; ++k) {
            expect_true(
                tag + " oos " + eng + " g[" + std::to_string(k) + "] == 0.0",
                g[k] == 0.0);
          }
        }
      }

      // (c) Happy path: exact value & gradient parity with reference loop AND
      //     exact bitwise Interp == JIT parity.
      {
        std::vector<double> pt(3 * N + 1);
        for (int i = 0; i < N; ++i) {
          pt[i] = 1.2 + 0.01 * i;
          pt[N + i] = 0.8 + 0.02 * i;
          pt[2 * N + i] = 0.5 + 0.03 * i;
        }
        pt[3 * N] = -1.25;
        std::vector<double> ref_g;
        const double ref_lp = ref_eval(pt, ref_g);
        double lp_i = 0.0;
        std::vector<double> g_i = gradient(*r_i, pt, &lp_i);
        expect_true(tag + " happy lp matches ref",
                    std::fabs(lp_i - ref_lp) <= 1e-11 * std::fabs(ref_lp));
        for (int k = 0; k < 3 * N + 1; ++k) {
          expect_true(tag + " happy g[" + std::to_string(k) + "] matches ref",
                      std::fabs(g_i[k] - ref_g[k]) <=
                          1e-12 * std::max(1.0, std::fabs(ref_g[k])));
        }
        if (r_j) {
          double lp_j = 0.0;
          std::vector<double> g_j = gradient(*r_j, pt, &lp_j);
          expect_true(tag + " happy interp == jit lp bits",
                      same_bits(lp_i, lp_j));
          for (int k = 0; k < 3 * N + 1; ++k) {
            expect_true(
                tag + " happy interp == jit g[" + std::to_string(k) + "] bits",
                same_bits(g_i[k], g_j[k]));
          }
        }
      }
    }
  }
}

void test_m2_prove_no_throw_e2e() {
  const auto jit_runner_for = [&](Model& M, const char* label) {
    JitPolicy pol;
    pol.mode = JitMode::Force;
    JitEntries e;
    e.fwd = M.ad.fwd_fn;
    e.bwd = M.ad.bwd_fn;
    auto code = JitRunner::compile(M.m, e, pol, label);
    expect_true(std::string(label) + " JIT compiles", code && code->compiled());
    auto r = runner(M);
    r->set_jit(code);
    return r;
  };

  // (1) log1p(square(x) / sqrt(z)) MUST keep kMayThrow/kLog1pChecked and throw
  //     domain_error at x=1.0, z=-0.0 in BOTH Interp and forced JIT.
  {
    auto M = std::make_unique<Model>();
    Builder b(M->m);
    M->lp = b.begin_function(FunctionRole::LogProb);
    const ValueId x = b.param(Type::scalar());
    const ValueId z = b.param(Type::scalar());
    const ValueId q = b.binary(BinaryOp::Div, b.unary(UnaryOp::Square, x),
                               b.unary(UnaryOp::Sqrt, z));
    const ValueId y = b.emit1(OpKind::Unary, (uint16_t)UnaryOp::Log1p, {q},
                              b.module().type(q), kLog1pChecked, 0, kMayThrow);
    b.target_add(y);
    run_stanlir_passes(M->m, M->lp);
    M->ad = build_reverse_ad(M->m, M->lp);
    lower_to_core(M->m);

    auto r_i = runner(*M);
    std::unique_ptr<InterpRunner> r_j;
    if (jit_available()) r_j = jit_runner_for(*M, "prove_div_sqrt");

    for (InterpRunner* r : {r_i.get(), r_j.get()}) {
      if (!r) continue;
      const std::string eng = (r == r_i.get()) ? "interp" : "jit";
      bool threw = false;
      try {
        (void)gradient(*r, {1.0, -0.0});
      } catch (const std::domain_error&) {
        threw = true;
      }
      expect_true("prove_no_throw e2e div_sqrt(-0.0) throws (" + eng + ")",
                  threw);
      double lp = 0.0;
      (void)gradient(*r, {1.0, 4.0}, &lp);
      expect_true(
          "prove_no_throw e2e div_sqrt(4.0) == log1p(0.5) (" + eng + ")",
          std::fabs(lp - std::log1p(0.5)) < 1e-12);
    }
  }

  // (2) log1p(x) guarded by if (x < -1) reject; clears kMayThrow/kLog1pChecked:
  //     at x = NaN returns NaN without throwing (matching Stan Math), and
  //     at x = -1.0 - 1e-12 throws domain_error in both Interp and forced JIT.
  {
    auto M = std::make_unique<Model>();
    Builder b(M->m);
    M->lp = b.begin_function(FunctionRole::LogProb);
    const ValueId x = b.param(Type::scalar());
    const ValueId bad = b.cmp(CmpOp::Lt, x, b.constant(-1.0));
    b.if_else(
        bad,
        [&]() -> std::vector<ValueId> {
          b.reject("x < -1");
          return {};
        },
        []() -> std::vector<ValueId> { return {}; });
    const ValueId y = b.emit1(OpKind::Unary, (uint16_t)UnaryOp::Log1p, {x},
                              b.module().type(x), kLog1pChecked, 0, kMayThrow);
    b.target_add(y);
    run_stanlir_passes(M->m, M->lp);
    M->ad = build_reverse_ad(M->m, M->lp);
    lower_to_core(M->m);

    auto r_i = runner(*M);
    std::unique_ptr<InterpRunner> r_j;
    if (jit_available()) r_j = jit_runner_for(*M, "prove_guarded_log1p");

    for (InterpRunner* r : {r_i.get(), r_j.get()}) {
      if (!r) continue;
      const std::string eng = (r == r_i.get()) ? "interp" : "jit";
      bool threw_nan = false;
      double lp_nan = 0.0;
      try {
        (void)gradient(*r, {std::numeric_limits<double>::quiet_NaN()}, &lp_nan);
      } catch (const std::exception&) {
        threw_nan = true;
      }
      expect_true(
          "prove_no_throw e2e guarded log1p(NaN) no throw (" + eng + ")",
          !threw_nan);
      expect_true(
          "prove_no_throw e2e guarded log1p(NaN) returns NaN (" + eng + ")",
          std::isnan(lp_nan));

      bool threw_oob = false;
      try {
        (void)gradient(*r, {-1.0 - 1e-12});
      } catch (const std::domain_error&) {
        threw_oob = true;
      }
      expect_true(
          "prove_no_throw e2e guarded log1p(-1-1e-12) throws (" + eng + ")",
          threw_oob);
    }
  }
}

void test_m2_block_fusion_barriers() {
  constexpr int N = 131;
  constexpr int T = 16;
  const auto jit_runner_for = [&](Model& M, bool joint, const char* label) {
    JitPolicy pol;
    pol.mode = JitMode::Force;
    JitEntries e;
    if (joint) {
      e.fwd = M.ad.fwdbwd_fn;
    } else {
      e.fwd = M.ad.fwd_fn;
      e.bwd = M.ad.bwd_fn;
    }
    auto code = JitRunner::compile(M.m, e, pol, label);
    expect_true(std::string(label) + " JIT compiles", code && code->compiled());
    auto r = runner(M);
    r->set_jit(code);
    return r;
  };
  const auto same_bits = [](double a, double b) {
    return std::memcmp(&a, &b, sizeof(double)) == 0;
  };

  // Combines BLOCK_* callouts (Log, InvLogit, Lgamma) with:
  //   - failing-lane Reject inside kForBlock
  //   - indirect Extract (table[idx[iv]])
  //   - pure If (kPureIf)
  //   - Select
  //   - AdjRead/AdjAccum (scalar param `s` + indirect `table` adjoints)
  for (const bool joint : {false, true}) {
    const std::string tag =
        std::string("m2_fusion_barriers ") + (joint ? "joint" : "split");
    auto M = std::make_unique<Model>();
    Builder b(M->m);
    M->lp = b.begin_function(FunctionRole::LogProb);
    const ValueId x = b.param(Type::vec(N));
    const ValueId table = b.param(Type::vec(T));
    const ValueId s = b.param(Type::scalar());
    // Data index vector mapping 0..N-1 -> 0..T-1
    std::vector<double> idx_vals(N);
    for (int i = 0; i < N; ++i) idx_vals[i] = (double)((i * 7 + 3) % T);
    const ValueId idx_vec = b.constant_vec(idx_vals);

    b.target_add(b.constant(42.25));
    b.for_loop(
        b.constant_i32(0), b.constant_i32(N - 1), {},
        [&](ValueId iv, const std::vector<ValueId>&) {
          const ValueId xi = b.extract(x, {iv});
          // Failing-lane Reject barrier inside kForBlock (compute lane1 outside
          // the Reject arm so the arm contains only Reject + empty Yield and
          // stays eligible for block SIMD lowering).
          const ValueId bad = b.cmp(CmpOp::Lt, xi, b.constant(-10.0));
          const ValueId lane1 = b.binary(BinaryOp::IAdd, iv, b.constant_i32(1));
          b.if_else(
              bad,
              [&]() -> std::vector<ValueId> {
                b.reject("barrier_lane_bad", {lane1});
                return {};
              },
              []() -> std::vector<ValueId> { return {}; });

          // Indirect Extract barrier
          const ValueId tidx = b.cast(CastOp::ToI32, b.extract(idx_vec, {iv}));
          const ValueId tv = b.extract(table, {tidx});

          // Pre-callout algebraic run -> BLOCK_INV_LOGIT
          const ValueId z = b.binary(BinaryOp::Add, xi, s);
          const ValueId p = b.unary(UnaryOp::InvLogit, z);

          // Pure If barrier (value-returning, no effects)
          const ValueId cond = b.cmp(CmpOp::Gt, xi, b.constant(0.0));
          std::vector<ValueId> br = b.if_else(
              cond,
              [&]() -> std::vector<ValueId> {
                return {b.binary(BinaryOp::Mul, p, tv)};
              },
              [&]() -> std::vector<ValueId> {
                return {b.binary(BinaryOp::Add, p, tv)};
              });

          // BLOCK_LGAMMA callout on positive shifted value
          const ValueId pos = b.binary(
              BinaryOp::Add, b.unary(UnaryOp::Square, xi), b.constant(1.5));
          const ValueId lg = b.unary(UnaryOp::Lgamma, pos);

          // Select barrier + post-callout algebraic run
          const ValueId sel = b.select(cond, br[0], lg);
          const ValueId term = b.binary(BinaryOp::Sub, sel, p);
          b.target_add(term);
          return std::vector<ValueId>{};
        });

    for (OpId oi : M->m.region(M->m.functions[M->lp].body).ops)
      if (M->m.op(oi).kind == OpKind::For) M->m.or_op_law(oi, kForBlock);

    run_stanlir_passes(M->m, M->lp);
    AdOptions aopt;
    aopt.joint = joint;
    M->ad = build_reverse_ad(M->m, M->lp, aopt);
    lower_to_core(M->m);
    assert_module_valid(M->m, IrStage::Core, "m2_block_fusion_barriers");

    auto r_i = runner(*M);
    std::unique_ptr<InterpRunner> r_j;
    if (jit_available()) r_j = jit_runner_for(*M, joint, tag.c_str());

    // Happy path: exact bitwise Interp == JIT parity
    std::vector<double> pt(N + T + 1);
    for (int i = 0; i < N; ++i) pt[i] = -2.0 + 0.035 * i;
    for (int t = 0; t < T; ++t) pt[N + t] = 0.5 + 0.1 * t;
    pt[N + T] = 0.3;

    double lp_i = 0.0, lp_j = 0.0;
    std::vector<double> g_i = gradient(*r_i, pt, &lp_i);
    if (r_j) {
      std::vector<double> g_j = gradient(*r_j, pt, &lp_j);
      expect_true(tag + " happy lp bits", same_bits(lp_i, lp_j));
      for (size_t k = 0; k < pt.size(); ++k) {
        expect_true(tag + " happy g[" + std::to_string(k) + "] bits",
                    same_bits(g_i[k], g_j[k]));
      }
    }

    // Failing-lane replay at block lane (iv=5, iv=63) and tail lane (iv=129)
    for (const int fail_lane : {5, 63, 129}) {
      std::vector<double> bad_pt = pt;
      bad_pt[fail_lane] = -25.0;
      std::string msg_i, msg_j;
      bool threw_i = false, threw_j = false;
      try {
        (void)gradient(*r_i, bad_pt);
      } catch (const std::domain_error& e) {
        threw_i = true;
        msg_i = e.what();
      }
      expect_true(
          tag + " fail lane " + std::to_string(fail_lane) + " interp",
          threw_i && msg_i.find("barrier_lane_bad") != std::string::npos);
      if (r_j) {
        try {
          (void)gradient(*r_j, bad_pt);
        } catch (const std::domain_error& e) {
          threw_j = true;
          msg_j = e.what();
        }
        expect_true(tag + " fail lane " + std::to_string(fail_lane) + " jit",
                    threw_j && msg_j == msg_i);
      }
    }
  }
}

void test_interp_flat_vm_parity() {
  struct VmExpect {
    int cls = 0;  // 0=ok, 1=domain_error, 2=FatalError, 3=out_of_range
    std::string err_substr;
    std::string print_prefix;
    double lp = 0.0;
    std::vector<double> grad;
    bool check_bits = false;
    double tol = 1e-11;
  };
  auto check_val = [](const std::string& label, double got, double exp,
                      bool bits, double tol) {
    if (std::isnan(exp)) {
      expect_true(label + " is NaN", std::isnan(got));
    } else if (std::isinf(exp)) {
      expect_true(label + " inf match", got == exp);
    } else if (bits) {
      expect_true(label + " bits", same_bits(got, exp));
    } else {
      expect_true(label + " close",
                  std::fabs(got - exp) <= tol * (1.0 + std::fabs(exp)));
    }
  };
  auto compare_model =
      [&](const std::string& tag, const Model& M,
          const std::vector<std::vector<double>>& pts,
          const std::function<VmExpect(const std::vector<double>&)>& oracle) {
        InterpRunner r_vm(M.m, M.ad, M.lp, M.wa);
        std::unique_ptr<InterpRunner> r_jit;
        std::shared_ptr<const JitRunner> jit_code, jit_lp_code;
        if (jit_available()) {
          JitPolicy pol;
          pol.mode = JitMode::Force;
          pol.count_runs = true;
          JitEntries e;
          if (M.ad.fwdbwd_fn != kNone) {
            e.fwd = M.ad.fwdbwd_fn;
          } else {
            e.fwd = M.ad.fwd_fn;
            e.bwd = M.ad.bwd_fn;
          }
          jit_code = JitRunner::compile(M.m, e, pol, tag);
          expect_true(tag + " jit compiled", jit_code && jit_code->compiled());
          JitEntries e_lp;
          e_lp.fwd = M.lp;
          jit_lp_code = JitRunner::compile(M.m, e_lp, pol, tag + "_lp");
          expect_true(tag + " jit lp compiled",
                      jit_lp_code && jit_lp_code->compiled());
          r_jit = std::make_unique<InterpRunner>(M.m, M.ad, M.lp, M.wa);
          r_jit->set_jit(jit_code);
          r_jit->set_values_jit(jit_lp_code);
        }
        for (size_t pi = 0; pi < pts.size(); ++pi) {
          const auto& pt = pts[pi];
          const std::string ptag = tag + " pt" + std::to_string(pi);
          const VmExpect exp = oracle(pt);
          // 1. forward_double
          double lp_d_vm = 0.0;
          std::string err_d_vm, pr_d_vm;
          int cls_d_vm = 0;
          r_vm.set_print_sink(&pr_d_vm);
          try {
            lp_d_vm = r_vm.forward_double(pt.data());
          } catch (const FatalError& e) {
            cls_d_vm = 2;
            err_d_vm = e.what();
          } catch (const std::domain_error& e) {
            cls_d_vm = 1;
            err_d_vm = e.what();
          } catch (const std::out_of_range& e) {
            cls_d_vm = 3;
            err_d_vm = e.what();
          }
          r_vm.set_print_sink(nullptr);
          expect_eq(ptag + " fwd_double cls", (int64_t)cls_d_vm,
                    (int64_t)exp.cls);
          if (exp.print_prefix.empty()) {
            expect_true(ptag + " fwd_double print empty", pr_d_vm.empty());
          } else {
            expect_true(ptag + " fwd_double print prefix",
                        pr_d_vm.rfind(exp.print_prefix, 0) == 0);
          }
          if (exp.cls != 0) {
            expect_true(ptag + " fwd_double msg",
                        err_d_vm.find(exp.err_substr) != std::string::npos);
          } else {
            check_val(ptag + " fwd_double lp", lp_d_vm, exp.lp, exp.check_bits,
                      exp.tol);
          }

          // 2. gradient (joint FwdBwd or Fwd + Bwd)
          double lp_vm = 0.0;
          std::vector<double> g_vm(pt.size(), 0.0);
          std::string err_vm, pr_vm;
          int cls_vm = 0;
          r_vm.set_print_sink(&pr_vm);
          try {
            lp_vm = r_vm.gradient(pt.data(), 1.0, g_vm.data());
          } catch (const FatalError& e) {
            cls_vm = 2;
            err_vm = e.what();
          } catch (const std::domain_error& e) {
            cls_vm = 1;
            err_vm = e.what();
          } catch (const std::out_of_range& e) {
            cls_vm = 3;
            err_vm = e.what();
          }
          r_vm.set_print_sink(nullptr);
          expect_eq(ptag + " grad cls", (int64_t)cls_vm, (int64_t)exp.cls);
          expect_true(ptag + " grad print matches fwd_double",
                      pr_vm == pr_d_vm);
          if (exp.cls != 0) {
            expect_true(ptag + " grad msg",
                        err_vm.find(exp.err_substr) != std::string::npos);
          } else {
            check_val(ptag + " grad lp", lp_vm, exp.lp, exp.check_bits,
                      exp.tol);
            if (!exp.grad.empty()) {
              for (size_t k = 0; k < exp.grad.size(); ++k) {
                check_val(ptag + " grad[" + std::to_string(k) + "]", g_vm[k],
                          exp.grad[k], exp.check_bits, exp.tol);
              }
            }
          }
          // 3. The JIT when available (both forward_double and gradient).
          if (r_jit) {
            double lp_dj = 0.0;
            std::string err_dj, pr_dj;
            int cls_dj = 0;
            r_jit->set_print_sink(&pr_dj);
            try {
              lp_dj = r_jit->forward_double(pt.data());
            } catch (const FatalError& e) {
              cls_dj = 2;
              err_dj = e.what();
            } catch (const std::domain_error& e) {
              cls_dj = 1;
              err_dj = e.what();
            } catch (const std::out_of_range& e) {
              cls_dj = 3;
              err_dj = e.what();
            }
            r_jit->set_print_sink(nullptr);
            expect_eq(ptag + " jit fwd_double cls", (int64_t)cls_d_vm,
                      (int64_t)cls_dj);
            expect_true(ptag + " jit fwd_double print", pr_d_vm == pr_dj);
            if (cls_d_vm != 0) {
              expect_true(ptag + " jit fwd_double msg", err_d_vm == err_dj);
            } else {
              expect_true(ptag + " jit fwd_double lp bits",
                          same_bits(lp_d_vm, lp_dj));
            }

            double lp_j = 0.0;
            std::vector<double> g_j(pt.size(), 0.0);
            std::string err_j, pr_j;
            int cls_j = 0;
            r_jit->set_print_sink(&pr_j);
            try {
              lp_j = r_jit->gradient(pt.data(), 1.0, g_j.data());
            } catch (const FatalError& e) {
              cls_j = 2;
              err_j = e.what();
            } catch (const std::domain_error& e) {
              cls_j = 1;
              err_j = e.what();
            } catch (const std::out_of_range& e) {
              cls_j = 3;
              err_j = e.what();
            }
            r_jit->set_print_sink(nullptr);
            expect_eq(ptag + " jit grad cls", (int64_t)cls_vm, (int64_t)cls_j);
            expect_true(ptag + " jit print sink", pr_vm == pr_j);
            if (cls_vm != 0) {
              expect_true(ptag + " jit grad msg", err_vm == err_j);
            } else {
              expect_true(ptag + " jit grad lp bits", same_bits(lp_vm, lp_j));
              for (size_t k = 0; k < pt.size(); ++k) {
                expect_true(ptag + " jit g[" + std::to_string(k) + "] bits",
                            same_bits(g_vm[k], g_j[k]));
              }
            }
          }
        }
        if (r_jit && !pts.empty()) {
          expect_true(tag + " jit ran gradient without fallback",
                      jit_code->jit_runs() > 0 && jit_code->interp_runs() == 0);
          expect_true(
              tag + " jit ran values without fallback",
              jit_lp_code->jit_runs() > 0 && jit_lp_code->interp_runs() == 0);
        }
      };

  // Case 1: Scalar & vector ops, signed zero, NaN, -inf, FMA, Select, Cmp,
  // Print, Reject, FatalError (both split Fwd/Bwd and joint FwdBwd).
  for (bool joint : {false, true}) {
    AdOptions opt;
    opt.joint = joint;
    auto M = make(
        [](Builder& b) {
          ValueId a = b.param(Type::scalar());
          ValueId c = b.param(Type::scalar());
          ValueId d = b.param(Type::scalar());
          b.print("vals=", {a, c});
          // Reject if d < -100, FatalError if d > 100
          ValueId neg100 = b.constant(-100.0);
          ValueId pos100 = b.constant(100.0);
          ValueId is_rej = b.cmp(CmpOp::Lt, d, neg100);
          b.if_else(
              is_rej,
              [&]() -> std::vector<ValueId> {
                b.reject("vm_reject_test:", {d});
                return {};
              },
              [&]() -> std::vector<ValueId> { return {}; });
          ValueId is_fat = b.cmp(CmpOp::Gt, d, pos100);
          b.if_else(
              is_fat,
              [&]() -> std::vector<ValueId> {
                b.fatal_error("vm_fatal_test:", {d});
                return {};
              },
              [&]() -> std::vector<ValueId> { return {}; });
          ValueId neg_a = b.unary(UnaryOp::Neg, a);
          ValueId sq_a = b.unary(UnaryOp::Square, a);
          ValueId e_c = b.unary(UnaryOp::Exp, c);
          ValueId lg = b.unary(UnaryOp::Log1pExp, d);
          ValueId il = b.unary(UnaryOp::InvLogit, c);
          ValueId f1 = b.fma(a, c, d);
          ValueId cond = b.cmp(CmpOp::Ge, a, c);
          ValueId sel = b.select(cond, f1, b.binary(BinaryOp::Sub, neg_a, e_c));
          ValueId mix = b.binary(
              BinaryOp::Add, sel,
              b.binary(BinaryOp::Mul, sq_a, b.binary(BinaryOp::Add, lg, il)));
          b.target_add(mix);
        },
        opt);
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    compare_model(
        joint ? "vm_scalar_joint" : "vm_scalar_split", *M,
        {
            {0.0, -0.0, 0.5},
            {-0.0, 0.0, -0.0},
            {1.25, -0.75, 2.0},
            {-2.5, 0.5, -1.0},
            {nan, 1.0, 0.5},
            {-inf, 1.0, 0.5},
            {1.0, 2.0, -150.0},  // Reject
            {1.0, 2.0, 150.0},   // FatalError
        },
        [](const std::vector<double>& pt) -> VmExpect {
          const double a = pt[0], c = pt[1], d = pt[2];
          VmExpect ex;
          ex.print_prefix = "vals=";
          if (d < -100.0) {
            ex.cls = 1;
            ex.err_substr = "vm_reject_test:";
            return ex;
          }
          if (d > 100.0) {
            ex.cls = 2;
            ex.err_substr = "vm_fatal_test:";
            return ex;
          }
          const double sq_a = a * a, e_c = std::exp(c);
          const double lg = std::log1p(std::exp(d));
          const double il = 1.0 / (1.0 + std::exp(-c));
          const double f1 = std::fma(a, c, d);
          const double sel = (a >= c) ? f1 : (-a - e_c);
          ex.lp = sel + sq_a * (lg + il);
          if (std::isfinite(a) && std::isfinite(c) && std::isfinite(d)) {
            const double dlg = 1.0 / (1.0 + std::exp(-d));
            const double dil = il * (1.0 - il);
            const double dsel_da = (a >= c) ? c : -1.0;
            const double dsel_dc = (a >= c) ? a : -e_c;
            const double dsel_dd = (a >= c) ? 1.0 : 0.0;
            ex.grad = {dsel_da + 2.0 * a * (lg + il), dsel_dc + sq_a * dil,
                       dsel_dd + sq_a * dlg};
          }
          return ex;
        });
  }

  // Case 2: Control flow: For (0-trip, small, parallel swap, nested, ForBlock
  // with compensated fold), While (0-trip & multi-trip), and Vector FMA.
  for (bool joint : {false, true}) {
    AdOptions opt;
    opt.joint = joint;
    auto M = make(
        [](Builder& b) {
          ValueId x = b.param(Type::scalar());
          ValueId y = b.param(Type::scalar());
          ValueId v = b.param(Type::vec(80));
          // Parallel swap loop: (u, w) = (w + x, u * y)
          ValueId lo = b.constant_i32(0);
          ValueId hi = b.constant_i32(4);
          auto sw = b.for_loop(
              lo, hi, {x, y},
              [&](ValueId,
                  const std::vector<ValueId>& args) -> std::vector<ValueId> {
                ValueId nu = b.binary(BinaryOp::Add, args[1], x);
                ValueId nw = b.binary(BinaryOp::Mul, args[0], y);
                return {nu, nw};
              });
          b.target_add(b.binary(BinaryOp::Add, sw[0], sw[1]));
          // While loop with variable trips
          ValueId zero = b.constant_i32(0);
          ValueId one = b.constant_i32(1);
          ValueId lim = b.constant_i32(3);
          auto wh = b.while_loop(
              {zero, x},
              [&](const std::vector<ValueId>& args)
                  -> std::pair<ValueId, std::vector<ValueId>> {
                ValueId cond = b.cmp(CmpOp::Lt, args[0], lim);
                return {cond, {args[0], args[1]}};
              },
              [&](const std::vector<ValueId>& args) -> std::vector<ValueId> {
                ValueId ni = b.binary(BinaryOp::IAdd, args[0], one);
                ValueId na = b.binary(BinaryOp::Mul, args[1], y);
                return {ni, na};
              });
          b.target_add(wh[1]);
          // Vector FMA (triggers AdjFmaFold on compensated reverse!)
          ValueId fma_v = b.fma(x, v, y);
          b.target_add(fma_v);
          // Block loop (>= kMinBlockTrips)
          ValueId bhi = b.constant_i32(79);
          b.for_loop(lo, bhi, {},
                     [&](ValueId iv,
                         const std::vector<ValueId>&) -> std::vector<ValueId> {
                       ValueId vi = b.extract(v, {iv});
                       ValueId t = b.binary(BinaryOp::Mul, vi, x);
                       b.target_add(t);
                       return {};
                     });
        },
        opt);
    std::vector<double> p1(82, 0.25);
    p1[0] = 1.5;
    p1[1] = -0.75;
    for (size_t k = 2; k < 82; ++k) p1[k] = 0.05 * (double)k - 2.0;
    std::vector<double> p2(82, -0.0);
    p2[0] = -0.0;
    p2[1] = 0.0;
    compare_model(joint ? "vm_ctrl_joint" : "vm_ctrl_split", *M, {p1, p2},
                  [](const std::vector<double>& pt) -> VmExpect {
                    const double x = pt[0], y = pt[1];
                    double u = x, w = y;
                    double du_dx = 1.0, du_dy = 0.0, dw_dx = 0.0, dw_dy = 1.0;
                    for (int k = 0; k < 5; ++k) {
                      const double nu = w + x;
                      const double dnu_dx = dw_dx + 1.0, dnu_dy = dw_dy;
                      const double nw = u * y;
                      const double dnw_dx = du_dx * y;
                      const double dnw_dy = du_dy * y + u;
                      u = nu;
                      w = nw;
                      du_dx = dnu_dx;
                      du_dy = dnu_dy;
                      dw_dx = dnw_dx;
                      dw_dy = dnw_dy;
                    }
                    double lp = u + w;
                    std::vector<double> g(pt.size(), 0.0);
                    g[0] = du_dx + dw_dx;
                    g[1] = du_dy + dw_dy;
                    double a = x;
                    for (int k = 0; k < 3; ++k) a *= y;
                    lp += a;
                    g[0] += y * y * y;
                    g[1] += 3.0 * x * y * y;
                    for (size_t k = 0; k < 80; ++k) {
                      const double vk = pt[2 + k];
                      lp += std::fma(x, vk, y);
                      g[0] += vk;
                      g[1] += 1.0;
                      g[2 + k] += x;
                    }
                    for (size_t k = 0; k < 80; ++k) {
                      const double vk = pt[2 + k];
                      lp += vk * x;
                      g[0] += vk;
                      g[2 + k] += x;
                    }
                    return VmExpect{0, "", "", lp, std::move(g), false, 1e-11};
                  });
  }

  // Case 3: Multi-sweep callback_jacobian parity.
  {
    AdOptions opt;
    opt.multi_sweep = true;
    auto M = make(
        [](Builder& b) {
          ValueId x = b.param(Type::vec(3));
          ValueId y0 = b.unary(UnaryOp::Exp, b.extract(x, {b.constant_i32(0)}));
          ValueId y1 =
              b.binary(BinaryOp::Mul, b.extract(x, {b.constant_i32(1)}),
                       b.extract(x, {b.constant_i32(2)}));
          b.set_results({y0, y1});
        },
        opt, FunctionRole::Callback);
    InterpRunner r_vm(M->m, M->ad, M->lp);
    std::vector<double> in = {0.5, -1.25, 2.0};
    double res_vm[2] = {};
    double jac_vm[6] = {};
    const double* in_ptrs[1] = {in.data()};
    double* cols_vm[1] = {jac_vm};
    int64_t strides[1] = {3};
    JacobianIo io_vm{in_ptrs, res_vm, cols_vm, strides};
    r_vm.callback_jacobian(io_vm);
    // Analytical ground truth: y0 = exp(x0), y1 = x1 * x2 at (0.5, -1.25, 2.0).
    expect_true("vm_jac res[0] exact", same_bits(res_vm[0], std::exp(0.5)));
    expect_true("vm_jac res[1] exact", same_bits(res_vm[1], -2.5));
    const double exp_jac[6] = {std::exp(0.5), 0.0, 0.0, 0.0, 2.0, -1.25};
    for (int k = 0; k < 6; ++k)
      expect_true("vm_jac J_exact[" + std::to_string(k) + "]",
                  same_bits(jac_vm[k], exp_jac[k]));
  }

  // Case 4: Coalesced vector Add/Sub alias (verifying coalescer produced an
  // overlapping output/input slot and VM matches ref bit-for-bit).
  {
    auto M = make([](Builder& b) {
      ValueId a = b.param(Type::vec(8));
      ValueId c = b.param(Type::vec(8));
      ValueId s = b.binary(BinaryOp::Add, a, c);
      ValueId d = b.binary(BinaryOp::Sub, s, c);
      ValueId u = b.binary(BinaryOp::Add, d, a);
      b.target_add(u);
    });
    bool saw_overlap = false;
    for (uint32_t oi = 0; oi < M->m.num_ops(); ++oi) {
      const ir::Op op = M->m.op(OpId{oi});
      if (op.kind != OpKind::Binary || (op.sub != (uint16_t)BinaryOp::Add &&
                                        op.sub != (uint16_t)BinaryOp::Sub))
        continue;
      const ValueId y = M->m.out(op), x0 = M->m.in(op, 0), x1 = M->m.in(op, 1);
      if (M->m.type(y).size() > 1 &&
          (M->m.val_offset[y.v] == M->m.val_offset[x0.v] ||
           M->m.val_offset[y.v] == M->m.val_offset[x1.v]))
        saw_overlap = true;
    }
    expect_true("vm_coalesced_vec saw overlapping Add/Sub slot", saw_overlap);
    std::vector<double> pt(16);
    for (size_t k = 0; k < 16; ++k) pt[k] = 0.25 * (double)k - 1.75;
    compare_model("vm_coalesced_vec", *M, {pt},
                  [](const std::vector<double>& p) -> VmExpect {
                    double lp = 0.0;
                    std::vector<double> g(16, 0.0);
                    for (size_t k = 0; k < 8; ++k) {
                      const double s = p[k] + p[8 + k];
                      const double d = s - p[8 + k];
                      lp += d + p[k];
                      g[k] = 2.0;
                    }
                    return VmExpect{0, "", "", lp, std::move(g), false, 1e-12};
                  });
  }

  // Case 5: 9-nested-loop reject-then-retry with different bounds on the same
  // InterpRunner (verifies loop_overflow is cleared after throwing inside >= 9
  // nested loops).
  {
    auto M = make([](Builder& b) {
      ValueId x = b.param(Type::scalar());
      ValueId bound_v = b.param(Type::scalar());
      ValueId bound = b.cast(CastOp::ToI32, bound_v);
      ValueId lo = b.constant_i32(1);
      std::function<void(int)> nest = [&](int depth) {
        if (depth == 9) {
          ValueId neg = b.cmp(CmpOp::Lt, x, b.constant(0.0));
          b.if_else(
              neg,
              [&]() -> std::vector<ValueId> {
                b.reject("vm_nest9_reject", {x});
                return {};
              },
              [&]() -> std::vector<ValueId> { return {}; });
          b.target_add(b.unary(UnaryOp::Square, x));
          return;
        }
        b.for_loop(
            lo, bound, {},
            [&](ValueId, const std::vector<ValueId>&) -> std::vector<ValueId> {
              nest(depth + 1);
              return {};
            });
      };
      nest(0);
    });
    // First reject inside 9th nested loop (bound=1, x=-1), then succeed with
    // bound=2 (2^9=512 inner iterations), then 0-trip bound=0, on the same
    // runner!
    compare_model("vm_nest9_reject_retry", *M,
                  {{-1.0, 1.0}, {0.5, 2.0}, {1.25, 0.0}, {0.75, 1.0}},
                  [](const std::vector<double>& p) -> VmExpect {
                    const double x = p[0];
                    const int64_t bound = (int64_t)p[1];
                    if (bound > 0 && x < 0.0)
                      return VmExpect{1, "vm_nest9_reject"};
                    const double reps = bound > 0 ? std::pow(bound, 9) : 0.0;
                    return VmExpect{
                        0,     "",   "", reps * x * x, {reps * 2.0 * x, 0.0},
                        false, 1e-12};
                  });
  }

  // Case 6: set_data(nullptr) throws "StanLIR: no data bound" identically in
  // VM and reference walker, both on a fresh runner and after a successful run
  // with module data.
  {
    auto M = std::make_unique<Model>();
    M->m.data_pool = {1.5, -2.5, 3.0};
    Builder b(M->m);
    M->lp = b.begin_function(FunctionRole::LogProb);
    ValueId x = b.param(Type::scalar());
    ValueId d = b.data(Type::vec(3), 0);
    b.target_add(b.binary(BinaryOp::Mul, x, d));
    M->ad = build_reverse_ad(M->m, M->lp);
    lower_to_core(M->m);

    auto run_null_check = [&](const std::string& tag, bool prime_first) {
      InterpRunner r_vm(M->m, M->ad, M->lp);
      double pt = 2.0, g_vm = 0.0;
      if (prime_first) {
        (void)r_vm.gradient(&pt, 1.0, &g_vm);
      }
      r_vm.set_data(nullptr);
      std::string e_vm;
      try {
        (void)r_vm.gradient(&pt, 1.0, &g_vm);
      } catch (const std::logic_error& e) {
        e_vm = e.what();
      }
      expect_true(tag + " vm threw no data bound",
                  e_vm.find("no data bound") != std::string::npos);
    };
    run_null_check("vm_null_data_fresh", false);
    run_null_check("vm_null_data_after_prime", true);
  }

  // Case 7: kForBlock loop (asserting kForBlock), >= 256-term compensated FMA
  // fold (asserting kCompensated on AdjAccum.TernaryRule), CheckIndex failure,
  // and reuse after taped rejection.
  {
    auto M = std::make_unique<Model>();
    Builder b(M->m);
    M->lp = b.begin_function(FunctionRole::LogProb);
    ValueId x = b.param(Type::scalar());
    ValueId y = b.param(Type::scalar());
    ValueId idx_v = b.param(Type::scalar());
    ValueId v = b.param(Type::vec(260));
    ValueId idx_i = b.cast(CastOp::ToI32, idx_v);
    ValueId checked = b.check_index(idx_i, 260, "vm_idx");
    ValueId picked =
        b.extract(v, {b.binary(BinaryOp::ISub, checked, b.constant_i32(1))});
    b.target_add(b.binary(BinaryOp::Mul, picked, x));
    // >= 256-term FMA triggers kCompensated AdjAccum.TernaryRule!
    ValueId fma_v = b.fma(x, v, y);
    b.target_add(fma_v);
    // Block loop with >= kMinBlockTrips (If inside keeps it as a kForBlock loop
    // instead of whole-vectorizing, and pushes branch bits to the tape).
    ValueId lo = b.constant_i32(0);
    ValueId hi = b.constant_i32(259);
    ValueId z0 = b.constant(0.0);
    b.for_loop(
        lo, hi, {},
        [&](ValueId iv, const std::vector<ValueId>&) -> std::vector<ValueId> {
          ValueId vi = b.extract(v, {iv});
          ValueId pos = b.cmp(CmpOp::Gt, vi, z0);
          auto term = b.if_else(
              pos,
              [&]() -> std::vector<ValueId> {
                return {b.unary(UnaryOp::Exp, b.binary(BinaryOp::Mul, vi, x))};
              },
              [&]() -> std::vector<ValueId> {
                return {b.binary(BinaryOp::Mul, vi, y)};
              });
          b.target_add(term[0]);
          return {};
        });
    // Reject AFTER the taped block loop when x < -10 to test reuse after a
    // taped rejection.
    b.if_else(
        b.cmp(CmpOp::Lt, x, b.constant(-10.0)),
        [&]() -> std::vector<ValueId> {
          b.reject("vm_after_tape_reject", {x});
          return {};
        },
        [&]() -> std::vector<ValueId> { return {}; });
    PassOptions po;
    po.vectorize_for_interp = true;
    run_stanlir_passes(M->m, M->lp, po);
    M->ad = build_reverse_ad(M->m, M->lp);
    lower_to_core(M->m);

    bool saw_for_block = false, saw_comp_fma = false;
    for (uint32_t oi = 0; oi < M->m.num_ops(); ++oi) {
      const ir::Op op = M->m.op(OpId{oi});
      if (op.kind == OpKind::For && (op.law & kForBlock)) saw_for_block = true;
      if (op.kind == OpKind::AdjAccum &&
          op.sub == (uint16_t)AdjMode::TernaryRule && (op.flags & kCompensated))
        saw_comp_fma = true;
    }
    expect_true("vm_block_comp saw kForBlock", saw_for_block);
    expect_true("vm_block_comp saw kCompensated TernaryRule", saw_comp_fma);

    std::vector<double> ok1(263, 0.01);
    ok1[0] = 0.25;
    ok1[1] = -0.5;
    ok1[2] = 5.0;  // valid 1-based index
    std::vector<double> bad_idx = ok1;
    bad_idx[2] = 300.0;  // CheckIndex out-of-range failure
    std::vector<double> bad_after_tape = ok1;
    bad_after_tape[0] = -20.0;  // Reject after taped block loop
    std::vector<double> ok2 = ok1;
    ok2[0] = -0.15;
    ok2[2] = 10.0;
    compare_model("vm_block_comp_checkidx", *M,
                  {ok1, bad_idx, bad_after_tape, ok2},
                  [](const std::vector<double>& p) -> VmExpect {
                    const double x = p[0], y = p[1];
                    const int64_t idx = (int64_t)p[2];
                    if (idx < 1 || idx > 260) return VmExpect{3, "vm_idx"};
                    if (x < -10.0) return VmExpect{1, "vm_after_tape_reject"};
                    std::vector<double> g(p.size(), 0.0);
                    double lp = p[3 + (size_t)(idx - 1)] * x;
                    g[0] += p[3 + (size_t)(idx - 1)];
                    g[3 + (size_t)(idx - 1)] += x;
                    for (size_t k = 0; k < 260; ++k) {
                      const double vk = p[3 + k];
                      lp += std::fma(x, vk, y);
                      g[0] += vk;
                      g[1] += 1.0;
                      g[3 + k] += x;
                    }
                    for (size_t k = 0; k < 260; ++k) {
                      const double vk = p[3 + k];
                      if (vk > 0.0) {
                        const double e = std::exp(vk * x);
                        lp += e;
                        g[0] += vk * e;
                        g[3 + k] += x * e;
                      } else {
                        lp += vk * y;
                        g[1] += vk;
                        g[3 + k] += y;
                      }
                    }
                    return VmExpect{0, "", "", lp, std::move(g), false, 1e-11};
                  });
  }

  // Case 8: True parallel-swap carried loop directly yielding (w, u) in
  // reverse order (exercises VmOp::AssignParallel).
  {
    auto M = make([](Builder& b) {
      ValueId u0 = b.param(Type::scalar());
      ValueId w0 = b.param(Type::scalar());
      ValueId lo = b.constant_i32(0);
      ValueId hi = b.constant_i32(2);  // 3 swaps -> (w0, u0)
      auto sw = b.for_loop(
          lo, hi, {u0, w0},
          [&](ValueId, const std::vector<ValueId>& args)
              -> std::vector<ValueId> { return {args[1], args[0]}; });
      ValueId c3 = b.constant(3.0);
      b.target_add(
          b.binary(BinaryOp::Add, b.binary(BinaryOp::Mul, sw[0], c3), sw[1]));
    });
    compare_model("vm_direct_parallel_swap", *M, {{1.5, -2.25}, {0.0, -0.0}},
                  [](const std::vector<double>& p) -> VmExpect {
                    return VmExpect{0,          "",    "",   3.0 * p[1] + p[0],
                                    {1.0, 3.0}, false, 1e-12};
                  });
    // Analytical ground truth: 3 swaps of (u0, w0) -> (w0, u0), lp = 3*w0 + u0.
    InterpRunner r_sw(M->m, M->ad, M->lp);
    const double pt_sw[2] = {1.5, -2.25};
    double g_sw[2] = {};
    const double lp_sw = r_sw.gradient(pt_sw, 1.0, g_sw);
    expect_true("vm_direct_parallel_swap lp exact",
                same_bits(lp_sw, 3.0 * (-2.25) + 1.5));
    expect_true("vm_direct_parallel_swap g[0] exact", same_bits(g_sw[0], 1.0));
    expect_true("vm_direct_parallel_swap g[1] exact", same_bits(g_sw[1], 3.0));
  }

  // Case 9: Partial-overlap vector Add (output overlaps input at shifted
  // offset) + multi-output TapePopF64 / TapeReadF64 underflow atomicity (tape
  // cursor and output slots remain unmutated on failure).
  {
    // 9a. Partial-overlap vector Add: y at [1..4) overlaps a at [0..3) and
    // scalar b at [2] (tests alias-safe element-by-element execution).
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    ValueId a = b.param(Type::vec(3));
    ValueId s = b.param(Type::scalar());
    ValueId y = b.binary(BinaryOp::Add, a, s);
    b.target_add(y);
    // Assign explicit partial-overlap layout: a=[0..3), s=[2], y=[1..4).
    m.val_offset.resize(m.types.size(), 0);
    m.storage_of.resize(m.types.size());
    for (uint32_t i = 0; i < (uint32_t)m.types.size(); ++i) m.storage_of[i] = i;
    m.val_offset[a.v] = 0;
    m.val_offset[s.v] = 2;
    m.val_offset[y.v] = 1;
    m.n_vals = 4;
    AdResult ad;
    ad.fwd_fn = fn;
    // Deliberately overlapping Core storage layout to test alias-safe Add.
    std::unique_ptr<InterpRunner> r_vm_ptr;
    {
      ScopedVerifyIrSuppress suppress_verify;
      r_vm_ptr = std::make_unique<InterpRunner>(m, ad, fn);
    }
    InterpRunner& r_vm = *r_vm_ptr;
    const double pt[4] = {1.0, 2.0, 3.0, 5.0};
    const double lp_vm = r_vm.forward_double(pt);
    expect_true("vm_partial_overlap lp exact", same_bits(lp_vm, 39.0));
    const double expected_vals[4] = {1.0, 6.0, 11.0, 22.0};
    for (int k = 0; k < 4; ++k) {
      expect_true("vm_partial_overlap exact[" + std::to_string(k) + "]",
                  same_bits(r_vm.frame().vals[k], expected_vals[k]));
    }

    // 9b. Multi-output TapePopF64 and TapeReadF64 underflow atomicity:
    // 2 outputs (vec(2) + scalar = 3 elems total) with only 1 elem on tape.
    for (bool is_read : {false, true}) {
      Module tm;
      Builder tb(tm);
      const uint32_t tfn = tb.begin_function(FunctionRole::Bwd);
      ValueId o0 = tb.new_value(Type::vec(2));
      ValueId o1 = tb.new_value(Type::scalar());
      tb.emit(is_read ? OpKind::TapeReadF64 : OpKind::TapePopF64, 0, {},
              {o0, o1});
      layout_values(tm);
      AdResult tad;
      tad.fwd_fn = tfn;
      tad.bwd_fn = tfn;
      InterpRunner t_vm(tm, tad, tfn);
      const auto run_underflow = [&](InterpRunner& r, const std::string& tag) {
        const double sentinel = -123.5;
        for (int64_t k = 0; k < tm.n_vals; ++k) r.frame().vals[k] = sentinel;
        r.frame().tape.reset();
        const double one = 42.0;
        r.frame().tape.push_f64(&one, 1);
        r.frame().tape.rewind_cursors();
        r.frame().reverse_ready = true;
        std::string err;
        try {
          double g = 0.0;
          r.backward(&g);
        } catch (const std::logic_error& e) {
          err = e.what();
        }
        expect_true(tag + " threw underflow",
                    err.find("f64 tape underflow") != std::string::npos);
        expect_eq(tag + " f64_top unchanged", r.frame().tape.f64_top,
                  (int64_t)1);
        expect_eq(tag + " f64_cursor unchanged", r.frame().tape.f64_cursor,
                  (int64_t)1);
        for (int64_t k = 0; k < tm.n_vals; ++k)
          expect_true(tag + " out[" + std::to_string(k) + "] unmutated",
                      same_bits(r.frame().vals[k], sentinel));
        return err;
      };
      const std::string tag =
          is_read ? "vm_tape_read_underflow" : "vm_tape_pop_underflow";
      (void)run_underflow(t_vm, tag + "_vm");
    }
  }

  // Case 10: interpret() and interpret_op() with frame.pool == nullptr must
  // read constants from Module::pool without dereferencing null.
  {
    Module cm;
    Builder cb(cm);
    const uint32_t cfn = cb.begin_function(FunctionRole::LogProb);
    ValueId c = cb.constant(3.25);
    cb.target_add(c);
    layout_values(cm);
    std::vector<double> vals((size_t)cm.n_vals, 0.0);
    IrFrame f;
    f.vals = vals.data();
    f.n_vals = (int64_t)vals.size();
    f.pool = nullptr;
    expect_eq("interpret null pool rc", (int64_t)interpret(cm, cfn, f),
              (int64_t)0);
    expect_true("interpret null pool lp", same_bits(f.lp, 3.25));

    std::fill(vals.begin(), vals.end(), 0.0);
    f.lp = 0.0;
    const OpId const_oi = cm.region(cm.functions[cfn].body).ops[0];
    expect_eq("interpret_op null pool rc",
              (int64_t)interpret_op(cm, cfn, f, const_oi), (int64_t)0);
    expect_true("interpret_op null pool val",
                same_bits(vals[(size_t)cm.val_offset[c.v]], 3.25));
  }

  // Case 11: an If whose then-arm has lost its Yield (after more than 8
  // instructions, so the code has spilled). The VM compiles the arm with
  // an instruction that throws where the yield's copies would go: taking
  // the valid else arm gives its value, and taking the then-arm throws.
  for (const bool take_then : {false, true}) {
    Module rm;
    Builder rb(rm);
    const uint32_t rfn = rb.begin_function(FunctionRole::LogProb);
    ValueId cond = rb.param(Type::scalar());
    ValueId one = rb.param(Type::scalar());
    auto res = rb.if_else(
        cond,
        [&]() -> std::vector<ValueId> {
          ValueId cur = one;
          for (int k = 0; k < 10; ++k) cur = rb.binary(BinaryOp::Add, cur, one);
          return {cur};
        },
        [&]() -> std::vector<ValueId> { return {one}; });
    const OpId if_oi = rm.region(rm.functions[rfn].body).ops[0];
    rm.region(rm.op(if_oi).region_id(0)).ops.pop_back();
    layout_values(rm);
    std::vector<double> vals((size_t)rm.n_vals, -99.0);
    vals[(size_t)rm.val_offset[cond.v]] = take_then ? 1.0 : 0.0;
    vals[(size_t)rm.val_offset[one.v]] = 1.0;
    IrFrame f;
    f.vals = vals.data();
    f.n_vals = (int64_t)vals.size();
    f.pool = rm.pool.data();
    const int32_t rc = interpret(rm, rfn, f);
    if (!take_then) {
      expect_eq("if_lost_yield else rc == 0", (int64_t)rc, (int64_t)0);
      expect_true("if_lost_yield else out == 1.0",
                  same_bits(vals[(size_t)rm.val_offset[res[0].v]], 1.0));
      continue;
    }
    expect_eq("if_lost_yield then rc == 1", (int64_t)rc, (int64_t)1);
    bool arity = false;
    try {
      if (f.exception) std::rethrow_exception(f.exception);
    } catch (const std::logic_error& e) {
      arity = std::string(e.what()) == "StanLIR: yield arity mismatch";
    }
    expect_true("if_lost_yield then throws yield arity mismatch", arity);
  }

  // Case 11b: the VM holds value and adjoint offsets in 32 bits, so a module
  // with more values than that is refused before it runs.
  {
    Module bm;
    Builder bb(bm);
    const uint32_t bfn = bb.begin_function(FunctionRole::LogProb);
    bb.target_add(bb.param(Type::scalar()));
    layout_values(bm);
    std::vector<double> vals((size_t)bm.n_vals, 0.0);
    bm.n_vals = (int64_t)kNone + 1;
    IrFrame f;
    f.vals = vals.data();
    f.n_vals = (int64_t)vals.size();
    f.pool = bm.pool.data();
    expect_eq("frame_too_large rc == 1", (int64_t)interpret(bm, bfn, f),
              (int64_t)1);
    bool refused = false;
    try {
      if (f.exception) std::rethrow_exception(f.exception);
    } catch (const std::length_error&) {
      refused = true;
    }
    expect_true("frame_too_large throws length_error", refused);
  }

  // Case 12: Block-eligible kForChunkReduce loops use the 64-lane canonical
  // chunk-reduction tree, giving 1.0 for [1e16, 1, -1e16, 0, ...] instead of
  // 0.0.
  {
    Module cm;
    Builder cb(cm);
    const uint32_t cfn = cb.begin_function(FunctionRole::LogProb);
    ValueId arr = cb.param(Type::vec(64));
    cb.for_loop(cb.constant_i32(0), cb.constant_i32(63), {},
                [&](ValueId iv, const std::vector<ValueId>&) {
                  cb.target_add(cb.extract(arr, {iv}));
                  return std::vector<ValueId>{};
                });
    const OpId for_oi = cm.region(cm.functions[cfn].body).ops.back();
    cm.set_op_law(for_oi, cm.op(for_oi).law | kForBlock | kForChunkReduce);
    layout_values(cm);
    expect_true("chunk_reduce_64 is block-planner eligible",
                plan_block_loop(cm, cm.functions[cfn],
                                cm.op(for_oi).first_region, nullptr));
    AdResult ad;
    ad.fwd_fn = cfn;
    InterpRunner r(cm, ad, cfn);
    std::vector<double> pt(64, 0.0);
    pt[0] = 1e16;
    pt[1] = 1.0;
    pt[2] = -1e16;
    const double lp = r.forward_double(pt.data());
    expect_true("chunk_reduce_64 lp == 1.0", same_bits(lp, 1.0));

    // 12a. Compensated kForChunkReduce: incoming 1e16 + 64-trip chunk summing
    // to 1.0 + tail -1e16 == 1.0 (requires try_combine_chunk_comp).
    {
      Module cc;
      Builder b(cc);
      const uint32_t fn = b.begin_function(FunctionRole::LogProb);
      ValueId arr = b.param(Type::vec(65));
      ValueId init = b.param(Type::scalar());
      b.target_add(init);
      const OpId init_ta = cc.region(cc.functions[fn].body).ops.back();
      cc.or_op_flags(init_ta, kCompensated);
      b.for_loop(b.constant_i32(0), b.constant_i32(64), {},
                 [&](ValueId iv, const std::vector<ValueId>&) {
                   b.target_add(b.extract(arr, {iv}));
                   return std::vector<ValueId>{};
                 });
      const OpId fi = cc.region(cc.functions[fn].body).ops.back();
      cc.set_op_law(fi, cc.op(fi).law | kForBlock | kForChunkReduce);
      for (OpId boi : cc.region(cc.op(fi), 0).ops)
        if (cc.op(boi).kind == OpKind::TargetAdd)
          cc.or_op_flags(boi, kCompensated);
      layout_values(cc);
      expect_true("chunk_reduce_64_comp is block-planner eligible",
                  plan_block_loop(cc, cc.functions[fn], cc.op(fi).first_region,
                                  nullptr));
      AdResult cad;
      cad.fwd_fn = fn;
      InterpRunner cr(cc, cad, fn);
      std::vector<double> cpt(66, 0.0);
      cpt[1] = 1.0;     // in 64-trip chunk
      cpt[64] = -1e16;  // in 1-trip tail
      cpt[65] = 1e16;   // incoming init
      expect_true("chunk_reduce_64_comp lp == 1.0",
                  same_bits(cr.forward_double(cpt.data()), 1.0));
    }

    // 12b. Two plain TargetAdd sites in one chunk:
    // site 0 has [1e16, 0, -1e16, 0, ...] -> chunk sum 0.0;
    // site 1 has [1.0, 0, 0, 0, ...] -> chunk sum 1.0;
    // combined == 1.0.
    {
      Module cc;
      Builder b(cc);
      const uint32_t fn = b.begin_function(FunctionRole::LogProb);
      ValueId a0 = b.param(Type::vec(64));
      ValueId a1 = b.param(Type::vec(64));
      b.for_loop(b.constant_i32(0), b.constant_i32(63), {},
                 [&](ValueId iv, const std::vector<ValueId>&) {
                   b.target_add(b.extract(a0, {iv}));
                   b.target_add(b.extract(a1, {iv}));
                   return std::vector<ValueId>{};
                 });
      const OpId fi = cc.region(cc.functions[fn].body).ops.back();
      cc.set_op_law(fi, cc.op(fi).law | kForBlock | kForChunkReduce);
      layout_values(cc);
      expect_true("chunk_reduce_64_two_sites is block-planner eligible",
                  plan_block_loop(cc, cc.functions[fn], cc.op(fi).first_region,
                                  nullptr));
      AdResult cad;
      cad.fwd_fn = fn;
      InterpRunner cr(cc, cad, fn);
      std::vector<double> cpt(128, 0.0);
      cpt[0] = 1e16;
      cpt[2] = -1e16;
      cpt[64 + 0] = 1.0;
      expect_true("chunk_reduce_64_two_sites lp == 1.0",
                  same_bits(cr.forward_double(cpt.data()), 1.0));
    }

    // 12c. Mid-chunk Reject after incoming 1e16, lane 0 adding -1e16, lane 1
    // adding +1.0, lane 2 rejecting: exact scalar prefix replay leaves
    // frame.lp == 1.0.
    {
      Module cc;
      Builder b(cc);
      const uint32_t fn = b.begin_function(FunctionRole::LogProb);
      ValueId arr = b.param(Type::vec(64));
      ValueId init = b.param(Type::scalar());
      b.target_add(init);
      b.for_loop(b.constant_i32(0), b.constant_i32(63), {},
                 [&](ValueId iv, const std::vector<ValueId>&) {
                   ValueId v = b.extract(arr, {iv});
                   ValueId bad = b.cmp(CmpOp::Eq, iv, b.constant_i32(2));
                   b.if_else(
                       bad,
                       [&] {
                         b.reject("mid-chunk reject", {init});
                         return std::vector<ValueId>{};
                       },
                       [&] { return std::vector<ValueId>{}; });
                   b.target_add(v);
                   return std::vector<ValueId>{};
                 });
      const OpId fi = cc.region(cc.functions[fn].body).ops.back();
      cc.set_op_law(fi, cc.op(fi).law | kForBlock | kForChunkReduce);
      layout_values(cc);
      expect_true("chunk_reduce_64_reject is block-planner eligible",
                  plan_block_loop(cc, cc.functions[fn], cc.op(fi).first_region,
                                  nullptr));
      AdResult cad;
      cad.fwd_fn = fn;
      InterpRunner cr(cc, cad, fn);
      std::vector<double> cpt(65, 0.0);
      cpt[0] = -1e16;
      cpt[1] = 1.0;
      cpt[2] = 1e9;
      cpt[64] = 1e16;
      bool threw = false;
      try {
        (void)cr.forward_double(cpt.data());
      } catch (const std::domain_error&) {
        threw = true;
      }
      expect_true("chunk_reduce_64_reject threw domain_error", threw);
      expect_true("chunk_reduce_64_reject frame.lp == 1.0",
                  same_bits(cr.frame().lp, 1.0));
    }

    // 12d. Combine-overflow fallback: site 1 has finite chunk sum 1.5*H which
    // overflows init + 1.5*H = 0.5*H + 1.5*H = +inf so try_combine_chunk_plain
    // returns false, and scalar replay computes 0.5*H - H + 1.5*H == H.
    {
      Module cc;
      Builder b(cc);
      const uint32_t fn = b.begin_function(FunctionRole::LogProb);
      ValueId a1 = b.param(Type::vec(64));
      ValueId a2 = b.param(Type::vec(64));
      ValueId init = b.param(Type::scalar());
      b.target_add(init);
      b.for_loop(b.constant_i32(0), b.constant_i32(63), {},
                 [&](ValueId iv, const std::vector<ValueId>&) {
                   b.target_add(b.extract(a1, {iv}));
                   b.target_add(b.extract(a2, {iv}));
                   return std::vector<ValueId>{};
                 });
      const OpId fi = cc.region(cc.functions[fn].body).ops.back();
      cc.set_op_law(fi, cc.op(fi).law | kForBlock | kForChunkReduce);
      layout_values(cc);
      expect_true("chunk_reduce_64_combine_overflow is block-planner eligible",
                  plan_block_loop(cc, cc.functions[fn], cc.op(fi).first_region,
                                  nullptr));
      AdResult cad;
      cad.fwd_fn = fn;
      InterpRunner cr(cc, cad, fn);
      const double H = 0x1p1023;
      std::vector<double> cpt(129, 0.0);
      cpt[1] = 1.5 * H;    // site 1, trip 1
      cpt[64 + 0] = -H;    // site 2, trip 0
      cpt[128] = 0.5 * H;  // incoming init (!= H)
      const double lp_ovf = cr.forward_double(cpt.data());
      expect_true("chunk_reduce_64_combine_overflow finite H != init",
                  same_bits(lp_ovf, H) && !same_bits(lp_ovf, 0.5 * H));
    }

    // 12e. Guarded Extract shorter than trip count (fails runtime
    // contig_checks): 128-trip kForBlock | kForChunkReduce loop guarded by
    // iv < 64 adding a[iv] from [1e16, 1, -1e16, 0, ...] must still preserve
    // 64-lane chunk reduction (lp == 1.0, not sequential 0.0).
    {
      Module cc;
      Builder b(cc);
      const uint32_t fn = b.begin_function(FunctionRole::LogProb);
      ValueId arr = b.param(Type::vec(64));
      ValueId c64 = b.constant_i32(64);
      b.for_loop(b.constant_i32(0), b.constant_i32(127), {},
                 [&](ValueId iv, const std::vector<ValueId>&) {
                   ValueId in_range = b.cmp(CmpOp::Lt, iv, c64);
                   b.if_else(
                       in_range,
                       [&] {
                         b.target_add(b.extract(arr, {iv}));
                         return std::vector<ValueId>{};
                       },
                       [&] { return std::vector<ValueId>{}; });
                   return std::vector<ValueId>{};
                 });
      const OpId fi = cc.region(cc.functions[fn].body).ops.back();
      cc.set_op_law(fi, cc.op(fi).law | kForBlock | kForChunkReduce);
      layout_values(cc);
      expect_true("chunk_reduce_64_guarded_contig is block-planner eligible",
                  plan_block_loop(cc, cc.functions[fn], cc.op(fi).first_region,
                                  nullptr));
      AdResult cad;
      cad.fwd_fn = fn;
      InterpRunner cr(cc, cad, fn);
      std::vector<double> cpt(64, 0.0);
      cpt[0] = 1e16;
      cpt[1] = 1.0;
      cpt[2] = -1e16;
      expect_true("chunk_reduce_64_guarded_contig lp == 1.0",
                  same_bits(cr.forward_double(cpt.data()), 1.0));
    }
  }
}

void test_block_plan_parity_and_regressions() {
  // 1. P0-1: loop-invariant If(c_outer) inside a planner-accepted kForBlock
  // loop where arms compute pure ops on loop-invariant operands (which write
  // tmpA in run_pure_region). Previously tmpA clobbered cv before Select.
  {
    constexpr int N = 64;
    Module m;
    Builder b(m);
    const uint32_t fn_idx = b.begin_function(FunctionRole::LogProb);
    const ValueId c_outer = b.param(Type::scalar());
    const ValueId theta_outer = b.param(Type::scalar());
    const ValueId one = b.constant(1.0);
    b.for_loop(b.constant_i32(0), b.constant_i32(N - 1), {},
               [&](ValueId, const std::vector<ValueId>&) {
                 auto ys = b.if_else(
                     c_outer,
                     [&] {
                       return std::vector<ValueId>{
                           b.unary(UnaryOp::Sqrt, theta_outer)};
                     },
                     [&] {
                       return std::vector<ValueId>{
                           b.binary(BinaryOp::Add, theta_outer, one)};
                     });
                 b.target_add(ys[0]);
                 return std::vector<ValueId>{};
               });
    for (OpId oi : m.region(m.functions[fn_idx].body).ops)
      if (m.op(oi).kind == OpKind::For) m.or_op_law(oi, kForBlock);
    layout_values(m);

    std::vector<double> vals((size_t)m.n_vals, 0.0);
    vals[(size_t)m.val_offset[c_outer.v]] = 0.0;  // false -> must pick else arm
    vals[(size_t)m.val_offset[theta_outer.v]] = 4.0;
    IrFrame fi;
    fi.vals = vals.data();
    fi.n_vals = m.n_vals;
    fi.pool = m.pool.data();
    const uint64_t runs_before = interp_block_runs();
    expect_true("p0_1_if_cond interp rc == 0", interpret(m, fn_idx, fi) == 0);
    expect_true("p0_1_if_cond blocks ran", interp_block_runs() > runs_before);
    expect_true("p0_1_if_cond exact else arm",
                same_bits(fi.lp, (double)N * 5.0));
    // Also verify P2: final iv updated when trip % B == 0.
    const ir::Op loop_op = [&] {
      for (OpId oi : m.region(m.functions[fn_idx].body).ops)
        if (m.op(oi).kind == OpKind::For) return m.op(oi);
      return ir::Op{};
    }();
    const ValueId iv = m.region(loop_op, 0).args[0];
    expect_true("p2_final_iv_updated",
                same_bits(vals[(size_t)m.val_offset[iv.v]], (double)(N - 1)));

    if (jit_available()) {
      JitPolicy pol;
      pol.mode = JitMode::Force;
      JitEntries e;
      e.fwd = fn_idx;
      auto code = JitRunner::compile(m, e, pol, "p0_1_if_cond");
      expect_true("p0_1_if_cond JIT compiles", code && code->compiled());
      std::vector<double> vals_j((size_t)m.n_vals, 0.0);
      vals_j[(size_t)m.val_offset[c_outer.v]] = 0.0;
      vals_j[(size_t)m.val_offset[theta_outer.v]] = 4.0;
      fill_consts(m, vals_j);
      IrFrame fj;
      fj.vals = vals_j.data();
      fj.n_vals = m.n_vals;
      fj.pool = m.pool.data();
      expect_true("p0_1_if_cond JIT rc == 0", code->run(m, fn_idx, fj) == 0);
      expect_true("p0_1_if_cond interp vs JIT bits", same_bits(fi.lp, fj.lp));
    }
  }

  // 2. P1-2: non-finite chunk sum fallback flushes already-computed tile
  // values in scalar trip order (matching the JIT's scalar flush bit for
  // bit, even when block_exp/block_log differ from std::exp/std::log).
  // Lanes 0 & 8 accumulate +exp(709.5) into s0[0] (+Inf) and lanes 1 & 9
  // accumulate -exp(709.5) into s0[1] (-Inf), so chunk_reduce_64 produces NaN
  // while left-to-right scalar trip order cancels k=0/1 and k=8/9 (absorbing
  // k=2..7 into +exp(709.5) at k=8), leaving 54 * exp(0.37) finite.
  {
    constexpr int N = 64;
    Module m;
    Builder b(m);
    const uint32_t fn_idx = b.begin_function(FunctionRole::LogProb);
    const ValueId x = b.param(Type::vec(N));
    const ValueId sgn = b.param(Type::vec(N));
    b.for_loop(b.constant_i32(0), b.constant_i32(N - 1), {},
               [&](ValueId iv, const std::vector<ValueId>&) {
                 const ValueId xi = b.extract(x, {iv});
                 const ValueId si = b.extract(sgn, {iv});
                 const ValueId ex = b.unary(UnaryOp::Exp, xi);
                 b.target_add(b.binary(BinaryOp::Mul, si, ex));
                 return std::vector<ValueId>{};
               });
    for (OpId oi : m.region(m.functions[fn_idx].body).ops)
      if (m.op(oi).kind == OpKind::For)
        m.or_op_law(oi, kForBlock | kForChunkReduce);
    layout_values(m);

    std::vector<double> vals((size_t)m.n_vals, 0.0);
    for (int k = 0; k < N; ++k) {
      const bool big = (k == 0 || k == 1 || k == 8 || k == 9);
      vals[(size_t)m.val_offset[x.v] + (size_t)k] = big ? 709.5 : 0.37;
      vals[(size_t)m.val_offset[sgn.v] + (size_t)k] =
          (k == 1 || k == 9) ? -1.0 : 1.0;
    }
    IrFrame fi;
    fi.vals = vals.data();
    fi.n_vals = m.n_vals;
    fi.pool = m.pool.data();
    const uint64_t runs_before = interp_block_runs();
    expect_true("p1_2_nonfinite_flush interp rc == 0",
                interpret(m, fn_idx, fi) == 0);
    expect_true("p1_2_nonfinite_flush blocks ran",
                interp_block_runs() > runs_before);
    expect_true(
        "p1_2_nonfinite_flush stays finite in trip order",
        std::isfinite(fi.lp) && std::abs(fi.lp - 54.0 * std::exp(0.37)) < 1e-9);

    if (jit_available()) {
      JitPolicy pol;
      pol.mode = JitMode::Force;
      JitEntries e;
      e.fwd = fn_idx;
      auto code = JitRunner::compile(m, e, pol, "p1_2_nonfinite_flush");
      expect_true("p1_2_nonfinite_flush JIT compiles",
                  code && code->compiled());
      std::vector<double> vals_j = vals;
      IrFrame fj;
      fj.vals = vals_j.data();
      fj.n_vals = m.n_vals;
      fj.pool = m.pool.data();
      expect_true("p1_2_nonfinite_flush JIT rc == 0",
                  code->run(m, fn_idx, fj) == 0);
      expect_true("p1_2_nonfinite_flush interp vs JIT bits",
                  same_bits(fi.lp, fj.lp));
    }
  }

  // 3. P1-3: loop-invariant operand to a block callout (log/exp) evaluates
  // one scalar call and splats into 64 lanes, matching the JIT bit for bit.
  {
    constexpr int N = 64;
    Module m;
    Builder b(m);
    const uint32_t fn_idx = b.begin_function(FunctionRole::LogProb);
    const ValueId theta = b.param(Type::scalar());
    const ValueId x = b.param(Type::vec(N));
    b.for_loop(b.constant_i32(0), b.constant_i32(N - 1), {},
               [&](ValueId iv, const std::vector<ValueId>&) {
                 const ValueId xi = b.extract(x, {iv});
                 const ValueId lt = b.unary(UnaryOp::Log, theta);
                 const ValueId et = b.unary(UnaryOp::Exp, theta);
                 const ValueId s = b.binary(BinaryOp::Add, lt, et);
                 b.target_add(b.binary(BinaryOp::Mul, xi, s));
                 return std::vector<ValueId>{};
               });
    for (OpId oi : m.region(m.functions[fn_idx].body).ops)
      if (m.op(oi).kind == OpKind::For) m.or_op_law(oi, kForBlock);
    layout_values(m);

    std::vector<double> vals((size_t)m.n_vals, 0.0);
    vals[(size_t)m.val_offset[theta.v]] = 1.3729481;
    for (int k = 0; k < N; ++k)
      vals[(size_t)m.val_offset[x.v] + (size_t)k] = 0.1 + 0.01 * k;
    IrFrame fi;
    fi.vals = vals.data();
    fi.n_vals = m.n_vals;
    fi.pool = m.pool.data();
    const uint64_t runs_before = interp_block_runs();
    expect_true("p1_3_inv_callout interp rc == 0",
                interpret(m, fn_idx, fi) == 0);
    expect_true("p1_3_inv_callout blocks ran",
                interp_block_runs() > runs_before);
    if (jit_available()) {
      JitPolicy pol;
      pol.mode = JitMode::Force;
      JitEntries e;
      e.fwd = fn_idx;
      auto code = JitRunner::compile(m, e, pol, "p1_3_inv_callout");
      expect_true("p1_3_inv_callout JIT compiles", code && code->compiled());
      std::vector<double> vals_j = vals;
      IrFrame fj;
      fj.vals = vals_j.data();
      fj.n_vals = m.n_vals;
      fj.pool = m.pool.data();
      expect_true("p1_3_inv_callout JIT rc == 0",
                  code->run(m, fn_idx, fj) == 0);
      expect_true("p1_3_inv_callout interp vs JIT bits",
                  same_bits(fi.lp, fj.lp));
    }
  }

  // 4. P1-5: block-failure test on a planner-accepted kForBlock loop (100
  // trips, reject-only If triggers inside block 0 at trip 35 < 64).
  {
    constexpr int N = 100;
    Module m;
    Builder b(m);
    const uint32_t fn_idx = b.begin_function(FunctionRole::LogProb);
    const ValueId x = b.param(Type::vec(N));
    const ValueId zero = b.constant(0.0);
    b.for_loop(b.constant_i32(0), b.constant_i32(N - 1), {},
               [&](ValueId iv, const std::vector<ValueId>&) {
                 const ValueId xi = b.extract(x, {iv});
                 const ValueId bad = b.cmp(CmpOp::Le, xi, zero);
                 b.if_else(
                     bad,
                     [&] {
                       b.reject("x <= 0");
                       return std::vector<ValueId>{};
                     },
                     [&] { return std::vector<ValueId>{}; });
                 b.target_add(b.unary(UnaryOp::Log, xi));
                 return std::vector<ValueId>{};
               });
    for (OpId oi : m.region(m.functions[fn_idx].body).ops)
      if (m.op(oi).kind == OpKind::For) m.or_op_law(oi, kForBlock);
    layout_values(m);

    std::vector<double> vals((size_t)m.n_vals, 0.0);
    for (int k = 0; k < N; ++k)
      vals[(size_t)m.val_offset[x.v] + (size_t)k] =
          (k == 35) ? -1.0 : (1.0 + 0.05 * k);
    IrFrame fi;
    fi.vals = vals.data();
    fi.n_vals = m.n_vals;
    fi.pool = m.pool.data();
    const uint64_t runs_before = interp_block_runs();
    expect_true("p1_5_planned_fail interp fails",
                interpret(m, fn_idx, fi) != 0);
    expect_true("p1_5_planned_fail blocks ran",
                interp_block_runs() > runs_before);
    if (jit_available()) {
      JitPolicy pol;
      pol.mode = JitMode::Force;
      JitEntries e;
      e.fwd = fn_idx;
      auto code = JitRunner::compile(m, e, pol, "p1_5_planned_fail");
      expect_true("p1_5_planned_fail JIT compiles", code && code->compiled());
      std::vector<double> vals_j = vals;
      IrFrame fj;
      fj.vals = vals_j.data();
      fj.n_vals = m.n_vals;
      fj.pool = m.pool.data();
      expect_true("p1_5_planned_fail JIT fails", code->run(m, fn_idx, fj) != 0);
      expect_true("p1_5_planned_fail lp bits match", same_bits(fi.lp, fj.lp));
      auto exc_msg = [](std::exception_ptr ep) -> std::string {
        if (!ep) return {};
        try {
          std::rethrow_exception(ep);
        } catch (const std::exception& ex) {
          return ex.what();
        } catch (...) {
          return "<unknown>";
        }
      };
      expect_true("p1_5_planned_fail error matches",
                  exc_msg(fi.exception) == exc_msg(fj.exception));
    }
  }
}

// End-to-end Exec vs JIT vs analytic truth for aliased lbeta(x, x) and
// log_mix(w, x, x) through the real stanlir_semantics, stanlir_interp and
// JIT paths.
void test_aliased_lbeta_log_mix_exec_vs_jit() {
  const auto check_model = [&](Model& M, const char* label,
                               const std::vector<double>& theta,
                               const std::vector<double>& want_grad) {
    run_stanlir_passes(M.m, M.lp);
    M.ad = build_reverse_ad(M.m, M.lp);
    lower_to_core(M.m);

    auto r_exec = runner(M);
    double lp_exec = 0.0;
    const std::vector<double> g_exec = gradient(*r_exec, theta, &lp_exec);

    for (size_t i = 0; i < want_grad.size(); ++i) {
      const double err = std::abs(g_exec[i] - want_grad[i]);
      expect_true(
          std::string(label) + " exec analytic[" + std::to_string(i) + "]",
          err <= 1e-13 * (1.0 + std::abs(want_grad[i])));
    }

    if (jit_available()) {
      JitPolicy pol;
      pol.mode = JitMode::Force;
      JitEntries e;
      e.fwd = M.ad.fwd_fn;
      e.bwd = M.ad.bwd_fn;
      auto code = JitRunner::compile(M.m, e, pol, label);
      expect_true(std::string(label) + " JIT compiles",
                  code && code->compiled());
      auto r_jit = runner(M);
      r_jit->set_jit(code);
      double lp_jit = 0.0;
      const std::vector<double> g_jit = gradient(*r_jit, theta, &lp_jit);
      expect_true(std::string(label) + " lp bits match",
                  same_bits(lp_exec, lp_jit));
      for (size_t i = 0; i < want_grad.size(); ++i) {
        expect_true(
            std::string(label) + " grad[" + std::to_string(i) + "] bits match",
            same_bits(g_exec[i], g_jit[i]));
      }
    }
  };

  // 1) lbeta(x, x), both standalone and with an extra term on x.
  for (bool with_prior : {false, true}) {
    auto M = std::make_unique<Model>();
    Builder b(M->m);
    M->lp = b.begin_function(FunctionRole::LogProb);
    const ValueId x = b.param(Type::scalar());
    ValueId lp = b.binary(BinaryOp::Lbeta, x, x);
    if (with_prior) {
      lp = b.binary(BinaryOp::Add, lp,
                    b.binary(BinaryOp::Mul, b.constant(0.5), x));
    }
    b.target_add(lp);
    const double xv = 1.75;
    const double d_lbeta =
        2.0 * (stan::math::digamma(xv) - stan::math::digamma(2.0 * xv));
    const double want = d_lbeta + (with_prior ? 0.5 : 0.0);
    check_model(*M, with_prior ? "lbeta_alias_accum" : "lbeta_alias", {xv},
                {want});
  }

  // 2) log_mix(w, x, x), both standalone and with extra terms on w and x.
  for (bool with_prior : {false, true}) {
    auto M = std::make_unique<Model>();
    Builder b(M->m);
    M->lp = b.begin_function(FunctionRole::LogProb);
    const ValueId w = b.param(Type::scalar());
    const ValueId x = b.param(Type::scalar());
    ValueId lp =
        b.emit1(OpKind::Ternary, static_cast<uint16_t>(TernaryOp::LogMix),
                {w, x, x}, Type::scalar());
    if (with_prior) {
      const ValueId pw = b.binary(BinaryOp::Mul, b.constant(0.1), w);
      const ValueId px = b.binary(BinaryOp::Mul, b.constant(0.25), x);
      lp = b.binary(BinaryOp::Add, lp, b.binary(BinaryOp::Add, pw, px));
    }
    b.target_add(lp);
    // log_mix(w, x, x) == x identically -> d/dw = 0, d/dx = 1.
    const double want_w = with_prior ? 0.1 : 0.0;
    const double want_x = 1.0 + (with_prior ? 0.25 : 0.0);
    check_model(*M, with_prior ? "log_mix_alias_accum" : "log_mix_alias",
                {0.3, -1.25}, {want_w, want_x});
  }
}

// block_math.hpp: exp and log1p over spans. Each element's bits depend
// on its input alone (not on the span's length, its position or in-place
// use), the tails (NaN, +-inf, overflow, underflow, subnormals, the domain
// edges) give libm's values, and the finite values stay within 2 ULP of libm.
void test_block_spans() {
  using Span = void (*)(const double*, double*, int64_t) noexcept;
  struct Fn {
    const char* name;
    Span span;
    double (*libm)(double);
  };
  const Fn fns[] = {
      {"exp_span", stanli::block_math::exp_span,
       [](double x) { return std::exp(x); }},
      {"log1p_span", stanli::block_math::log1p_span,
       [](double x) { return std::log1p(x); }},
  };
  const double inf = std::numeric_limits<double>::infinity();
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double tails[] = {nan,
                          inf,
                          -inf,
                          0.0,
                          -0.0,
                          710.0,
                          -746.0,
                          709.78,
                          -745.1,
                          -708.5,
                          700.5,
                          -700.5,
                          1e-300,
                          4.9e-324,
                          -1.0,
                          -1.5,
                          1e300,
                          1.0,
                          1e-17,
                          -1e-17,
                          2.2250738585072014e-308,
                          1.7976931348623157e308};
  uint64_t state = 99;
  const auto uniform = [&] {
    state = state * 6364136223846793005ull + 1442695040888963407ull;
    return (double)(state >> 11) * 0x1.0p-53;
  };
  for (const Fn& f : fns) {
    // The tails, alone and among ordinary lanes.
    for (double t : tails) {
      double in[5] = {0.5, t, 0.25, t, 0.75}, out[5];
      f.span(in, out, 5);
      for (int i = 0; i < 5; ++i) {
        const double want = f.libm(in[i]);
        const std::string what =
            std::string(f.name) + " tail " + std::to_string(in[i]);
        // ulp_distance counts +0 and -0 as equal and steps from the largest
        // finite value to inf or from the smallest subnormal to 0, so the
        // class of each result and the sign of a zero are checked first.
        expect_eq(what + " class", std::fpclassify(out[i]),
                  std::fpclassify(want));
        if (std::isnan(want)) continue;
        expect_eq(what + " sign", (int)std::signbit(out[i]),
                  (int)std::signbit(want));
        if (std::isinf(want) || want == 0.0)
          expect_true(what + " exact", out[i] == want);
        else
          expect_true(what + " within 2 ULP", ulp_distance(out[i], want) <= 2);
      }
    }
    // Finite arguments over each function's working range.
    std::vector<double> x(4096), y(4096), one(1), alone(1);
    for (double& v : x) {
      const double u = uniform();
      v = f.span == stanli::block_math::exp_span
              ? 1400 * u - 700
              : (u < 0.8 ? u : std::exp(40 * u - 20) - 0.5);
    }
    f.span(x.data(), y.data(), (int64_t)x.size());
    uint64_t worst = 0;
    int reclassed = 0;
    for (size_t i = 0; i < x.size(); ++i) {
      const double want = f.libm(x[i]);
      reclassed += std::fpclassify(y[i]) != std::fpclassify(want) ||
                   std::signbit(y[i]) != std::signbit(want);
      worst = std::max(worst, ulp_distance(y[i], want));
    }
    expect_eq(std::string(f.name) + " class and sign as libm's", reclassed, 0);
    expect_true(std::string(f.name) + " within 2 ULP of libm", worst <= 2);
    // Bits independent of length, position and aliasing.
    int moved = 0;
    for (int64_t n : {1, 2, 3, 5, 8, 63, 64, 65, 130}) {
      for (int64_t off = 0; off < 4; ++off) {
        std::vector<double> z(x.begin() + off, x.begin() + off + n);
        std::vector<double> out((size_t)n);
        f.span(z.data(), out.data(), n);
        f.span(z.data(), z.data(), n);
        for (int64_t i = 0; i < n; ++i) {
          one[0] = x[(size_t)(off + i)];
          f.span(one.data(), alone.data(), 1);
          moved += std::memcmp(&out[(size_t)i], &alone[0], 8) != 0 ||
                   std::memcmp(&z[(size_t)i], &alone[0], 8) != 0;
        }
      }
    }
    expect_eq(std::string(f.name) + " position-independent bits", moved, 0);
  }
}

// binary_value_of<MultiplyLog> returns a signed zero without calling log
// when a is +-0 and 0 <= b < inf. That shortcut must give the same bits as
// stan::math::multiply_log for every b, including the boundary cases.
void test_multiply_log_zero_factor() {
  const double inf = std::numeric_limits<double>::infinity();
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double bs[] = {0.0,
                       -0.0,
                       std::numeric_limits<double>::denorm_min(),
                       0.5,
                       std::nextafter(1.0, 0.0),
                       1.0,
                       std::nextafter(1.0, 2.0),
                       2.0,
                       std::numeric_limits<double>::max(),
                       inf,
                       nan,
                       -1.0,
                       -inf};
  for (double a : {0.0, -0.0})
    for (double b : bs) {
      const double want = stan::math::multiply_log(a, b);
      const double got = binary_value_of<BinaryOp::MultiplyLog>(a, b);
      expect_true(
          "multiply_log(" + std::to_string(a) + ", " + std::to_string(b) +
              ") bits",
          same_bits(want, got) || (std::isnan(want) && std::isnan(got)));
    }
}

// Inline small-GEMV lowering uses the shared veclift::blas::emit_small_gemv_*
// emitter whenever jit_blas is active (all shapes 1 <= rows <= 128 and
// 1 <= cols < 128, across NEON, SSE2, AVX2, and AVX-512).
bool cpp_jit_inlines_gemv() { return jit_blas::info().available; }

// The C++ JIT emits OP_MATVEC inline (jit_veclift_linalg.hpp) with the
// kernel's Eigen arithmetic: the forward out = X * beta and the pullback
// adj(beta) += X' * dout give the interpreter's bits at every shape, row
// counts that are not a multiple of the packet or the vector width
// included. X is a pool constant or data, with mixed signs and magnitudes
// so that a different summation order would round differently. The
// shapes that Eigen takes as a dot product (one row forward, one column
// backward) still call the kernel.
void test_cpp_jit_matvec() {
  if (!jit_available()) {
    std::printf("  cpp_jit_matvec: the JIT is not available\n");
    return;
  }
  struct Shape {
    int64_t rows, cols;
  };
  const Shape shapes[] = {{2, 2},   {2, 127}, {4, 4},   {5, 5},   {7, 7},
                          {8, 8},   {9, 9},   {12, 12}, {16, 16}, {23, 23},
                          {32, 32}, {40, 8},  {100, 5}, {128, 2}, {128, 127},
                          {3, 7},   {9, 4},   {33, 31}, {2, 1},   {40, 1},
                          {1, 6},   {17, 127}};
  for (const Shape& sh : shapes) {
    for (bool from_data : {false, true}) {
      const int64_t R = sh.rows, C = sh.cols;
      const std::string tag = "matvec " + std::to_string(R) + "x" +
                              std::to_string(C) +
                              (from_data ? " data" : " pool");
      std::vector<double> X((size_t)(R * C)), w((size_t)R);
      for (int64_t k = 0; k < R * C; ++k)
        X[(size_t)k] = std::sin(0.71 * (double)k + 0.3) *
                       std::exp(6.0 * std::sin(1.37 * (double)k));
      for (int64_t i = 0; i < R; ++i)
        w[(size_t)i] =
            std::cos(0.53 * (double)i) * std::exp(3.0 * std::sin((double)i));
      auto M = make([&](Builder& b) {
        if (from_data) b.module().data_pool = X;
        const ValueId Xv =
            from_data ? b.data(Type::vec(R * C), 0) : b.constant_vec(X);
        const ValueId beta = b.param(Type::vec(C));
        KernelSite s;
        if (!bind_kernel_site(OP_MATVEC, 0, {R * C, C}, R,
                              {(int32_t)R, (int32_t)C}, nullptr, &s))
          throw std::logic_error("no matvec kernel");
        s.adjoint_mask = 0x2;
        const uint32_t site = b.add_site(std::move(s));
        const ValueId out = b.call_kernel(site, {Xv, beta}, {Type::vec(R)})[0];
        // Scalar ops only, so that the product is the one kernel call.
        ValueId lp = b.constant(0.0);
        for (int64_t i = 0; i < R; ++i) {
          const ValueId oi = b.extract(out, {b.constant_i32((int32_t)i)});
          lp = b.binary(BinaryOp::Add, lp,
                        b.binary(BinaryOp::Mul, oi, b.constant(w[(size_t)i])));
          lp = b.binary(BinaryOp::Sub, lp,
                        b.binary(BinaryOp::Mul, b.constant(1e-9),
                                 b.binary(BinaryOp::Mul, oi, oi)));
          // atan2(+-0, -1) is +-pi: the sign of a zero output shows in lp.
          lp = b.binary(BinaryOp::Add, lp,
                        b.binary(BinaryOp::Atan2, oi, b.constant(-1.0)));
        }
        b.target_add(lp);
      });
      std::vector<std::vector<double>> points;
      for (int p = 0; p < 3; ++p) {
        std::vector<double> pt((size_t)C);
        for (int64_t j = 0; j < C; ++j)
          pt[(size_t)j] = std::sin(2.3 * (double)j + p) *
                          std::exp(5.0 * std::cos(0.9 * (double)j * (p + 1)));
        points.push_back(pt);
      }
      points.back()[0] = -0.0;
      auto r_i = runner(*M);
      JitPolicy pol;
      pol.mode = JitMode::Force;
      pol.stats = true;
      JitEntries e;
      e.fwd = M->ad.fwd_fn;
      e.bwd = M->ad.bwd_fn;
      std::string diag;
      set_diagnostic_sink(
          [&](const char* text, std::size_t len) { diag.append(text, len); });
      auto code = JitRunner::compile(M->m, e, pol, tag);
      set_diagnostic_sink(nullptr);
      expect_true(tag + " compiles", code && code->compiled());
      if (!code || !code->compiled()) continue;
      // Both entries emit the product inline unless Eigen takes a dot, or
      // Eigen's packet is wider than the emitter handles (AVX).
      const bool inline_fwd = cpp_jit_inlines_gemv(),
                 inline_bwd = cpp_jit_inlines_gemv();
      size_t calls = 0;
      for (size_t at = diag.find("kernel_calls="); at != std::string::npos;
           at = diag.find("kernel_calls=", at + 1))
        calls += (size_t)std::atoi(diag.c_str() + at + 13);
      expect_true(tag + " kernel calls (" + diag + ")",
                  calls == (size_t)(!inline_fwd) + (size_t)(!inline_bwd));
      auto r_j = runner(*M);
      r_j->set_jit(code);
      for (size_t p = 0; p < points.size(); ++p) {
        double lp_i = 0, lp_j = 0;
        const std::vector<double> g_i = gradient(*r_i, points[p], &lp_i);
        const std::vector<double> g_j = gradient(*r_j, points[p], &lp_j);
        const std::string t = tag + " point " + std::to_string(p);
        expect_true(t + " lp bits", same_bits(lp_i, lp_j));
        for (size_t k = 0; k < g_i.size(); ++k)
          expect_true(t + " g[" + std::to_string(k) + "] bits",
                      same_bits(g_i[k], g_j[k]));
      }
    }
  }
}

// OP_GEMM with one result column, emitted inline (jit_veclift_linalg.hpp)
// where the kernel's Eigen product is a gemv: rows + cols + 1 at or above
// Eigen's coefficient-based threshold (20). The pullback of A is the
// depth-1 product dout * B'. Either operand may be data or active; the
// C++ JIT must give the interpreter's bits, signed zeros included (one
// point has products that underflow), and call the kernel only for the
// shapes below the threshold.
void test_cpp_jit_gemm_column() {
  if (!jit_available()) {
    std::printf("  cpp_jit_gemm_column: the JIT is not available\n");
    return;
  }
  struct Shape {
    int64_t rows, cols;
  };
  const Shape shapes[] = {{10, 10}, {11, 11}, {9, 10},  {9, 9},  {8, 8},
                          {30, 30}, {20, 10}, {10, 20}, {23, 5}, {5, 23},
                          {17, 2},  {2, 17},  {33, 3},  {7, 31}};
  // Which operands are parameters: both, B only, A only.
  const std::pair<bool, bool> actives[] = {
      {true, true}, {false, true}, {true, false}};
  for (const Shape& sh : shapes) {
    for (const auto& act : actives) {
      const int64_t R = sh.rows, C = sh.cols;
      const bool a_on = act.first, b_on = act.second;
      const std::string tag = "gemm column " + std::to_string(R) + "x" +
                              std::to_string(C) + (a_on ? " A" : "") +
                              (b_on ? " B" : "");
      std::vector<double> A((size_t)(R * C)), B((size_t)C), w((size_t)R);
      for (int64_t k = 0; k < R * C; ++k)
        A[(size_t)k] = std::sin(0.61 * (double)k + 0.2) *
                       std::exp(5.0 * std::sin(1.13 * (double)k));
      for (int64_t j = 0; j < C; ++j)
        B[(size_t)j] = std::cos(1.7 * (double)j) * std::exp(4.0 * std::sin(j));
      for (int64_t i = 0; i < R; ++i)
        w[(size_t)i] =
            std::cos(0.53 * (double)i) * std::exp(3.0 * std::sin((double)i));
      auto M = make([&](Builder& b) {
        std::vector<double> data;
        if (!a_on) data.insert(data.end(), A.begin(), A.end());
        if (!b_on) data.insert(data.end(), B.begin(), B.end());
        b.module().data_pool = data;
        const ValueId Av =
            a_on ? b.param(Type::vec(R * C)) : b.data(Type::vec(R * C), 0);
        const ValueId Bv = b_on ? b.param(Type::vec(C))
                                : b.data(Type::vec(C), a_on ? 0 : R * C);
        KernelSite s;
        if (!bind_kernel_site(OP_GEMM, 0, {R * C, C}, R,
                              {(int32_t)R, (int32_t)C, 1}, nullptr, &s))
          throw std::logic_error("no gemm kernel");
        s.adjoint_mask = (a_on ? 0x1 : 0) | (b_on ? 0x2 : 0);
        const uint32_t site = b.add_site(std::move(s));
        const ValueId out = b.call_kernel(site, {Av, Bv}, {Type::vec(R)})[0];
        ValueId lp = b.constant(0.0);
        for (int64_t i = 0; i < R; ++i) {
          const ValueId oi = b.extract(out, {b.constant_i32((int32_t)i)});
          lp = b.binary(BinaryOp::Add, lp,
                        b.binary(BinaryOp::Mul, oi, b.constant(w[(size_t)i])));
          lp = b.binary(BinaryOp::Sub, lp,
                        b.binary(BinaryOp::Mul, b.constant(1e-9),
                                 b.binary(BinaryOp::Mul, oi, oi)));
          // atan2(+-0, -1) is +-pi: the sign of a zero output shows in lp.
          lp = b.binary(BinaryOp::Add, lp,
                        b.binary(BinaryOp::Atan2, oi, b.constant(-1.0)));
        }
        b.target_add(lp);
      });
      std::vector<std::vector<double>> points;
      for (int p = 0; p < 4; ++p) {
        std::vector<double> pt;
        if (a_on)
          for (int64_t k = 0; k < R * C; ++k)
            pt.push_back(p == 3 ? (k % 2 ? -1e-170 : 1e-170)
                                : A[(size_t)k] * (1.0 + 0.3 * p));
        if (b_on)
          for (int64_t j = 0; j < C; ++j)
            pt.push_back(p == 3
                             ? (j % 3 ? 1e-170 : -0.0)
                             : std::sin(2.3 * (double)j + p) *
                                   std::exp(5.0 * std::cos(0.9 * (double)j)));
        points.push_back(pt);
      }
      auto r_i = runner(*M);
      JitPolicy pol;
      pol.mode = JitMode::Force;
      pol.stats = true;
      JitEntries e;
      e.fwd = M->ad.fwd_fn;
      e.bwd = M->ad.bwd_fn;
      std::string diag;
      set_diagnostic_sink(
          [&](const char* text, std::size_t len) { diag.append(text, len); });
      auto code = JitRunner::compile(M->m, e, pol, tag);
      set_diagnostic_sink(nullptr);
      expect_true(tag + " compiles", code && code->compiled());
      if (!code || !code->compiled()) continue;
      const bool taken = cpp_jit_inlines_gemv();
      size_t calls = 0;
      for (size_t at = diag.find("kernel_calls="); at != std::string::npos;
           at = diag.find("kernel_calls=", at + 1))
        calls += (size_t)std::atoi(diag.c_str() + at + 13);
      expect_true(tag + " kernel calls (" + diag + ")",
                  calls == (taken ? 0u : 2u));
      auto r_j = runner(*M);
      r_j->set_jit(code);
      for (size_t p = 0; p < points.size(); ++p) {
        double lp_i = 0, lp_j = 0;
        const std::vector<double> g_i = gradient(*r_i, points[p], &lp_i);
        const std::vector<double> g_j = gradient(*r_j, points[p], &lp_j);
        const std::string t = tag + " point " + std::to_string(p);
        expect_true(t + " lp bits", same_bits(lp_i, lp_j));
        for (size_t k = 0; k < g_i.size(); ++k)
          expect_true(t + " g[" + std::to_string(k) + "] bits",
                      same_bits(g_i[k], g_j[k]));
      }
    }
  }
}

// A For loop whose two carried vectors start from the same initial value
// (as CSE produces when two arrays receive identical setup): layout coalesces
// one carried argument with the shared init, and Emitter::sequential_ok must
// recognize the no-op self-copy so the loop compiles natively instead of
// falling back to the interpreter.
void test_for_shared_carried_init() {
  if (!jit_available()) return;
  constexpr int64_t N = 20;
  auto M = make([&](Builder& b) {
    const ValueId x = b.param(Type::scalar());
    const ValueId v0 = b.broadcast(x, Type::vec(N));
    const ValueId init = b.insert(v0, {b.constant_i32(0)},
                                  b.binary(BinaryOp::Add, x, b.constant(1.0)));
    const auto out = b.for_loop(
        b.constant_i32(1), b.constant_i32(N - 1), {init, init},
        [&](ValueId iv, const std::vector<ValueId>& c) {
          const ValueId a_prev = b.extract(
              c[0], {b.binary(BinaryOp::ISub, iv, b.constant_i32(1))});
          const ValueId b_prev = b.extract(
              c[1], {b.binary(BinaryOp::ISub, iv, b.constant_i32(1))});
          const ValueId a1 = b.insert(
              c[0], {iv}, b.binary(BinaryOp::Add, a_prev, b.constant(0.5)));
          const ValueId b1 = b.insert(
              c[1], {iv}, b.binary(BinaryOp::Sub, b_prev, b.constant(0.25)));
          return std::vector<ValueId>{a1, b1};
        });
    const ValueId s0 = b.extract(out[0], {b.constant_i32(N - 1)});
    const ValueId s1 = b.extract(out[1], {b.constant_i32(N - 1)});
    b.target_add(b.binary(BinaryOp::Add, b.binary(BinaryOp::Mul, s0, s0),
                          b.binary(BinaryOp::Mul, s1, b.constant(3.0))));
  });
  auto r_i = runner(*M);
  JitPolicy pol;
  pol.mode = JitMode::Force;
  pol.stats = true;
  JitEntries e;
  e.fwd = M->ad.fwd_fn;
  e.bwd = M->ad.bwd_fn;
  std::string diag;
  set_diagnostic_sink(
      [&](const char* text, std::size_t len) { diag.append(text, len); });
  auto code = JitRunner::compile(M->m, e, pol, "for_shared_carried_init");
  set_diagnostic_sink(nullptr);
  expect_true("for_shared_carried_init compiles", code && code->compiled());
  if (!code || !code->compiled()) return;
  expect_true("for_shared_carried_init no For fallback (" + diag + ")",
              diag.find("fallback_ops=0") != std::string::npos);
  auto r_j = runner(*M);
  r_j->set_jit(code);
  for (double xv : {0.75, -1.25, 2.5}) {
    double lp_i = 0, lp_j = 0;
    const std::vector<double> g_i = gradient(*r_i, {xv}, &lp_i);
    const std::vector<double> g_j = gradient(*r_j, {xv}, &lp_j);
    expect_true("for_shared_carried_init lp bits",
                std::memcmp(&lp_i, &lp_j, sizeof(double)) == 0);
    expect_true(
        "for_shared_carried_init grad bits",
        std::memcmp(g_i.data(), g_j.data(), g_i.size() * sizeof(double)) == 0);
  }
}

// ---------------------------------------------------------------------------
// Edge cases of the bytecode VM: a frame whose adjoints do not fit in 32
// bits, an If without results as a module's last op, chunk-reduce loops
// that run inside a kernel callback in another chunk loop's body, and a
// chunk that fails after its trips wrote the tape and the adjoints.

// A kernel whose forward, the first time it runs at depth 0, runs the
// whole LogProb function again on the same runner (and so on the same VM
// scratch) from inside the outer chunk loop. With `throw_inner` the nested
// run's kernel throws.
struct NestedChunkCall {
  InterpRunner* runner = nullptr;
  const double* params = nullptr;
  int depth = 0;
  bool throw_inner = false;
  bool nested_done = false;
  double inner_lp = 0.0;
} g_nested_chunk;

void nested_chunk_forward(KernelCtx& c) {
  const double x = c.in[0].data[0];
  NestedChunkCall& g = g_nested_chunk;
  if (g.depth > 0 && g.throw_inner)
    throw std::runtime_error("nested chunk callback failed");
  if (g.depth == 0 && g.runner && !g.nested_done) {
    g.nested_done = true;
    struct Depth {
      int& d;
      explicit Depth(int& v) : d(v) { ++d; }
      ~Depth() { --d; }
    } depth(g.depth);
    g.inner_lp = g.runner->forward_double(g.params);
  }
  c.out.data[0] = x;
}

void test_vm_frame_and_chunk_edges() {
  // 1. A function with more adjoints than 32-bit offsets reach is refused
  // before it runs, as a module with too many values is.
  {
    Module bm;
    Builder bb(bm);
    const uint32_t bfn = bb.begin_function(FunctionRole::LogProb);
    bb.target_add(bb.param(Type::scalar()));
    layout_values(bm);
    bm.functions[bfn].n_adj = (int64_t)kNone + 1;
    std::vector<double> vals((size_t)bm.n_vals, 0.0);
    IrFrame f;
    f.vals = vals.data();
    f.n_vals = (int64_t)vals.size();
    f.pool = bm.pool.data();
    expect_eq("adj_frame_too_large rc == 1", (int64_t)interpret(bm, bfn, f),
              (int64_t)1);
    bool refused = false;
    try {
      if (f.exception) std::rethrow_exception(f.exception);
    } catch (const std::length_error&) {
      refused = true;
    }
    expect_true("adj_frame_too_large throws length_error", refused);
  }

  // 2. An If without results as the module's last op: its first_out is one
  // past the end of the operand table.
  for (const double cond_v : {0.0, 1.0}) {
    Module im;
    Builder ib(im);
    const uint32_t ifn = ib.begin_function(FunctionRole::LogProb);
    const ValueId cond = ib.param(Type::scalar());
    const ValueId x = ib.param(Type::scalar());
    ib.target_add(x);
    ib.if_else(
        cond,
        [&]() {
          ib.target_add(x);
          return std::vector<ValueId>{};
        },
        [&]() { return std::vector<ValueId>{}; });
    const OpId if_oi = im.region(im.functions[ifn].body).ops.back();
    const Op if_op = im.op(if_oi);
    expect_true("if_no_results is the module's last op",
                if_op.kind == OpKind::If &&
                    if_oi.v + 1 == (uint32_t)im.num_ops() && if_op.n_out == 0 &&
                    (size_t)if_op.first_out == im.operands.size());
    layout_values(im);
    std::vector<double> vals((size_t)im.n_vals, 0.0);
    vals[(size_t)im.val_offset[cond.v]] = cond_v;
    vals[(size_t)im.val_offset[x.v]] = 1.5;
    IrFrame f;
    f.vals = vals.data();
    f.n_vals = (int64_t)vals.size();
    f.pool = im.pool.data();
    const std::string tag =
        std::string("if_no_results cond=") + (cond_v != 0.0 ? "1" : "0");
    expect_eq(tag + " rc == 0", (int64_t)interpret(im, ifn, f), (int64_t)0);
    expect_eq(tag + " lp", f.lp, cond_v != 0.0 ? 3.0 : 1.5);
  }

  // 3. A loop whose kernel runs the same function again on the same runner.
  // The nested run succeeds; then its kernel throws, which fails the outer
  // run; then the runner runs (nested and not) as before.
  {
    constexpr int N = 64;
    Module cm;
    Builder b(cm);
    const uint32_t site = b.add_site(site_of(nested_chunk_forward, nullptr, 1));
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId a = b.param(Type::vec(N));
    b.target_add(b.constant(10.0));
    b.for_loop(b.constant_i32(0), b.constant_i32(N - 1), {},
               [&](ValueId iv, const std::vector<ValueId>&) {
                 const ValueId xi = b.extract(a, {iv});
                 b.target_add(b.call_kernel(site, {xi}, {Type::scalar()})[0]);
                 return std::vector<ValueId>{};
               });
    layout_values(cm);
    AdResult cad;
    cad.fwd_fn = fn;
    InterpRunner r(cm, cad, fn);
    std::vector<double> p(N);
    double sum = 0.0;
    for (int k = 0; k < N; ++k) sum += (p[(size_t)k] = (double)(k + 1));
    const double expect_one = 10.0 + sum;
    NestedChunkCall& g = g_nested_chunk;
    const auto run = [&](bool nested, bool throw_inner) {
      g = NestedChunkCall{};
      g.runner = nested ? &r : nullptr;
      g.params = p.data();
      g.throw_inner = throw_inner;
      return r.forward_double(p.data());
    };
    expect_eq("nested_chunk plain lp", run(false, false), expect_one);
    // The nested run leaves its own sum in lp, and the outer chunk adds its
    // sum to that.
    const double lp = run(true, false);
    expect_true("nested_chunk ran nested", g.nested_done);
    expect_eq("nested_chunk inner lp", g.inner_lp, expect_one);
    expect_eq("nested_chunk outer lp", lp, 2.0 * expect_one - 10.0);
    bool threw = false;
    try {
      run(true, true);
    } catch (const std::runtime_error& e) {
      threw = std::string(e.what()) == "nested chunk callback failed";
    }
    expect_true("nested_chunk inner throw fails the outer run", threw);
    expect_eq("nested_chunk depth unwound", (int64_t)g.depth, (int64_t)0);
    expect_eq("nested_chunk reuse nested lp", run(true, false),
              2.0 * expect_one - 10.0);
    expect_eq("nested_chunk reuse plain lp", run(false, false), expect_one);
  }

  // 4. A chunk-reduce loop (that the block executor does not take) whose
  // trips push to the tape and add to adjoints before a Reject in the
  // second full chunk. The VM leaves the frame as the plain scalar loop
  // does: the same lp, adjoints and tape, up to and including the
  // rejecting trip's writes before its Reject.
  {
    constexpr int N = 130;
    constexpr int kBad = 81;
    struct Out {
      int32_t rc;
      double lp;
      std::vector<double> adj;
      std::vector<double> tape;
      bool rejected;
    };
    const auto run = [&](bool chunk) {
      Module m;
      Builder b(m);
      const uint32_t fn_idx = b.begin_function(FunctionRole::LogProb);
      const ValueId x = b.param(Type::vec(N));
      const ValueId s = b.param(Type::scalar());
      const ValueId a_vec = b.param(Type::vec(N));
      const ValueId zero = b.constant(0.0);
      b.for_loop(b.constant_i32(0), b.constant_i32(N - 1), {},
                 [&](ValueId iv, const std::vector<ValueId>&) {
                   const ValueId xi = b.extract(x, {iv});
                   b.emit(OpKind::TapePushF64, 0, {xi}, {}, 0, 0, kEffect);
                   b.emit(OpKind::AdjAccum, (uint16_t)AdjMode::Whole, {s, xi},
                          {}, 0, 0, kEffect);
                   b.emit(OpKind::AdjAccum, (uint16_t)AdjMode::Index,
                          {a_vec, xi, iv}, {}, 0, 0, kEffect);
                   b.target_add(xi);
                   const ValueId bad = b.cmp(CmpOp::Le, xi, zero);
                   b.if_else(
                       bad,
                       [&]() {
                         b.reject("x must be positive");
                         return std::vector<ValueId>{};
                       },
                       [&]() { return std::vector<ValueId>{}; });
                   return std::vector<ValueId>{};
                 });
      if (chunk)
        for (OpId oi : m.region(m.functions[fn_idx].body).ops)
          if (m.op(oi).kind == OpKind::For)
            m.or_op_law(oi, kForBlock | kForChunkReduce);
      Function& fn = m.functions[fn_idx];
      fn.val_to_adj_cell.assign(m.types.size(), kNone);
      fn.val_to_adj_cell[s.v] = 0;
      fn.val_to_adj_cell[a_vec.v] = 1;
      fn.adj_cell_offset = {0, 1};
      fn.n_adj_cells = 2;
      fn.n_adj = 1 + N;
      layout_values(m);
      std::vector<double> vals((size_t)m.n_vals, 0.0);
      for (int k = 0; k < N; ++k)
        vals[(size_t)m.val_offset[x.v] + (size_t)k] =
            k == kBad ? -1.5 : 1.0 + 0.125 * (double)k;
      Out o{0, 0.0, std::vector<double>((size_t)fn.n_adj, 0.0), {}, false};
      IrFrame f;
      f.vals = vals.data();
      f.n_vals = m.n_vals;
      f.adj = o.adj.data();
      f.n_adj = fn.n_adj;
      f.pool = m.pool.data();
      o.rc = interpret(m, fn_idx, f);
      o.lp = f.lp;
      o.tape.assign(f.tape.f64, f.tape.f64 + f.tape.f64_top);
      try {
        if (f.exception) std::rethrow_exception(f.exception);
      } catch (const std::exception& e) {
        o.rejected = std::string(e.what()).find("x must be positive") !=
                     std::string::npos;
      }
      return o;
    };
    const Out ref = run(false);
    const Out got = run(true);
    expect_true("chunk_fail_writes scalar loop rejects",
                ref.rc != 0 && ref.rejected);
    expect_true("chunk_fail_writes chunk loop rejects",
                got.rc != 0 && got.rejected);
    expect_eq("chunk_fail_writes tape depth", (int64_t)got.tape.size(),
              (int64_t)(kBad + 1));
    expect_true("chunk_fail_writes lp bits", same_bits(got.lp, ref.lp));
    bool tape_same = got.tape.size() == ref.tape.size();
    for (size_t k = 0; tape_same && k < got.tape.size(); ++k)
      tape_same = same_bits(got.tape[k], ref.tape[k]);
    expect_true("chunk_fail_writes tape bits", tape_same);
    bool adj_same = got.adj.size() == ref.adj.size();
    for (size_t k = 0; adj_same && k < got.adj.size(); ++k)
      adj_same = same_bits(got.adj[k], ref.adj[k]);
    expect_true("chunk_fail_writes adjoint bits", adj_same);
    expect_true("chunk_fail_writes rejecting trip's adjoint written",
                same_bits(got.adj[(size_t)(1 + kBad)], -1.5));
    expect_true("chunk_fail_writes later trips untouched",
                same_bits(got.adj[(size_t)(1 + kBad + 1)], 0.0));
  }

  // 5. A valid zero-length adjoint cell (vec(0), n_adj == 0, frame.adj == null)
  // must be treated as a valid no-op by AdjZero, AdjRead, and AdjAccum rather
  // than mistaken for a missing cell.
  {
    Module em;
    Builder b(em);
    const uint32_t fn_idx = b.begin_function(FunctionRole::LogProb);
    const ValueId z = b.param(Type::vec(0));
    b.emit(OpKind::AdjZero, 0, {z}, {}, 0, 0, kEffect);
    b.emit(OpKind::AdjAccum, (uint16_t)AdjMode::Whole, {z, z}, {}, 0, 0,
           kEffect | kAdjOverwrite);
    b.emit(OpKind::AdjAccum, (uint16_t)AdjMode::Assign, {z, z}, {}, 0, 0,
           kEffect);
    b.emit(OpKind::AdjAccum, (uint16_t)AdjMode::Lp, {z}, {}, 0, 0,
           kEffect | kAdjOverwrite);
    (void)b.emit1(OpKind::AdjRead, 0, {z}, Type::vec(0));
    Function& fn = em.functions[fn_idx];
    fn.val_to_adj_cell.assign(em.types.size(), kNone);
    fn.val_to_adj_cell[z.v] = 0;
    fn.adj_cell_offset = {0};
    fn.n_adj = 0;
    layout_values(em);
    IrFrame f;
    f.vals = nullptr;
    f.n_vals = 0;
    f.adj = nullptr;
    f.n_adj = 0;
    f.pool = em.pool.data();
    expect_eq("empty_adj_cell rc == 0", (int64_t)interpret(em, fn_idx, f),
              (int64_t)0);
    expect_true("empty_adj_cell no exception", !f.exception);
  }
}

// ---------------------------------------------------------------------------
// pass_sroa_small_vectors (stanlir_pass_sroa.cpp). A trial loop of a
// learning model: ev, a vector of K values, starts from constants or
// parameters; each trial t reads ev[choice[t]], scores choice[t] with
// categorical_logit(beta * ev), and writes ev[choice[t]] back. The oracle
// is the same program without the pass: the pass's program throws what it
// throws, with the same message, and otherwise gives its log density and
// gradient within 1e-12 of its value relative to max(1, |value|) on the
// interpreter (the inlined log_sum_exp sums in another order than Eigen's);
// generated code must give the interpreter's bits; and the gradient matches
// central finite differences.

struct SroaCase {
  int K = 4;
  std::vector<int32_t> choice{1, 3, 2, 3, 4, 1, 1, 2};  // 1-based
  std::vector<double> reward{1.0, -0.5, 0.25, 2.0, -1.0, 0.5, 0.0, 1.5};
  bool categorical = true;  // choice[t] ~ categorical_logit(beta * ev)
  bool propto = false;
  bool lse = false;             // target += log_sum_exp(ev) on every trial
  bool sum = false;             // target += sum(ev) on every trial
  bool dot = false;             // target += dot(w, ev) on every trial
  bool softmax = false;         // target += dot(w, softmax(ev)) on every trial
  bool branches = false;        // the write in an If; one branch writes into
                                // the constant initial values instead
  bool post_loop = true;        // target += dot(w, ev) after the loop
  bool param_index = false;     // the index is floor(theta[2]): not proved
  bool param_init = false;      // ev starts from theta[3 .. 3 + K)
  bool const_index = false;     // every trial reads and writes ev[2]
  int outer = 1;                // trips of a loop around the trial loop
  bool nested_read = false;     // a loop of K trips reads ev[K - 1] each trial
  bool sweep_read = false;      // a loop of K trips reads ev[k] each trial
  bool escape_history = false;  // ev is copied whole into a carried history
  bool escape_swap = false;     // two vectors trade places every trial
};

struct SroaProg {
  Module m;
  uint32_t fn = kNone;
  int64_t n_params = 0;
};

SroaProg sroa_program(const SroaCase& c) {
  SroaProg p;
  Builder b(p.m);
  p.fn = b.begin_function(FunctionRole::LogProb);
  const int K = c.K;
  p.n_params = 3 + (c.param_init ? K : 0);
  const ValueId th = b.param(Type::vec((int32_t)p.n_params));
  const auto at = [&](int k) { return b.extract(th, {b.constant_i32(k)}); };
  const ValueId rate = at(0), beta = at(1);
  const int T = (int)c.choice.size();
  const ValueId choice = b.constant_ivec(c.choice);
  const ValueId reward = b.constant_vec(c.reward);
  std::vector<double> v0((size_t)K), w((size_t)K);
  for (int k = 0; k < K; ++k) {
    v0[(size_t)k] = 0.125 * (double)k - 0.25;
    w[(size_t)k] = 0.5 + 0.25 * (double)k;
  }
  // A one-element constant_vec is a scalar; Stan's vector[1] is a vector.
  const ValueId init_c =
      K == 1 ? b.reshape(b.constant(v0[0]), Type::vec(1)) : b.constant_vec(v0);
  KernelSite site;
  const uint8_t variant = kCategoricalArgAutodiff | kCategoricalLogit |
                          kCategoricalScalarOutcome |
                          (c.propto ? kCategoricalPropto : 0);
  if (!bind_kernel_site(OP_CATEGORICAL, variant, {1, K}, 1, {}, nullptr, &site))
    throw std::logic_error("no categorical kernel");
  site.adjoint_mask = 2;
  const uint32_t cat = b.add_site(std::move(site));
  KernelSite sm_site;
  if (!bind_kernel_site(OP_SOFTMAX, 0, {K}, K, {}, nullptr, &sm_site))
    throw std::logic_error("no softmax kernel");
  sm_site.adjoint_mask = 1;
  const uint32_t sm = b.add_site(std::move(sm_site));
  const auto dot_w = [&](ValueId v) {
    return b.reduce(ReduceOp::Sum,
                    b.binary(BinaryOp::Mul, v, b.constant_vec(w)));
  };
  b.for_loop(
      b.constant_i32(0), b.constant_i32(c.outer - 1), {},
      [&](ValueId, const std::vector<ValueId>&) {
        const ValueId init =
            c.param_init ? b.gather_run(th, b.constant_i32(3), K) : init_c;
        std::vector<ValueId> carry{init};
        if (c.escape_history)
          carry.push_back(
              b.constant_vec(std::vector<double>((size_t)(2 * K), 0.0)));
        if (c.escape_swap) carry.push_back(init_c);
        const std::vector<ValueId> fin = b.for_loop(
            b.constant_i32(0), b.constant_i32(T - 1), carry,
            [&](ValueId t, const std::vector<ValueId>& cv) {
              const ValueId ev = cv[0];
              ValueId ch = b.extract(choice, {t});
              ValueId idx = b.binary(BinaryOp::ISub, ch, b.constant_i32(1));
              if (c.param_index) {
                idx = b.cast(CastOp::ToI32, b.unary(UnaryOp::Floor, at(2)));
                ch = b.binary(BinaryOp::IAdd, idx, b.constant_i32(1));
              }
              if (c.const_index) {
                idx = b.constant_i32(1);
                ch = b.constant_i32(2);
              }
              if (c.categorical) {
                const ValueId eta = b.binary(BinaryOp::Mul, beta, ev);
                b.target_add(b.call_kernel(cat,
                                           {b.cast(CastOp::ToF64, ch), eta},
                                           {Type::scalar()})[0]);
              }
              if (c.lse) b.target_add(b.reduce(ReduceOp::LogSumExp, ev));
              if (c.sum) b.target_add(b.reduce(ReduceOp::Sum, ev));
              if (c.dot) b.target_add(dot_w(ev));
              if (c.softmax)
                b.target_add(
                    dot_w(b.call_kernel(sm, {ev}, {Type::vec((int32_t)K)})[0]));
              const ValueId old = b.extract(ev, {idx});
              if (c.nested_read || c.sweep_read) {
                const ValueId s = b.for_loop(
                    b.constant_i32(0), b.constant_i32(K - 1), {b.constant(0.0)},
                    [&](ValueId k, const std::vector<ValueId>& acc) {
                      const ValueId at_k =
                          c.sweep_read ? k : b.constant_i32(K - 1);
                      return std::vector<ValueId>{b.fma(
                          b.extract(ev, {at_k}), b.constant(0.125), acc[0])};
                    })[0];
                b.target_add(s);
              }
              const ValueId r = b.extract(reward, {t});
              const ValueId upd =
                  b.binary(BinaryOp::Add, old,
                           b.binary(BinaryOp::Mul, rate,
                                    b.binary(BinaryOp::Sub, r, old)));
              ValueId next;
              if (c.branches) {
                next = b.if_else(
                    b.cmp(CmpOp::Ge, r, b.constant(0.0)),
                    [&] {
                      return std::vector<ValueId>{b.insert(ev, {idx}, upd)};
                    },
                    [&] {
                      return std::vector<ValueId>{b.insert(
                          init_c, {idx},
                          b.binary(BinaryOp::Mul, upd, b.constant(0.5)))};
                    })[0];
              } else {
                next = b.insert(ev, {idx}, upd);
              }
              std::vector<ValueId> out{next};
              if (c.escape_history)
                out.push_back(b.insert_run(cv[1], b.constant_i32(0), next));
              if (c.escape_swap) {
                out[0] = cv[1];
                out.push_back(next);
              }
              return out;
            });
        if (c.post_loop) b.target_add(dot_w(fin[0]));
        if (c.escape_history) b.target_add(b.reduce(ReduceOp::Sum, fin[1]));
        return std::vector<ValueId>{};
      });
  return p;
}

struct SroaRun {
  std::unique_ptr<Module> m;
  AdResult ad;
  std::unique_ptr<InterpRunner> r;
  bool native = false;
};

std::unique_ptr<SroaRun> sroa_run(const SroaProg& p, bool native) {
  auto c = std::make_unique<SroaRun>();
  c->m = std::make_unique<Module>(p.m);
  c->ad = build_reverse_ad(*c->m, p.fn);
  lower_to_core(*c->m);
  c->r = std::make_unique<InterpRunner>(*c->m, c->ad, p.fn);
  if (native && jit_available()) {
    JitPolicy policy;
    policy.mode = JitMode::Force;
    JitEntries e;
    e.fwd = c->ad.fwd_fn;
    e.bwd = c->ad.bwd_fn;
    auto code = JitRunner::compile(*c->m, e, policy, "test_sroa");
    if (code && code->compiled()) {
      c->r->set_jit(code);
      c->native = true;
    }
  }
  return c;
}

struct SroaOutcome {
  std::string error, error_double;
  double lp = 0, lp_double = 0;
  std::vector<double> grad;
};

SroaOutcome sroa_eval(SroaRun& c, const std::vector<double>& x) {
  SroaOutcome o;
  try {
    o.lp = c.r->forward(x.data());
    o.grad.assign(x.size(), 0.0);
    c.r->backward(o.grad.data());
  } catch (const std::exception& e) {
    o.error = std::string(typeid(e).name()) + ": " + e.what();
  }
  try {
    o.lp_double = c.r->forward_double(x.data());
  } catch (const std::exception& e) {
    o.error_double = std::string(typeid(e).name()) + ": " + e.what();
  }
  return o;
}

bool sroa_close(double got, double want, double rtol) {
  if (std::isnan(got) || std::isnan(want))
    return std::isnan(got) && std::isnan(want);
  if (got == want) return true;
  return std::fabs(got - want) <= rtol * std::max(1.0, std::fabs(want));
}

void sroa_expect_text(const std::string& what, const std::string& got,
                      const std::string& want) {
  if (got == want) return;
  ++failures;
  std::printf("FAIL %s: '%s' want '%s'\n", what.c_str(), got.c_str(),
              want.c_str());
}

void sroa_compare(const std::string& at, const SroaOutcome& got,
                  const SroaOutcome& want, double rtol) {
  sroa_expect_text(at + " error", got.error, want.error);
  sroa_expect_text(at + " double error", got.error_double, want.error_double);
  if (got.error.empty() && want.error.empty()) {
    if (!sroa_close(got.lp, want.lp, rtol))
      report_mismatch(at + " lp", got.lp, want.lp, "differs");
    if (std::isfinite(want.lp))
      for (size_t k = 0; k < want.grad.size(); ++k)
        if (!sroa_close(got.grad[k], want.grad[k], rtol))
          report_mismatch(at + " grad[" + std::to_string(k) + "]", got.grad[k],
                          want.grad[k], "differs");
  }
  if (got.error_double.empty() && want.error_double.empty() &&
      !sroa_close(got.lp_double, want.lp_double, rtol))
    report_mismatch(at + " lp_double", got.lp_double, want.lp_double,
                    "differs");
}

// Runs the pass on case `c`, which must replace `webs` carried vectors, and
// compares the programs at `points`, of which `throwing` must throw.
SroaProg sroa_check(const std::string& name, const SroaCase& c,
                    const std::vector<std::vector<double>>& points, int webs,
                    int throwing = 0) {
  const SroaProg before = sroa_program(c);
  SroaProg after = before;
  const int done = pass_sroa_small_vectors(after.m, after.fn);
  expect_eq(name + ": vectors replaced", done, webs);
  VerifyError err;
  expect_true(name + ": verifies (" + err.message + ")",
              verify_function(after.m, FuncId{after.fn}, IrStage::High, &err));
  const RegionId body = after.m.functions[after.fn].body;
  if (webs > 0)
    expect_eq(name + ": no Insert left",
              count_kind(after.m, body, OpKind::Insert), 0);
  else
    expect_eq(name + ": unchanged", (double)after.m.num_ops(),
              (double)before.m.num_ops());
  auto a = sroa_run(before, false);
  auto b = sroa_run(after, false);
  auto j = sroa_run(after, true);
  if (jit_available()) expect_true(name + ": runs generated code", j->native);
  int threw = 0;
  for (size_t p = 0; p < points.size(); ++p) {
    const std::string at = name + " point " + std::to_string(p);
    const SroaOutcome want = sroa_eval(*a, points[p]);
    const SroaOutcome got = sroa_eval(*b, points[p]);
    threw += !want.error.empty();
    sroa_compare(at, got, want, 1e-12);
    sroa_compare(at + " (native)", sroa_eval(*j, points[p]), got, 0.0);
    if (got.error.empty() && std::isfinite(got.lp))
      check_fd(at, *b->r, points[p], 1e-5);
  }
  expect_eq(name + ": points that throw", threw, throwing);
  return after;
}

std::vector<double> sroa_point(const SroaCase& c, double rate, double beta,
                               double index = 0.0, double init_scale = 1.0) {
  std::vector<double> x{rate, beta, index};
  if (c.param_init)
    for (int k = 0; k < c.K; ++k)
      x.push_back(init_scale * (0.3 * (double)k - 0.4));
  return x;
}

// K = 1, 2, 4 and 8: the reads, writes and categorical_logit of the trial
// loop become scalar ops, and the final vector its Concat.
void test_sroa_lengths() {
  for (int K : {1, 2, 4, 8}) {
    SroaCase c;
    c.K = K;
    c.choice.clear();
    for (int t = 0; t < 11; ++t) c.choice.push_back(1 + (t * 5 + 3) % K);
    c.reward.assign(c.choice.size(), 0.0);
    for (size_t t = 0; t < c.reward.size(); ++t)
      c.reward[t] = 0.75 * std::sin(1.3 * (double)t);
    const std::string name = "sroa K=" + std::to_string(K);
    const SroaProg after = sroa_check(
        name, c, {sroa_point(c, 0.3, 1.7), sroa_point(c, 0.9, -2.5)}, 1);
    const RegionId body = after.m.functions[after.fn].body;
    // The kernel stays only in the cold branch.
    expect_eq(name + ": one guarded kernel call",
              count_kind(after.m, body, OpKind::CallKernel), 1);
    if (K > 1)
      expect_true(name + ": Select chains",
                  count_kind(after.m, body, OpKind::Select) >= 2 * (K - 1));
    // categorical() emits inline scalar log_sum_exp after its finite guard,
    // so only the loop's explicit log_sum_exp(ev) Reduce remains.
    expect_eq(name + ": inlined log_sum_exp",
              count_kind(after.m, body, OpKind::Reduce), 1);
    // The dot product after the loop reads the elements put back together:
    // one Concat more than when nothing uses the vector after the loop.
    c.post_loop = false;
    const SroaProg no_post = sroa_check(name + " no use after the loop", c,
                                        {sroa_point(c, 0.3, 1.7)}, 1);
    expect_eq(name + ": Concat after the loop",
              count_kind(after.m, body, OpKind::Concat) -
                  count_kind(no_post.m, no_post.m.functions[no_post.fn].body,
                             OpKind::Concat),
              1);
    c.post_loop = true;
    c.propto = true;
    sroa_check(name + " propto", c, {sroa_point(c, 0.3, 1.7)}, 1);
  }
}

// Reads and writes at an index that the pass cannot prove in range keep the
// error of an index outside 1..K; an outcome outside 1..K and a logit that
// is not finite raise categorical_logit_lpmf's own errors.
void test_sroa_errors() {
  {
    SroaCase c;
    c.param_index = true;
    c.categorical = false;
    c.lse = true;
    sroa_check("sroa unproved index", c,
               {sroa_point(c, 0.3, 1.7, 2.5), sroa_point(c, 0.3, 1.7, 0.25),
                sroa_point(c, 0.3, 1.7, 3.9), sroa_point(c, 0.3, 1.7, 4.5),
                sroa_point(c, 0.3, 1.7, -0.5), sroa_point(c, 0.3, 1.7, 40.0)},
               1, 3);
    c.categorical = true;
    c.lse = false;
    sroa_check("sroa unproved outcome", c,
               {sroa_point(c, 0.3, 1.7, 1.5), sroa_point(c, 0.3, 1.7, 4.5),
                sroa_point(c, 0.3, 1.7, -0.5)},
               1, 2);
  }
  {
    // Outcomes 0 and K + 1 in the data: the proof fails, so the index
    // reads keep their checks, but the kernel rejects the outcome first.
    SroaCase c;
    c.choice = {2, 5, 1};
    c.reward = {0.5, 1.0, -1.0};
    sroa_check("sroa outcome above K", c, {sroa_point(c, 0.3, 1.7)}, 1, 1);
    c.choice = {2, 0, 1};
    sroa_check("sroa outcome 0", c, {sroa_point(c, 0.3, 1.7)}, 1, 1);
  }
  {
    const double inf = std::numeric_limits<double>::infinity();
    const double nan = std::numeric_limits<double>::quiet_NaN();
    SroaCase c;
    c.param_init = true;
    std::vector<std::vector<double>> points{sroa_point(c, 0.3, 1.7)};
    for (int k : {0, 2, 3})
      for (double bad : {inf, -inf, nan}) {
        std::vector<double> x = sroa_point(c, 0.3, 1.7);
        x[(size_t)(3 + k)] = bad;
        points.push_back(x);
      }
    points.push_back(sroa_point(c, 0.3, inf));
    points.push_back(sroa_point(c, 0.3, nan));
    // Both faults at once: the kernel checks the outcome first.
    c.choice = {5, 1};
    c.reward = {0.5, 1.0};
    std::vector<double> both = sroa_point(c, 0.3, 1.7);
    both[4] = inf;
    sroa_check("sroa outcome and logit", c, {both}, 1, 1);
    c.choice = SroaCase{}.choice;
    c.reward = SroaCase{}.reward;
    sroa_check("sroa nonfinite logits", c, points, 1, (int)points.size() - 1);
  }
}

// A reader that the pass does not write out (log_sum_exp, sum or softmax
// on every trial, a dot product after the loop) reads the Concat of the
// elements; a dot product on every trial becomes scalar products; an
// update in an If, whose other branch writes into the constant initial
// values, gives the If one result per element; a trial loop inside an
// outer loop, and a loop inside the trial that reads ev[k], read the
// scalars.
void test_sroa_shapes() {
  SroaCase c;
  c.lse = true;
  sroa_check("sroa log_sum_exp", c, {sroa_point(c, 0.3, 1.7)}, 1);
  for (int r = 0; r < 3; ++r) {
    c = SroaCase{};
    (r == 0 ? c.sum : r == 1 ? c.dot : c.softmax) = true;
    sroa_check(r == 0   ? "sroa sum"
               : r == 1 ? "sroa dot"
                        : "sroa softmax",
               c, {sroa_point(c, 0.3, 1.7), sroa_point(c, 0.8, -0.6)}, 1);
  }
  c = SroaCase{};
  c.branches = true;
  c.param_init = true;
  sroa_check("sroa branches", c,
             {sroa_point(c, 0.3, 1.7), sroa_point(c, 0.6, 0.4, 0.0, -2.0)}, 1);
  c = SroaCase{};
  c.outer = 3;
  c.nested_read = true;
  c.param_init = true;
  sroa_check("sroa nested", c, {sroa_point(c, 0.3, 1.7)}, 1);
}

// A vector that escapes the forms that the pass writes out stays a vector:
// one copied whole into another container, and two that trade places. So
// does one that the pass would make slower: a vector whose elements a loop
// sweeps (K - 1 Selects for each), and one that the trial loop reads and
// writes only element by element (a Select chain for each access, where the
// vector costs one). A vector whose elements are read and written only at
// constant indexes now scalarizes when all in-loop uses avoid Concat (e.g.
// inline categorical_logit). So does a vector longer than 8 stay a vector.
void test_sroa_escapes() {
  SroaCase c;
  c.sweep_read = true;
  sroa_check("sroa sweep", c, {sroa_point(c, 0.3, 1.7)}, 0);
  c = SroaCase{};
  c.categorical = false;
  sroa_check("sroa single elements", c, {sroa_point(c, 0.3, 1.7)}, 0);
  c = SroaCase{};
  c.escape_history = true;
  sroa_check("sroa escape into history", c, {sroa_point(c, 0.3, 1.7)}, 0);
  c = SroaCase{};
  c.escape_swap = true;
  sroa_check("sroa escape by swap", c, {sroa_point(c, 0.3, 1.7)}, 0);
  c = SroaCase{};
  c.const_index = true;
  sroa_check("sroa constant indexes", c, {sroa_point(c, 0.3, 1.7)}, 1);
  c = SroaCase{};
  c.K = 9;
  c.choice = {1, 9, 4, 6};
  c.reward = {0.5, -1.0, 2.0, 0.25};
  sroa_check("sroa K=9", c, {sroa_point(c, 0.3, 1.7)}, 0);
}

// The Bwd may compute integer ops again instead of saving their results,
// but only on scalars. An integer vector v, carried by a loop of two trips,
// is overwritten in place by v[0] = 1 at the end of each trip; a Bwd that
// recomputed from v would read the v of the last trip. With theta = [2, 3]:
// - sum(v == [0, 0] ? theta : [0, 0]) from v = [0, 0]: 5 + 3 = 8, gradient
//   [1, 2] (a recomputed comparison gives [0, 2]);
// - sum(theta[v + [0, 0]]) and sum(theta[v]) from v = [0, 1]: 5 + 6 = 11,
//   gradient [1, 3];
// - sum([10, 20][v] .* theta) from v = [0, 1]: 80 + 100 = 180, gradient
//   [30, 40].
void test_remat_cmp_overwritten_vector() {
  struct Shape {
    const char* name;
    std::vector<int32_t> v0;
    double lp, g0, g1;
  };
  const Shape shapes[] = {{"cmp", {0, 0}, 8, 1, 2},
                          {"gather v + 0", {0, 1}, 11, 1, 3},
                          {"gather v", {0, 1}, 11, 1, 3},
                          {"table gather", {0, 1}, 180, 30, 40}};
  for (int s = 0; s < 4; ++s)
    for (const bool joint : {false, true}) {
      const Shape& sh = shapes[s];
      const std::string name =
          std::string("remat ") + sh.name + (joint ? " joint" : " fwd/bwd");
      AdOptions opt;
      opt.joint = joint;
      auto M = make(
          [&](Builder& b) {
            const ValueId th = b.param(Type::vec(2));
            // An immutable table outside the loop, which the Bwd may read
            // again.
            const ValueId table = b.constant_vec({10.0, 20.0});
            b.for_loop(
                b.constant_i32(0), b.constant_i32(1), {b.constant_ivec(sh.v0)},
                [&](ValueId, const std::vector<ValueId>& cv) {
                  const ValueId v = cv[0];
                  const ValueId zeros = b.constant_ivec({0, 0});
                  ValueId picked;
                  if (s == 0)
                    picked = b.select(b.cmp(CmpOp::Eq, v, zeros), th,
                                      b.constant_vec({0.0, 0.0}));
                  else if (s == 1)
                    picked = b.gather(th, b.binary(BinaryOp::IAdd, v, zeros));
                  else if (s == 2)
                    picked = b.gather(th, v);
                  else
                    picked = b.binary(BinaryOp::Mul, b.gather(table, v), th);
                  b.target_add(b.reduce(ReduceOp::Sum, picked));
                  return std::vector<ValueId>{
                      b.insert(v, {b.constant_i32(0)}, b.constant_i32(1))};
                });
          },
          opt);
      VerifyError err;
      expect_true(name + ": verifies (" + err.message + ")",
                  verify_module(M->m, IrStage::Core, &err));
      auto r = runner(*M);
      const std::vector<double> x{2.0, 3.0};
      std::vector<double> g(2, 0.0);
      double lp = 0.0;
      if (M->ad.fwdbwd_fn != kNone) {
        lp = r->gradient(x.data(), 1.0, g.data());
      } else {
        lp = r->forward(x.data());
        r->backward(g.data());
      }
      expect_eq(name + ": lp", lp, sh.lp);
      expect_eq(name + ": grad[0]", g[0], sh.g0);
      expect_eq(name + ": grad[1]", g[1], sh.g1);
    }
}

// An index read from real data truncates toward zero. With
// idx = ToI32(x[t]) - 1 and x = [0.5, 1.5], idx is -1 and then 0, so the
// first read of a 2-element vector is out of range and the pass must keep
// its check (rounding 0.5 up and 1.5 down would prove [0, 0]). Each case
// lists x, the offset subtracted, and whether the program throws.
void test_sroa_truncated_index() {
  struct Case {
    std::vector<double> x;
    int32_t off;
    bool throws;
  };
  const Case cases[] = {
      {{0.5, 1.5}, 1, true},     // indexes -1, 0
      {{1.5, 2.5}, 1, false},    // 0, 1
      {{2.5, 1.5}, 0, true},     // 2, 1
      {{-0.5, 1.5}, 0, false},   // 0, 1
      {{-1.5, 0.5}, 0, true},    // -1, 0
      {{0.75, -0.75}, 0, false}  // 0, 0
  };
  // Extracts left after the pass, for the cases whose indexes it proves
  // (all the same program) and those it keeps checked.
  int proved = -1, checked = -1;
  for (const Case& k : cases) {
    std::string name = "sroa truncated index x=[";
    for (double v : k.x) name += std::to_string(v) + " ";
    name += "] - " + std::to_string(k.off);
    SroaProg p;
    Builder b(p.m);
    p.fn = b.begin_function(FunctionRole::LogProb);
    p.n_params = 1;
    const ValueId th = b.param(Type::vec(1));
    const ValueId rate = b.extract(th, {b.constant_i32(0)});
    const ValueId xs = b.constant_vec(k.x);
    const std::vector<ValueId> fin = b.for_loop(
        b.constant_i32(0), b.constant_i32((int32_t)k.x.size() - 1),
        {b.constant_vec({0.25, -0.5})},
        [&](ValueId t, const std::vector<ValueId>& cv) {
          const ValueId ev = cv[0];
          const ValueId idx = b.binary(
              BinaryOp::ISub, b.cast(CastOp::ToI32, b.extract(xs, {t})),
              b.constant_i32(k.off));
          b.target_add(b.reduce(ReduceOp::LogSumExp, ev));
          const ValueId old = b.extract(ev, {idx});
          return std::vector<ValueId>{
              b.insert(ev, {idx}, b.binary(BinaryOp::Add, old, rate))};
        });
    b.target_add(b.reduce(ReduceOp::Sum, fin[0]));
    SroaProg after = p;
    expect_eq(name + ": vectors replaced",
              pass_sroa_small_vectors(after.m, after.fn), 1);
    VerifyError err;
    expect_true(
        name + ": verifies (" + err.message + ")",
        verify_function(after.m, FuncId{after.fn}, IrStage::High, &err));
    auto a = sroa_run(p, false);
    auto c = sroa_run(after, false);
    const std::vector<double> x{0.3};
    const SroaOutcome want = sroa_eval(*a, x);
    const SroaOutcome got = sroa_eval(*c, x);
    expect_eq(name + ": throws", !want.error.empty(), k.throws);
    sroa_compare(name, got, want, 1e-12);
    const int extracts =
        count_kind(after.m, after.m.functions[after.fn].body, OpKind::Extract);
    int& seen = k.throws ? checked : proved;
    if (seen < 0) seen = extracts;
    expect_eq(name + ": Extracts", extracts, seen);
  }
  expect_true("sroa truncated index: an unproved index keeps its check",
              checked > proved);
}

void test_local_short_lse_block() {
  // Loop-local array[K] real (K=2, 5, 8) filled by an inner static For loop
  // and reduced by log_sum_exp inside a rolled outer For loop with colliding
  // indirect gathers/scatters. Verify:
  //   1. pass_sroa_small_vectors eliminates the inner loop and LSE Reduce.
  //   2. build_reverse_ad + lower_to_core lowers the outer loop to kForBlock.
  //   3. Rewritten VM and JIT match unrewritten oracle bit-identically on
  //      finite inputs (including colliding scatter indices).
  //   4. Non-finite lanes (all -Inf, mixed -Inf/finite, +Inf, NaN) produce
  //      exact values and zero adjoints (no NaN from (-Inf) - (-Inf)).
  const double inf = std::numeric_limits<double>::infinity();
  const double nan = std::numeric_limits<double>::quiet_NaN();
  auto lse_bits = [](double v) {
    uint64_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    return u;
  };
  for (int64_t K : {int64_t{2}, int64_t{5}, int64_t{8}}) {
    constexpr int64_t N = 73;  // full 64-lane tile + 9-lane tail
    constexpr int64_t G1 = 5;
    constexpr int64_t G2 = 7;
    std::vector<double> idx1(N), idx2(N);
    for (int64_t n = 0; n < N; ++n) {
      idx1[(size_t)n] = (double)(n % G1);
      idx2[(size_t)n] = (double)((n * 3) % G2);
    }
    SroaProg p;
    Builder b(p.m);
    p.fn = b.begin_function(FunctionRole::LogProb);
    p.n_params = (size_t)(G1 + G2);
    const ValueId a = b.param(Type::vec(G1));
    const ValueId c = b.param(Type::vec(G2));
    const ValueId i1s = b.constant_vec(idx1);
    const ValueId i2s = b.constant_vec(idx2);
    const ValueId zvec = b.constant_vec(std::vector<double>((size_t)K, 0.0));
    b.for_loop(
        b.constant_i32(0), b.constant_i32((int32_t)(N - 1)), {},
        [&](ValueId n, const std::vector<ValueId>&) {
          const ValueId g1 = b.cast(CastOp::ToI32, b.extract(i1s, {n}));
          const ValueId g2 = b.cast(CastOp::ToI32, b.extract(i2s, {n}));
          const ValueId av = b.extract(a, {g1});
          const ValueId cv = b.extract(c, {g2});
          const std::vector<ValueId> gamma = b.for_loop(
              b.constant_i32(0), b.constant_i32((int32_t)(K - 1)), {zvec},
              [&](ValueId k, const std::vector<ValueId>& cur) {
                const ValueId kd = b.cast(CastOp::ToF64, k);
                const ValueId w1 =
                    b.binary(BinaryOp::Add, b.constant(0.1),
                             b.binary(BinaryOp::Mul, kd, b.constant(0.07)));
                const ValueId t = b.binary(
                    BinaryOp::Add, b.binary(BinaryOp::Mul, av, w1),
                    b.binary(BinaryOp::Sub, cv,
                             b.binary(BinaryOp::Mul, kd, b.constant(0.13))));
                return std::vector<ValueId>{b.insert(cur[0], {k}, t)};
              });
          b.target_add(b.reduce(ReduceOp::LogSumExp, gamma[0]));
          return std::vector<ValueId>{};
        });

    SroaProg after = p;
    const std::string tag = "local_short_lse K=" + std::to_string(K);
    expect_eq(tag + ": rewritten", pass_sroa_small_vectors(after.m, after.fn),
              1);
    VerifyError err;
    expect_true(
        tag + ": verifies (" + err.message + ")",
        verify_function(after.m, FuncId{after.fn}, IrStage::High, &err));
    int inner_fors = 0, lse_reduces = 0, block_fors = 0;
    for (OpId oi : after.m.region(after.m.functions[after.fn].body).ops) {
      const Op op = after.m.op(oi);
      if (op.kind == OpKind::For) {
        if (op.law & kForBlock) ++block_fors;
        for (OpId boi : after.m.region(op, 0).ops) {
          const Op bop = after.m.op(boi);
          if (bop.kind == OpKind::For) ++inner_fors;
          if (bop.kind == OpKind::Reduce &&
              (ReduceOp)bop.sub == ReduceOp::LogSumExp)
            ++lse_reduces;
        }
      }
    }
    expect_eq(tag + ": inner For eliminated", inner_fors, 0);
    expect_eq(tag + ": Reduce(LSE) eliminated", lse_reduces, 0);
    expect_true(tag + ": outer marked kForBlock", block_fors >= 1);

    auto oracle = sroa_run(p, false);
    auto vm = sroa_run(after, false);
    auto jit = sroa_run(after, true);
    const uint32_t check_fn =
        vm->ad.fwdbwd_fn != kNone ? vm->ad.fwdbwd_fn : vm->ad.fwd_fn;
    int ad_block_fors = 0;
    for (OpId oi : vm->m->region(vm->m->functions[check_fn].body).ops) {
      const Op op = vm->m->op(oi);
      if (op.kind == OpKind::For && (op.law & kForBlock)) ++ad_block_fors;
    }
    expect_true(tag + ": lowered AD fn has kForBlock", ad_block_fors >= 1);

    std::vector<double> x((size_t)(G1 + G2));
    for (int64_t i = 0; i < G1; ++i) x[(size_t)i] = -0.7 + 0.35 * (double)i;
    for (int64_t i = 0; i < G2; ++i)
      x[(size_t)(G1 + i)] = 0.4 - 0.25 * (double)i;
    const SroaOutcome want = sroa_eval(*oracle, x);
    const SroaOutcome got_vm = sroa_eval(*vm, x);
    const SroaOutcome got_jit = sroa_eval(*jit, x);
    sroa_compare(tag + " finite vm", got_vm, want, 1e-12);
    if (jit->native) {
      expect_eq(tag + " jit lp bit-eq", lse_bits(got_jit.lp),
                lse_bits(got_vm.lp));
      for (size_t i = 0; i < x.size(); ++i)
        expect_eq(tag + " jit grad[" + std::to_string(i) + "] bit-eq",
                  lse_bits(got_jit.grad[i]), lse_bits(got_vm.grad[i]));
    }
  }

  // Non-finite edge cases: all -Inf, mixed -Inf/finite, +Inf, NaN.
  {
    constexpr int64_t K = 5;
    constexpr int64_t N = 12;
    SroaProg p;
    Builder b(p.m);
    p.fn = b.begin_function(FunctionRole::LogProb);
    p.n_params = (size_t)K;
    const ValueId th = b.param(Type::vec(K));
    const ValueId zvec = b.constant_vec(std::vector<double>((size_t)K, 0.0));
    b.for_loop(b.constant_i32(0), b.constant_i32((int32_t)(N - 1)), {},
               [&](ValueId, const std::vector<ValueId>&) {
                 const std::vector<ValueId> gamma = b.for_loop(
                     b.constant_i32(0), b.constant_i32((int32_t)(K - 1)),
                     {zvec}, [&](ValueId k, const std::vector<ValueId>& cur) {
                       return std::vector<ValueId>{
                           b.insert(cur[0], {k}, b.extract(th, {k}))};
                     });
                 b.target_add(b.reduce(ReduceOp::LogSumExp, gamma[0]));
                 return std::vector<ValueId>{};
               });
    SroaProg after = p;
    expect_eq("local_short_lse nf: rewritten",
              pass_sroa_small_vectors(after.m, after.fn), 1);
    auto vm = sroa_run(after, false);
    auto jit = sroa_run(after, true);

    const std::vector<std::pair<const char*, std::vector<double>>> cases = {
        {"all_neginf", {-inf, -inf, -inf, -inf, -inf}},
        {"mixed_neginf", {-inf, 0.5, -inf, 1.5, -inf}},
        {"posinf", {0.0, inf, -1.0, 2.0, -inf}},
        {"nan_first", {nan, 0.0, 1.0, 2.0, 3.0}},
        {"nan_mid", {0.0, 1.0, nan, 2.0, 3.0}},
        {"nan_first_posinf", {nan, inf, -1.0, 2.0, -inf}},
        {"nan_first_all_neginf", {nan, -inf, -inf, -inf, -inf}},
        {"nan_mid_posinf", {0.0, inf, nan, 2.0, -inf}},
    };
    for (const auto& [name, x] : cases) {
      const SroaOutcome got_vm = sroa_eval(*vm, x);
      const SroaOutcome got_jit = sroa_eval(*jit, x);
      const std::string tag = std::string("local_short_lse nf ") + name;
      if (std::string(name) == "all_neginf") {
        expect_eq(tag + " vm lp", got_vm.lp, -inf);
        for (size_t i = 0; i < K; ++i)
          expect_eq(tag + " vm grad0", got_vm.grad[i], 0.0);
        if (jit->native) {
          expect_eq(tag + " jit lp", got_jit.lp, -inf);
          for (size_t i = 0; i < K; ++i)
            expect_eq(tag + " jit grad0", got_jit.grad[i], 0.0);
        }
      } else if (std::string(name) == "mixed_neginf") {
        const double want_lp =
            (double)N * std::log(std::exp(0.5) + std::exp(1.5));
        expect_true(tag + " vm lp finite", std::isfinite(got_vm.lp));
        expect_true(tag + " vm lp close",
                    sroa_close(got_vm.lp, want_lp, 1e-12));
        expect_eq(tag + " vm grad[0]", got_vm.grad[0], 0.0);
        expect_eq(tag + " vm grad[2]", got_vm.grad[2], 0.0);
        expect_eq(tag + " vm grad[4]", got_vm.grad[4], 0.0);
        if (jit->native) {
          expect_eq(tag + " jit lp bit-eq", lse_bits(got_jit.lp),
                    lse_bits(got_vm.lp));
          for (size_t i = 0; i < K; ++i)
            expect_eq(tag + " jit grad bit-eq", lse_bits(got_jit.grad[i]),
                      lse_bits(got_vm.grad[i]));
        }
      } else if (std::string(name) == "posinf") {
        expect_eq(tag + " vm lp", got_vm.lp, inf);
        for (size_t i = 0; i < K; ++i)
          expect_eq(tag + " vm grad0", got_vm.grad[i], 0.0);
        if (jit->native) {
          expect_eq(tag + " jit lp", got_jit.lp, inf);
          for (size_t i = 0; i < K; ++i)
            expect_eq(tag + " jit grad0", got_jit.grad[i], 0.0);
        }
      } else {
        expect_true(tag + " vm lp nan", std::isnan(got_vm.lp));
        for (size_t i = 0; i < K; ++i)
          expect_true(tag + " vm grad[" + std::to_string(i) + "] nan",
                      std::isnan(got_vm.grad[i]));
        if (jit->native) {
          expect_true(tag + " jit lp nan", std::isnan(got_jit.lp));
          for (size_t i = 0; i < K; ++i)
            expect_true(tag + " jit grad[" + std::to_string(i) + "] nan",
                        std::isnan(got_jit.grad[i]));
        }
      }
    }
  }

  // K=2 non-finite NaN gradient propagation (BinaryOp::LogSumExp path).
  {
    constexpr int64_t K = 2;
    constexpr int64_t N = 6;
    SroaProg p;
    Builder b(p.m);
    p.fn = b.begin_function(FunctionRole::LogProb);
    p.n_params = (size_t)K;
    const ValueId th = b.param(Type::vec(K));
    const ValueId zvec = b.constant_vec(std::vector<double>((size_t)K, 0.0));
    b.for_loop(b.constant_i32(0), b.constant_i32((int32_t)(N - 1)), {},
               [&](ValueId, const std::vector<ValueId>&) {
                 const std::vector<ValueId> gamma = b.for_loop(
                     b.constant_i32(0), b.constant_i32((int32_t)(K - 1)),
                     {zvec}, [&](ValueId k, const std::vector<ValueId>& cur) {
                       return std::vector<ValueId>{
                           b.insert(cur[0], {k}, b.extract(th, {k}))};
                     });
                 b.target_add(b.reduce(ReduceOp::LogSumExp, gamma[0]));
                 return std::vector<ValueId>{};
               });
    SroaProg after = p;
    expect_eq("local_short_lse k2 nf: rewritten",
              pass_sroa_small_vectors(after.m, after.fn), 1);
    auto vm = sroa_run(after, false);
    auto jit = sroa_run(after, true);
    const std::vector<std::pair<const char*, std::vector<double>>> cases = {
        {"nan_first", {nan, 1.0}},   {"nan_second", {1.0, nan}},
        {"nan_posinf", {nan, inf}},  {"posinf_nan", {inf, nan}},
        {"nan_neginf", {nan, -inf}},
    };
    for (const auto& [name, x] : cases) {
      const SroaOutcome got_vm = sroa_eval(*vm, x);
      const SroaOutcome got_jit = sroa_eval(*jit, x);
      const std::string tag = std::string("local_short_lse k2 nf ") + name;
      expect_true(tag + " vm lp nan", std::isnan(got_vm.lp));
      for (size_t i = 0; i < K; ++i)
        expect_true(tag + " vm grad[" + std::to_string(i) + "] nan",
                    std::isnan(got_vm.grad[i]));
      if (jit->native) {
        expect_true(tag + " jit lp nan", std::isnan(got_jit.lp));
        for (size_t i = 0; i < K; ++i)
          expect_true(tag + " jit grad[" + std::to_string(i) + "] nan",
                      std::isnan(got_jit.grad[i]));
      }
    }
  }

  // Regression: hoisting Unary(Log, Extract(simplex_base, idx)) must NOT
  // differentiate unvisited zero simplex entries (OP_LOGV backward would
  // compute 0.0 / 0.0 = NaN and propagate NaN through the simplex pullback).
  // Reproducer: 3-element simplex, unconstrained {1000, 0} -> {1, 0, 0},
  // 20 iterations accessing only element 0 (via data array so the used-mask
  // pre-loop is exercised, plus partial coverage {0, 2, ...}).
  for (int pattern = 0; pattern < 2; ++pattern) {
    constexpr int64_t K = 3;
    constexpr int64_t N = 20;
    std::vector<double> idx(N);
    for (int64_t n = 0; n < N; ++n)
      idx[(size_t)n] = (pattern == 0) ? 0.0 : (double)((n & 1) ? 2 : 0);
    SroaProg p;
    Builder b(p.m);
    p.fn = b.begin_function(FunctionRole::LogProb);
    p.n_params = (size_t)(K - 1);
    const ValueId raw = b.param(Type::vec(K - 1));
    KernelSite site;
    expect_true("simplex bind",
                bind_kernel_site(OP_CONSTRAIN_SIMPLEX, 0, {K - 1}, K, {1, 2, 3},
                                 nullptr, &site));
    const uint32_t sid = b.add_site(std::move(site));
    const auto sc = b.call_kernel(sid, {raw}, {Type::vec(K), Type::scalar()});
    const ValueId theta = sc[0];
    b.target_add(sc[1]);
    const ValueId is = b.constant_vec(idx);
    const ValueId zvec = b.constant_vec({0.0, 0.0});
    b.for_loop(b.constant_i32(0), b.constant_i32((int32_t)(N - 1)), {},
               [&](ValueId n, const std::vector<ValueId>&) {
                 const ValueId j = b.cast(CastOp::ToI32, b.extract(is, {n}));
                 const std::vector<ValueId> gamma = b.for_loop(
                     b.constant_i32(0), b.constant_i32(1), {zvec},
                     [&](ValueId k, const std::vector<ValueId>& cur) {
                       const ValueId kd = b.cast(CastOp::ToF64, k);
                       const ValueId lt =
                           b.unary(UnaryOp::Log, b.extract(theta, {j}));
                       const ValueId t = b.binary(
                           BinaryOp::Add, lt,
                           b.binary(BinaryOp::Mul, kd, b.constant(0.1)));
                       return std::vector<ValueId>{b.insert(cur[0], {k}, t)};
                     });
                 b.target_add(b.reduce(ReduceOp::LogSumExp, gamma[0]));
                 return std::vector<ValueId>{};
               });

    SroaProg after = p;
    // Shrink regions to capacity so m.regions.emplace_back() inside the
    // used-mask pre-loop builder forces reallocation (catches dangling refs
    // to m.region(body).ops under ASan).
    after.m.regions.shrink_to_fit();
    const std::string tag =
        "local_short_lse simplex unused p=" + std::to_string(pattern);
    expect_eq(tag + ": rewritten", pass_sroa_small_vectors(after.m, after.fn),
              1);
    VerifyError err;
    expect_true(
        tag + ": verifies (" + err.message + ")",
        verify_function(after.m, FuncId{after.fn}, IrStage::High, &err));

    auto oracle = sroa_run(p, false);
    auto vm = sroa_run(after, false);
    auto jit = sroa_run(after, true);
    const std::vector<double> x = {1000.0, 0.0};
    const SroaOutcome want = sroa_eval(*oracle, x);
    const SroaOutcome got_vm = sroa_eval(*vm, x);
    const SroaOutcome got_jit = sroa_eval(*jit, x);
    if (pattern == 0) {
      expect_true(tag + ": oracle finite", std::isfinite(want.lp));
      expect_true(tag + ": vm finite", std::isfinite(got_vm.lp));
      for (size_t i = 0; i < x.size(); ++i) {
        expect_true(tag + ": oracle grad finite", std::isfinite(want.grad[i]));
        expect_true(tag + ": vm grad finite", std::isfinite(got_vm.grad[i]));
        expect_true(tag + ": vm grad matches oracle",
                    sroa_close(got_vm.grad[i], want.grad[i], 1e-12));
        if (jit->native)
          expect_eq(tag + ": jit grad bit-eq", lse_bits(got_jit.grad[i]),
                    lse_bits(got_vm.grad[i]));
      }
      if (jit->native)
        expect_eq(tag + ": jit lp bit-eq", lse_bits(got_jit.lp),
                  lse_bits(got_vm.lp));
    } else {
      // Pattern 1 accesses element 2 (which is 0.0), so log(0) = -Inf matches
      // oracle while element 1 remains unvisited.
      expect_eq(tag + ": vm lp matches oracle", got_vm.lp, want.lp);
      if (jit->native)
        expect_eq(tag + ": jit lp matches vm", got_jit.lp, got_vm.lp);
    }
  }

  // Regression: K == 1 loop followed by elementwise op (gamma + offset) before
  // log_sum_exp must resolve the scalarized web operand before checking
  // len == 1, avoiding a dangling reference to the removed inner loop output.
  {
    constexpr int64_t N = 12;
    SroaProg p;
    Builder b(p.m);
    p.fn = b.begin_function(FunctionRole::LogProb);
    p.n_params = 2;
    const ValueId a = b.param(Type::scalar());
    const ValueId off = b.param(Type::scalar());
    // Emit a true rank-1 Type::vec(1) value (Builder::constant_vec({0.0})
    // decays length-1 vectors to Type::scalar()).
    const ValueId zvec = b.broadcast(b.constant(0.0), Type::vec(1));
    b.for_loop(b.constant_i32(0), b.constant_i32((int32_t)(N - 1)), {},
               [&](ValueId, const std::vector<ValueId>&) {
                 const std::vector<ValueId> gamma = b.for_loop(
                     b.constant_i32(0), b.constant_i32(0), {zvec},
                     [&](ValueId k, const std::vector<ValueId>& cur) {
                       return std::vector<ValueId>{b.insert(cur[0], {k}, a)};
                     });
                 const ValueId shifted = b.binary(BinaryOp::Add, gamma[0], off);
                 b.target_add(b.reduce(ReduceOp::LogSumExp, shifted));
                 return std::vector<ValueId>{};
               });
    SroaProg after = p;
    expect_eq("local_short_lse K=1 web: rewritten",
              pass_sroa_small_vectors(after.m, after.fn), 1);
    VerifyError err;
    expect_true(
        "local_short_lse K=1 web: verifies (" + err.message + ")",
        verify_function(after.m, FuncId{after.fn}, IrStage::High, &err));
    auto oracle = sroa_run(p, false);
    auto vm = sroa_run(after, false);
    auto jit = sroa_run(after, true);
    const std::vector<double> x = {0.75, -0.25};
    const SroaOutcome want = sroa_eval(*oracle, x);
    const SroaOutcome got_vm = sroa_eval(*vm, x);
    const SroaOutcome got_jit = sroa_eval(*jit, x);
    sroa_compare("local_short_lse K=1 web vm", got_vm, want, 1e-12);
    if (jit->native) {
      expect_eq("local_short_lse K=1 web jit lp bit-eq", lse_bits(got_jit.lp),
                lse_bits(got_vm.lp));
      for (size_t i = 0; i < x.size(); ++i)
        expect_eq("local_short_lse K=1 web jit grad bit-eq",
                  lse_bits(got_jit.grad[i]), lse_bits(got_vm.grad[i]));
    }
  }
}

namespace {
void run_wave2a_jit_vs_vm(const std::string& tag, Module& m, uint32_t fn_idx,
                          const std::vector<double>& pt, int64_t n_params) {
  std::vector<double> vi((size_t)m.n_vals, 0.0);
  const Function& fn = m.functions[fn_idx];
  size_t off = 0;
  for (size_t i = 0; i < fn.params.size(); ++i) {
    const ValueId p = fn.params[i];
    const int64_t sz = m.type(p).size();
    for (int64_t k = 0; k < sz; ++k)
      vi[(size_t)(m.val_offset[p.v] + k)] = pt[off++];
  }
  fill_consts(m, vi);
  std::vector<double> ai((size_t)std::max<int64_t>(1, fn.n_adj), 0.0);
  IrFrame fi;
  fi.vals = vi.data();
  fi.n_vals = m.n_vals;
  fi.adj = ai.data();
  fi.n_adj = fn.n_adj;
  fi.lp_adj = 1.0;
  fi.pool = m.pool.data();
  const uint64_t runs_before = interp_block_runs();
  expect_true(tag + " interp rc == 0", interpret(m, fn_idx, fi) == 0);
  expect_true(tag + " interp ran blocks", interp_block_runs() > runs_before);
  expect_true(tag + " interp lp finite", std::isfinite(fi.lp));

  if (jit_available()) {
    JitPolicy pol;
    pol.mode = JitMode::Force;
    JitEntries e;
    e.fwd = fn_idx;
    auto code = JitRunner::compile(m, e, pol, tag.c_str());
    expect_true(tag + " JIT compiles", code && code->compiled());
    std::vector<double> vj = vi;
    std::vector<double> aj((size_t)std::max<int64_t>(1, fn.n_adj), 0.0);
    IrFrame fj;
    fj.vals = vj.data();
    fj.n_vals = m.n_vals;
    fj.adj = aj.data();
    fj.n_adj = fn.n_adj;
    fj.lp_adj = 1.0;
    fj.pool = m.pool.data();
    expect_true(tag + " JIT rc == 0", code->run(m, fn_idx, fj) == 0);
    expect_true(tag + " lp bits VM == JIT", same_bits(fi.lp, fj.lp));
    for (int64_t k = 0; k < n_params; ++k) {
      if (!same_bits(ai[(size_t)k], aj[(size_t)k])) {
        std::printf("  %s adj[%lld]: vm=%.17g jit=%.17g\n", tag.c_str(),
                    (long long)k, ai[(size_t)k], aj[(size_t)k]);
        expect_true(tag + " adj[" + std::to_string(k) + "] bits VM == JIT",
                    false);
        break;
      }
    }
  }
}

void emit_normal_lpdf(Builder& b, ValueId y, ValueId mu, ValueId sigma) {
  const ValueId z =
      b.binary(BinaryOp::Div, b.binary(BinaryOp::Sub, y, mu), sigma);
  const ValueId ls = b.unary(UnaryOp::Log, sigma);
  const ValueId half_z2 =
      b.binary(BinaryOp::Mul, b.constant(-0.5), b.unary(UnaryOp::Square, z));
  b.target_add(b.binary(BinaryOp::Sub, half_z2, ls));
}
}  // namespace

// Multi-run fuse_chunk: lgamma callout inside a normal_lpdf loop.
void test_wave2a_multirun_lgamma_normal() {
  constexpr int N = 200;
  auto M = make(
      [&](Builder& b) {
        const ValueId a = b.param(Type::scalar());
        const ValueId sigma = b.param(Type::scalar());
        const ValueId x = b.param(Type::vec(N));
        const ValueId y = b.param(Type::vec(N));
        b.for_loop(b.constant_i32(0), b.constant_i32(N - 1), {},
                   [&](ValueId iv, const std::vector<ValueId>&) {
                     const ValueId xi = b.extract(x, {iv});
                     const ValueId yi = b.extract(y, {iv});
                     const ValueId s = b.unary(UnaryOp::Lgamma,
                                               b.binary(BinaryOp::Add, xi, a));
                     emit_normal_lpdf(b, yi, s, sigma);
                     return std::vector<ValueId>{};
                   });
        Module& m = b.module();
        for (OpId oi : m.region(m.functions.back().body).ops)
          if (m.op(oi).kind == OpKind::For) m.or_op_law(oi, kForBlock);
      },
      [] {
        AdOptions o;
        o.joint = true;
        return o;
      }());
  mark_chunk_reduce_loops(M->m, M->ad.fwdbwd_fn);
  bool chunk = false;
  const Function& fb = M->m.functions[M->ad.fwdbwd_fn];
  for (OpId oi : M->m.region(fb.body).ops)
    chunk |= M->m.op(oi).kind == OpKind::For &&
             (M->m.op(oi).law & kForChunkReduce) != 0;
  expect_true("wave2a_multirun is chunk-reduce", chunk);

  std::vector<double> pt{1.5, 0.75};
  for (int k = 0; k < N; ++k) pt.push_back(0.5 + 0.03 * k);
  for (int k = 0; k < N; ++k) pt.push_back(-0.2 + 0.05 * std::sin(0.3 * k));
  auto r = runner(*M);
  check_fd("wave2a_multirun fd", *r, pt, 1e-6);
  run_wave2a_jit_vs_vm("wave2a_multirun_lgamma_normal", M->m, M->ad.fwdbwd_fn,
                       pt, 2);
}

// Partial chunk_acc_room spilling: 7-parameter regression loop exceeds
// AArch64's vector register budget but keeps fuse_chunk active.
void test_wave2a_partial_chunk_acc_spill() {
  for (const int N : {135, 256}) {
    auto M = make(
        [&](Builder& b) {
          const ValueId a = b.param(Type::scalar());
          const ValueId b1 = b.param(Type::scalar());
          const ValueId c = b.param(Type::scalar());
          const ValueId d = b.param(Type::scalar());
          const ValueId e = b.param(Type::scalar());
          const ValueId f = b.param(Type::scalar());
          const ValueId g = b.param(Type::scalar());
          const ValueId sigma = b.param(Type::scalar());
          const ValueId x1 = b.param(Type::vec(N));
          const ValueId x2 = b.param(Type::vec(N));
          const ValueId x3 = b.param(Type::vec(N));
          const ValueId x4 = b.param(Type::vec(N));
          const ValueId x5 = b.param(Type::vec(N));
          const ValueId x6 = b.param(Type::vec(N));
          const ValueId y = b.param(Type::vec(N));
          b.for_loop(b.constant_i32(0), b.constant_i32(N - 1), {},
                     [&](ValueId iv, const std::vector<ValueId>&) {
                       ValueId eta = a;
                       const auto add_term = [&](ValueId coef, ValueId x) {
                         eta = b.binary(
                             BinaryOp::Add, eta,
                             b.binary(BinaryOp::Mul, coef, b.extract(x, {iv})));
                       };
                       add_term(b1, x1);
                       add_term(c, x2);
                       add_term(d, x3);
                       add_term(e, x4);
                       add_term(f, x5);
                       add_term(g, x6);
                       emit_normal_lpdf(b, b.extract(y, {iv}), eta, sigma);
                       return std::vector<ValueId>{};
                     });
          Module& m = b.module();
          for (OpId oi : m.region(m.functions.back().body).ops)
            if (m.op(oi).kind == OpKind::For) m.or_op_law(oi, kForBlock);
        },
        [] {
          AdOptions o;
          o.joint = true;
          return o;
        }());
    mark_chunk_reduce_loops(M->m, M->ad.fwdbwd_fn);
    std::vector<double> pt{0.2, -0.3, 0.4, -0.1, 0.5, -0.2, 0.15, 1.2};
    for (int col = 0; col < 7; ++col)
      for (int k = 0; k < N; ++k) pt.push_back(std::sin(0.13 * k + 0.7 * col));
    run_wave2a_jit_vs_vm("wave2a_7param_N" + std::to_string(N), M->m,
                         M->ad.fwdbwd_fn, pt, 8);
  }
}

// Per-op conflict scatter commit: Bradley-Terry pairwise comparisons with
// colliding i[n] == j[m] across lanes (plus a disjoint scatter b[n]).
void test_wave2a_bradley_terry_pairwise() {
  constexpr int N = 192, K = 11;
  std::vector<double> iv(N), jv(N);
  for (int n = 0; n < N; ++n) {
    iv[n] = (n * 5) % K;
    jv[n] = (n * 3 + 1) % K;
  }
  auto M = make(
      [&](Builder& b) {
        const ValueId a = b.param(Type::vec(K));
        const ValueId s = b.param(Type::scalar());
        const ValueId b_off = b.param(Type::vec(N));
        const ValueId y = b.param(Type::vec(N));
        const ValueId it = b.constant_vec(iv);
        const ValueId jt = b.constant_vec(jv);
        b.for_loop(b.constant_i32(0), b.constant_i32(N - 1), {},
                   [&](ValueId n, const std::vector<ValueId>&) {
                     const ValueId ai = b.extract(a, {b.extract(it, {n})});
                     const ValueId aj = b.extract(a, {b.extract(jt, {n})});
                     const ValueId bn = b.extract(b_off, {n});
                     const ValueId yn = b.extract(y, {n});
                     const ValueId mu = b.binary(
                         BinaryOp::Add, b.binary(BinaryOp::Sub, ai, aj), bn);
                     emit_normal_lpdf(b, yn, mu, s);
                     return std::vector<ValueId>{};
                   });
        Module& m = b.module();
        for (OpId oi : m.region(m.functions.back().body).ops)
          if (m.op(oi).kind == OpKind::For) m.or_op_law(oi, kForBlock);
      },
      [] {
        AdOptions o;
        o.joint = true;
        return o;
      }());
  mark_chunk_reduce_loops(M->m, M->ad.fwdbwd_fn);
  bool chunk = false;
  const Function& fb = M->m.functions[M->ad.fwdbwd_fn];
  for (OpId oi : M->m.region(fb.body).ops)
    chunk |= M->m.op(oi).kind == OpKind::For &&
             (M->m.op(oi).law & kForChunkReduce) != 0;
  expect_true("wave2a_bradley_terry is chunk-reduce", chunk);

  std::vector<double> pt;
  for (int k = 0; k < K; ++k) pt.push_back(0.2 * std::sin(0.5 * k));
  pt.push_back(0.9);  // s
  for (int n = 0; n < N; ++n) pt.push_back(0.05 * std::cos(0.2 * n));
  for (int n = 0; n < N; ++n) pt.push_back(0.3 * std::sin(0.4 * n));
  auto r = runner(*M);
  check_fd("wave2a_bradley_terry fd", *r, pt, 1e-6);
  run_wave2a_jit_vs_vm("wave2a_bradley_terry", M->m, M->ad.fwdbwd_fn, pt,
                       K + 1 + N);
}

// Order-independent seen_direct_outer: AdjAccum::Index followed by CheckIndex,
// CastOp::ToI32, Extract, and a second AdjAccum::Index still plans kForBlock.
void test_wave2a_order_independent_outer() {
  constexpr int N = 128, K = 16;
  Module m;
  Builder b(m);
  const uint32_t fn_idx = b.begin_function(FunctionRole::LogProb);
  const ValueId a = b.param(Type::vec(K));
  const ValueId b_vec = b.param(Type::vec(K));
  const ValueId g1 = b.param(Type::vec(N));
  const ValueId g2 = b.param(Type::vec(N));
  const ValueId y = b.param(Type::vec(N));
  b.for_loop(b.constant_i32(0), b.constant_i32(N - 1), {},
             [&](ValueId iv, const std::vector<ValueId>&) {
               const ValueId yi = b.extract(y, {iv});
               const ValueId i1 = b.extract(g1, {iv});
               b.emit(OpKind::AdjAccum, (uint16_t)AdjMode::Index, {a, yi, i1},
                      {}, 0, 0, kEffect);
               // Extract + CheckIndex + CastOp::ToI32 + second Index AFTER
               // the first AdjAccum::Index (previously rejected!).
               const ValueId i2_raw = b.extract(g2, {iv});
               const ValueId i2_1b = b.emit1(OpKind::CheckIndex, 0, {i2_raw},
                                             Type::scalar(), (uint32_t)K);
               const ValueId i2_i32 = b.cast(CastOp::ToI32, i2_1b);
               const ValueId i2 =
                   b.binary(BinaryOp::ISub, i2_i32, b.constant_i32(1));
               b.emit(OpKind::AdjAccum, (uint16_t)AdjMode::Index,
                      {b_vec, yi, i2}, {}, 0, 0, kEffect);
               b.target_add(yi);
               return std::vector<ValueId>{};
             });
  for (OpId oi : m.region(m.functions[fn_idx].body).ops)
    if (m.op(oi).kind == OpKind::For) m.or_op_law(oi, kForBlock);
  Function& fn = m.functions[fn_idx];
  fn.val_to_adj_cell.assign(m.types.size(), kNone);
  fn.val_to_adj_cell[a.v] = 0;
  fn.val_to_adj_cell[b_vec.v] = 1;
  fn.adj_cell_offset = {0, K};
  fn.n_adj_cells = 2;
  fn.n_adj = 2 * K;
  layout_values(m);

  OpId loop_oi;
  for (OpId oi : m.region(fn.body).ops)
    if (m.op(oi).kind == OpKind::For) loop_oi = oi;
  expect_true("wave2a_order_independent plan_block_loop == true",
              plan_block_loop(m, fn, m.op(loop_oi).first_region));
  mark_chunk_reduce_loops(m, fn_idx);

  std::vector<double> pt(2 * K, 0.0);
  for (int n = 0; n < N; ++n) pt.push_back((double)((n * 3) % K));  // g1 (0-b)
  for (int n = 0; n < N; ++n)
    pt.push_back((double)(((n * 5) % K) + 1));  // g2 (1-b)
  for (int n = 0; n < N; ++n) pt.push_back(0.1 + 0.02 * n);
  run_wave2a_jit_vs_vm("wave2a_order_independent_outer", m, fn_idx, pt, 2 * K);
}

// 1-register uint64_t branch masks for active Ifs inside 64-lane kForBlock:
// hurdle/piecewise observation loop across mixed, all-true, all-false, and
// NaN/Inf boundary cases.
void test_wave2a_active_if_mask64() {
  constexpr int N = 140;
  auto M = make(
      [&](Builder& b) {
        const ValueId a = b.param(Type::scalar());
        const ValueId b_mu = b.param(Type::scalar());
        const ValueId s = b.param(Type::scalar());
        const ValueId theta = b.param(Type::scalar());
        const ValueId x = b.param(Type::vec(N));
        const ValueId y = b.param(Type::vec(N));
        b.for_loop(b.constant_i32(0), b.constant_i32(N - 1), {},
                   [&](ValueId iv, const std::vector<ValueId>&) {
                     const ValueId xi = b.extract(x, {iv});
                     const ValueId yi = b.extract(y, {iv});
                     const ValueId cond = b.cmp(CmpOp::Gt, xi, theta);
                     b.if_else(
                         cond,
                         [&]() {
                           emit_normal_lpdf(b, yi, a, s);
                           return std::vector<ValueId>{};
                         },
                         [&]() {
                           emit_normal_lpdf(b, yi, b_mu, s);
                           return std::vector<ValueId>{};
                         });
                     return std::vector<ValueId>{};
                   });
        Module& m = b.module();
        for (OpId oi : m.region(m.functions.back().body).ops)
          if (m.op(oi).kind == OpKind::For) m.or_op_law(oi, kForBlock);
      },
      [] {
        AdOptions o;
        o.joint = true;
        return o;
      }());
  mark_chunk_reduce_loops(M->m, M->ad.fwdbwd_fn);
  const Function& fb = M->m.functions[M->ad.fwdbwd_fn];
  bool planned = false;
  for (OpId oi : M->m.region(fb.body).ops) {
    const ir::Op op = M->m.op(oi);
    if (op.kind == OpKind::For && (op.law & kForBlock))
      planned = planned || plan_block_loop(M->m, fb, op.first_region);
  }
  expect_true("wave2a_active_if plan_block_loop == true", planned);

  const double inf = std::numeric_limits<double>::infinity();
  const double nan = std::numeric_limits<double>::quiet_NaN();
  for (const int mode : {0, 1, 2, 3}) {
    // 0: mixed, 1: all-true, 2: all-false, 3: NaN/Inf boundary
    const double a_val = mode == 2 ? inf : 0.4;
    const double b_val = mode == 1 ? inf : -0.6;
    const double theta = mode == 1 ? -1e9 : (mode == 2 ? 1e9 : 0.0);
    std::vector<double> pt{a_val, b_val, 0.85, theta};
    for (int n = 0; n < N; ++n) {
      double xv = (n % 2 == 0) ? 1.0 : -1.0;
      if (mode == 3 && n == 5) xv = nan;   // NaN > theta is false -> else arm
      if (mode == 3 && n == 7) xv = 0.0;   // == theta is false -> else arm
      if (mode == 3 && n == 70) xv = inf;  // +Inf > theta is true -> then arm
      pt.push_back(xv);
    }
    for (int n = 0; n < N; ++n) pt.push_back(0.3 * std::sin(0.25 * n));
    run_wave2a_jit_vs_vm("wave2a_active_if_mode" + std::to_string(mode), M->m,
                         M->ad.fwdbwd_fn, pt, 3);
  }
}

// Regression: invariant throwing op (inv_Phi(p)) inside an active If arm
// must never be hoisted into p.inv_unary (unconditional setup).
void test_wave2a_active_if_inv_phi_invar() {
  constexpr int N = 128;
  auto M = make(
      [&](Builder& b) {
        const ValueId p = b.param(Type::scalar());
        const ValueId x = b.param(Type::vec(N));
        const ValueId zero = b.constant(0.0);
        b.for_loop(b.constant_i32(0), b.constant_i32(N - 1), {},
                   [&](ValueId iv, const std::vector<ValueId>&) {
                     const ValueId xi = b.extract(x, {iv});
                     const ValueId cond = b.cmp(CmpOp::Lt, xi, zero);
                     b.if_else(
                         cond,
                         [&]() {
                           const ValueId v = b.unary(UnaryOp::InvPhi, p);
                           b.target_add(v);
                           return std::vector<ValueId>{};
                         },
                         [&]() { return std::vector<ValueId>{}; });
                     return std::vector<ValueId>{};
                   });
        Module& m = b.module();
        for (OpId oi : m.region(m.functions.back().body).ops)
          if (m.op(oi).kind == OpKind::For) m.or_op_law(oi, kForBlock);
      },
      [] {
        AdOptions o;
        o.joint = true;
        return o;
      }());
  mark_chunk_reduce_loops(M->m, M->ad.fwdbwd_fn);
  const Function& fb = M->m.functions[M->ad.fwdbwd_fn];
  bool planned = false;
  for (OpId oi : M->m.region(fb.body).ops) {
    const ir::Op op = M->m.op(oi);
    if (op.kind == OpKind::For && (op.law & kForBlock))
      planned = planned || plan_block_loop(M->m, fb, op.first_region);
  }
  expect_true("wave2a_inv_phi_invar plan_block_loop == true", planned);

  // All x[i] > 0: inv_Phi(2.0) is never taken and must succeed.
  std::vector<double> pt{2.0};
  for (int i = 0; i < N; ++i) pt.push_back(1.0);
  run_wave2a_jit_vs_vm("wave2a_active_if_inv_phi_invar", M->m, M->ad.fwdbwd_fn,
                       pt, 1);

  // One x[i] < 0: inv_Phi(2.0) IS taken and must reject in both VM and JIT.
  std::vector<double> bad_pt = pt;
  bad_pt[1 + 65] = -1.0;
  std::vector<double> vi((size_t)M->m.n_vals, 0.0);
  size_t off = 0;
  for (size_t i = 0; i < fb.params.size(); ++i) {
    const ValueId pm = fb.params[i];
    const int64_t sz = M->m.type(pm).size();
    for (int64_t k = 0; k < sz; ++k)
      vi[(size_t)(M->m.val_offset[pm.v] + k)] = bad_pt[off++];
  }
  fill_consts(M->m, vi);
  std::vector<double> ai((size_t)std::max<int64_t>(1, fb.n_adj), 0.0);
  IrFrame fi;
  fi.vals = vi.data();
  fi.n_vals = M->m.n_vals;
  fi.adj = ai.data();
  fi.n_adj = fb.n_adj;
  fi.lp_adj = 1.0;
  fi.pool = M->m.pool.data();
  expect_true("wave2a_inv_phi_invar bad interp rejects",
              interpret(M->m, M->ad.fwdbwd_fn, fi) != 0);
  if (jit_available()) {
    JitPolicy pol;
    pol.mode = JitMode::Force;
    JitEntries e;
    e.fwd = M->ad.fwdbwd_fn;
    auto code = JitRunner::compile(M->m, e, pol, "wave2a_inv_phi_invar_bad");
    expect_true("wave2a_inv_phi_invar bad JIT compiles",
                code && code->compiled());
    std::vector<double> vj = vi;
    std::vector<double> aj((size_t)std::max<int64_t>(1, fb.n_adj), 0.0);
    IrFrame fj;
    fj.vals = vj.data();
    fj.n_vals = M->m.n_vals;
    fj.adj = aj.data();
    fj.n_adj = fb.n_adj;
    fj.lp_adj = 1.0;
    fj.pool = M->m.pool.data();
    expect_true("wave2a_inv_phi_invar bad JIT rejects",
                code->run(M->m, M->ad.fwdbwd_fn, fj) != 0);
  }
}

// Regression: throwing unary op (inv_Phi(x[i])) inside an active If arm must
// skip inactive lanes in BOTH full blocks and the tail (N=130, alternating
// x[i] = 0.5, 2.0).
void test_wave2a_active_if_inv_phi_mixed_tail() {
  constexpr int N = 130;
  auto M = make(
      [&](Builder& b) {
        const ValueId x = b.param(Type::vec(N));
        const ValueId one = b.constant(1.0);
        b.for_loop(b.constant_i32(0), b.constant_i32(N - 1), {},
                   [&](ValueId iv, const std::vector<ValueId>&) {
                     const ValueId xi = b.extract(x, {iv});
                     const ValueId cond = b.cmp(CmpOp::Lt, xi, one);
                     b.if_else(
                         cond,
                         [&]() {
                           const ValueId v = b.unary(UnaryOp::InvPhi, xi);
                           b.target_add(v);
                           return std::vector<ValueId>{};
                         },
                         [&]() {
                           b.target_add(one);
                           return std::vector<ValueId>{};
                         });
                     return std::vector<ValueId>{};
                   });
        Module& m = b.module();
        for (OpId oi : m.region(m.functions.back().body).ops)
          if (m.op(oi).kind == OpKind::For) m.or_op_law(oi, kForBlock);
      },
      [] {
        AdOptions o;
        o.joint = true;
        return o;
      }());
  mark_chunk_reduce_loops(M->m, M->ad.fwdbwd_fn);
  const Function& fb = M->m.functions[M->ad.fwdbwd_fn];
  bool planned = false;
  for (OpId oi : M->m.region(fb.body).ops) {
    const ir::Op op = M->m.op(oi);
    if (op.kind == OpKind::For && (op.law & kForBlock))
      planned = planned || plan_block_loop(M->m, fb, op.first_region);
  }
  expect_true("wave2a_inv_phi_mixed_tail plan_block_loop == true", planned);

  std::vector<double> pt;
  for (int i = 0; i < N; ++i) pt.push_back((i % 2 == 0) ? 0.5 : 2.0);
  run_wave2a_jit_vs_vm("wave2a_active_if_inv_phi_mixed_tail", M->m,
                       M->ad.fwdbwd_fn, pt, N);
}

// Regression: AdjAccum::Assign (emitted as K::Copy) into a body-local cell
// inside an active If arm must preserve inactive lanes in both VM and JIT.
void test_wave2a_active_if_assign_local_cell() {
  constexpr int N = 128;
  auto build = [&](bool block) {
    Module m;
    Builder b(m);
    const uint32_t fn_idx = b.begin_function(FunctionRole::LogProb);
    const ValueId x = b.param(Type::vec(N));
    const ValueId zero = b.constant(0.0);
    const ValueId two = b.constant(2.0);
    ValueId cell_v{};
    b.for_loop(b.constant_i32(0), b.constant_i32(N - 1), {},
               [&](ValueId iv, const std::vector<ValueId>&) {
                 const ValueId xi = b.extract(x, {iv});
                 cell_v = xi;
                 b.emit(OpKind::AdjZero, 0, {cell_v}, {}, 0, 0, kEffect);
                 const ValueId cond = b.cmp(CmpOp::Gt, xi, zero);
                 b.if_else(
                     cond,
                     [&]() {
                       b.emit(OpKind::AdjAccum, (uint16_t)AdjMode::Assign,
                              {cell_v, two}, {}, 0, 0, kEffect);
                       return std::vector<ValueId>{};
                     },
                     [&]() { return std::vector<ValueId>{}; });
                 const ValueId r =
                     b.emit1(OpKind::AdjRead, 0, {cell_v}, Type::scalar());
                 b.target_add(r);
                 return std::vector<ValueId>{};
               });
    if (block) {
      for (OpId oi : m.region(m.functions[fn_idx].body).ops)
        if (m.op(oi).kind == OpKind::For) m.or_op_law(oi, kForBlock);
    }
    Function& fn = m.functions[fn_idx];
    fn.val_to_adj_cell.assign(m.types.size(), kNone);
    fn.val_to_adj_cell[cell_v.v] = 0;
    fn.adj_cell_offset = {0};
    fn.n_adj_cells = 1;
    fn.n_adj = 1;
    layout_values(m);
    if (block) mark_chunk_reduce_loops(m, fn_idx);
    return std::make_pair(std::move(m), fn_idx);
  };

  auto [ms, fns] = build(false);
  auto [mb, fnb] = build(true);
  const Function& fb = mb.functions[fnb];
  bool planned = false;
  for (OpId oi : mb.region(fb.body).ops) {
    const ir::Op op = mb.op(oi);
    if (op.kind == OpKind::For && (op.law & kForBlock))
      planned = planned || plan_block_loop(mb, fb, op.first_region);
  }
  expect_true("wave2a_assign_local_cell plan_block_loop == true", planned);

  // Alternating +1, -1: 64 active lanes * 2.0 == 128.0.
  std::vector<double> pt;
  for (int i = 0; i < N; ++i) pt.push_back((i % 2 == 0) ? 1.0 : -1.0);

  // Scalar reference
  std::vector<double> vs((size_t)ms.n_vals, 0.0);
  const Function& fs = ms.functions[fns];
  for (int k = 0; k < N; ++k)
    vs[(size_t)(ms.val_offset[fs.params[0].v] + k)] = pt[(size_t)k];
  fill_consts(ms, vs);
  std::vector<double> as(1, 0.0);
  IrFrame frs;
  frs.vals = vs.data();
  frs.n_vals = ms.n_vals;
  frs.adj = as.data();
  frs.n_adj = 1;
  frs.lp_adj = 1.0;
  frs.pool = ms.pool.data();
  expect_true("wave2a_assign_local_cell scalar rc == 0",
              interpret(ms, fns, frs) == 0);
  expect_true("wave2a_assign_local_cell scalar == 128.0",
              same_bits(frs.lp, 128.0));

  // Blocked VM and JIT
  run_wave2a_jit_vs_vm("wave2a_active_if_assign_local_cell", mb, fnb, pt, 0);
  std::vector<double> vb((size_t)mb.n_vals, 0.0);
  for (int k = 0; k < N; ++k)
    vb[(size_t)(mb.val_offset[fb.params[0].v] + k)] = pt[(size_t)k];
  fill_consts(mb, vb);
  std::vector<double> ab(1, 0.0);
  IrFrame frb;
  frb.vals = vb.data();
  frb.n_vals = mb.n_vals;
  frb.adj = ab.data();
  frb.n_adj = 1;
  frb.lp_adj = 1.0;
  frb.pool = mb.pool.data();
  expect_true("wave2a_assign_local_cell blocked vm rc == 0",
              interpret(mb, fnb, frb) == 0);
  expect_true("wave2a_assign_local_cell blocked vm == scalar",
              same_bits(frb.lp, frs.lp));
}

void test_adj_div_inline_jit_parity() {
  if (!jit_available()) return;
  constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
  constexpr double kInf = std::numeric_limits<double>::infinity();
  const std::vector<double> vals_a = {0.0,   -0.0,   1.5, -2.25, 1e-200,
                                      1e200, 1e-310, 3.0, -4.0};
  const std::vector<double> vals_b = {2.0, -0.5, 1e200, 1e-200, 1e-310,
                                      0.0, 7.0,  kInf,  kNaN};
  const std::vector<double> vals_s = {1.0,  -2.0, 0.0,   -0.0,   3.5,
                                      -1.5, 0.25, 1e150, -1e-150};

  auto check_case = [&](const char* name, int64_t n, bool vec_a, bool vec_b,
                        bool act_a, bool act_b, uint8_t law, bool ow) {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const Type ta = vec_a ? Type::vec((int32_t)n) : Type::scalar();
    const Type tb = vec_b ? Type::vec((int32_t)n) : Type::scalar();
    const Type ts = Type::vec((int32_t)n);
    const ValueId va = b.param(ta);
    const ValueId vb = b.param(tb);
    const ValueId vy = b.binary(BinaryOp::Div, va, vb, law);
    const ValueId s = b.param(ts);
    const uint32_t aux = (uint32_t)BinaryOp::Div | (act_a ? (1u << 16) : 0u) |
                         (act_b ? (1u << 17) : 0u);
    b.emit(OpKind::AdjAccum, (uint16_t)AdjMode::BinaryRule,
           {va, vb, va, vb, vy, s}, {}, aux, law,
           ow ? kAdjOverwrite : uint8_t{0});
    b.set_results({vy});
    layout_values(m);

    Function& f = m.functions[fn];
    f.val_to_adj_cell.assign(m.types.size(), kNone);
    f.adj_cell_offset.clear();
    int64_t adj_off = 0;
    if (act_a) {
      f.val_to_adj_cell[va.v] = (uint32_t)f.adj_cell_offset.size();
      f.adj_cell_offset.push_back(adj_off);
      adj_off += ta.size();
    }
    if (act_b) {
      f.val_to_adj_cell[vb.v] = (uint32_t)f.adj_cell_offset.size();
      f.adj_cell_offset.push_back(adj_off);
      adj_off += tb.size();
    }
    f.n_adj = adj_off;

    JitPolicy pol;
    pol.mode = JitMode::Force;
    JitEntries e;
    e.fwd = fn;
    auto code = JitRunner::compile(m, e, pol, name);
    expect_true(name, code && code->compiled());
    if (!code || !code->compiled()) return;

    auto init_vals = [&](std::vector<double>& v) {
      v.assign((size_t)m.n_vals, 0.0);
      for (int64_t k = 0; k < ta.size(); ++k)
        v[(size_t)(m.val_offset[va.v] + k)] = vals_a[(size_t)k];
      for (int64_t k = 0; k < tb.size(); ++k)
        v[(size_t)(m.val_offset[vb.v] + k)] = vals_b[(size_t)k];
      for (int64_t k = 0; k < n; ++k)
        v[(size_t)(m.val_offset[s.v] + k)] = vals_s[(size_t)k];
      fill_consts(m, v);
    };
    std::vector<double> vi, vj, ai((size_t)f.n_adj, 0.5),
        aj((size_t)f.n_adj, 0.5);
    init_vals(vi);
    init_vals(vj);
    IrFrame fi, fj;
    fi.vals = vi.data();
    fi.n_vals = m.n_vals;
    fi.adj = ai.data();
    fi.n_adj = f.n_adj;
    fi.lp_adj = 1.0;
    fi.pool = m.pool.data();
    fj.vals = vj.data();
    fj.n_vals = m.n_vals;
    fj.adj = aj.data();
    fj.n_adj = f.n_adj;
    fj.lp_adj = 1.0;
    fj.pool = m.pool.data();
    expect_true(name, interpret(m, fn, fi) == 0);
    expect_true(name, code->run(m, fn, fj) == 0);
    for (int64_t k = 0; k < f.n_adj; ++k)
      expect_true(name, same_bits(aj[(size_t)k], ai[(size_t)k]) ||
                            both_nan(aj[(size_t)k], ai[(size_t)k]));
  };

  for (uint8_t law : {kDivReplayGrouping, kDivSafeGrouping}) {
    for (bool ow : {false, true}) {
      for (int64_t n : {int64_t{2}, int64_t{7}, int64_t{9}}) {
        check_case("adj_div vv aa", n, true, true, true, true, law, ow);
        check_case("adj_div vs a0", n, true, false, true, false, law, ow);
        check_case("adj_div vs aa", n, true, false, true, true, law, ow);
        check_case("adj_div sv aa", n, false, true, true, true, law, ow);
        check_case("adj_div vv 0b", n, true, true, false, true, law, ow);
      }
    }
  }
}

int main() {
  const std::pair<const char*, void (*)()> cases[] = {
      {"while_trips", test_while_trips},
      {"multiply_log_zero_factor", test_multiply_log_zero_factor},
      {"multi_sweep_callback", test_multi_sweep_callback},
      {"touched_adjoint_ranges", test_touched_adjoint_ranges},
      {"adjoints_as_values", test_adjoints_as_values},
      {"loop_adjoints", test_loop_adjoints},
      {"reentrant_nested_frame", test_reentrant_nested_frame},
      {"errors", test_errors},
      {"static_var_activity", test_static_var_activity},
      {"expm1_pullback_reads_x", test_expm1_pullback_reads_x},
      {"fma_contraction", test_fma_contraction},
      {"select_negative_zero", test_select_negative_zero},
      {"duplicate_indices", test_duplicate_indices},
      {"kernel_scratch_in_loop", test_kernel_scratch_in_loop},
      {"modes", test_modes},
      {"nested_loops", test_nested_loops},
      {"ragged_fold_cost", test_ragged_fold_cost},
      {"int_guards", test_int_guards},
      {"filled_values", test_filled_values},
      {"cleanup_passes", test_cleanup_passes},
      {"while_version_coalescing", test_while_version_coalescing},
      {"release_defs_moving_ops", test_release_defs_moving_ops},
      {"kernel_shape_bounds", test_kernel_shape_bounds},
      {"tail_cdf_seeds", test_tail_cdf_seeds},
      {"tail_cdf_nonfinite_seeds", test_tail_cdf_nonfinite_seeds},
      {"density_pullback_inline", test_density_pullback_inline},
      {"density_pullback_long", test_density_pullback_long},
      {"ordered_logistic_glm_location_scratch",
       test_ordered_logistic_glm_location_scratch},
      {"zero_values_prefix", test_zero_values_prefix},
      {"lazy_branch_adjoint_zeroing", test_lazy_branch_adjoint_zeroing},
      {"fused_independent_loops", test_fused_independent_loops},
      {"fused_loop_reads_if_arm_value", test_fused_loop_reads_if_arm_value},
      {"block_overlapping_scatters", test_block_overlapping_scatters},
      {"block_scatters_offset_cells", test_block_scatters_offset_cells},
      {"activity_primal_reads_and_inplace_linear_adj",
       test_activity_primal_reads_and_inplace_linear_adj},
      {"deferred_adj_zero_and_overwrite", test_deferred_adj_zero_and_overwrite},
      {"block_for_fail_lane", test_block_for_fail_lane},
      {"const_trip_loops", test_const_trip_loops},
      {"block_chunk_in_registers", test_block_chunk_in_registers},
      {"block_chunk_invariant_target", test_block_chunk_invariant_target},
      {"cpp_jit_inline_rules", test_cpp_jit_inline_rules},
      {"tape_push_bits_trips", test_tape_push_bits_trips},
      {"table_read_ranges", test_table_read_ranges},
      {"loop_int_shadow_not_exact", test_loop_int_shadow_not_exact},
      {"block_simd_parity", test_block_simd_parity},
      {"block_lane_call_unary", test_block_lane_call_unary},
      {"block_lane_call_binary", test_block_lane_call_binary},
      {"block_op_traits_and_plan", test_block_op_traits_and_plan},
      {"reduce_loop_block", test_reduce_loop_block},
      {"map_loop_block", test_map_loop_block},
      {"block_arm_skip", test_block_arm_skip},
      {"block_arm_skip_finite", test_block_arm_skip_finite},
      {"block_fmax_fmin_and_callouts", test_block_fmax_fmin_and_callouts},
      {"block_logit_hypot_phi_inv_phi", test_block_logit_hypot_phi_inv_phi},
      {"chunk_reduce_64", test_chunk_reduce_64},
      {"m2_expanded_block_simd_parity", test_m2_expanded_block_simd_parity},
      {"jit_vector_log1m", test_jit_vector_log1m},
      {"jit_vector_log1p_exp_erfc", test_jit_vector_log1p_exp_erfc},
      {"m2_speculative_checked_block_loop",
       test_m2_speculative_checked_block_loop},
      {"m2_prove_no_throw_e2e", test_m2_prove_no_throw_e2e},
      {"m2_block_fusion_barriers", test_m2_block_fusion_barriers},
      {"interp_flat_vm_parity", test_interp_flat_vm_parity},
      {"vm_frame_and_chunk_edges", test_vm_frame_and_chunk_edges},
      {"block_plan_parity_and_regressions",
       test_block_plan_parity_and_regressions},
      {"aliased_lbeta_log_mix_exec_vs_jit",
       test_aliased_lbeta_log_mix_exec_vs_jit},
      {"block_spans", test_block_spans},
      {"cpp_jit_matvec", test_cpp_jit_matvec},
      {"cpp_jit_gemm_column", test_cpp_jit_gemm_column},
      {"for_shared_carried_init", test_for_shared_carried_init},
      {"sroa_lengths", test_sroa_lengths},
      {"sroa_errors", test_sroa_errors},
      {"sroa_shapes", test_sroa_shapes},
      {"sroa_escapes", test_sroa_escapes},
      {"remat_cmp_overwritten_vector", test_remat_cmp_overwritten_vector},
      {"sroa_truncated_index", test_sroa_truncated_index},
      {"local_short_lse_block", test_local_short_lse_block},
      {"scalar_exp_log1p_jit_parity", test_scalar_exp_log1p_jit_parity},
      {"wave2a_multirun_lgamma_normal", test_wave2a_multirun_lgamma_normal},
      {"wave2a_partial_chunk_acc_spill", test_wave2a_partial_chunk_acc_spill},
      {"wave2a_bradley_terry_pairwise", test_wave2a_bradley_terry_pairwise},
      {"wave2a_order_independent_outer", test_wave2a_order_independent_outer},
      {"wave2a_active_if_mask64", test_wave2a_active_if_mask64},
      {"wave2a_active_if_inv_phi_invar", test_wave2a_active_if_inv_phi_invar},
      {"wave2a_active_if_inv_phi_mixed_tail",
       test_wave2a_active_if_inv_phi_mixed_tail},
      {"wave2a_active_if_assign_local_cell",
       test_wave2a_active_if_assign_local_cell},
      {"adj_div_inline_jit_parity", test_adj_div_inline_jit_parity},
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
  return finish("test_stanlir");
}
