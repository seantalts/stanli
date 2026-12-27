// Batched OP_LSE2 / OP_LOG_DIFF_EXP: any argument len 1 (broadcast) or len N,
// out len N, out[n] = f(args at n). Two obligations:
//
//  1. Value and gradient match the stan-math var reference (the C++ stanc3
//     would generate for the source loop), exactly.
//  2. The fused op is bit-identical to the same loop unrolled into scalar
//     ops: INDEX -> scalar op -> SET_INDEX chain -> SUM_VEC. This includes
//     the broadcast-adjoint accumulation order.
#include "density_ops.hpp"
#include "expect.hpp"
#include "oplist.hpp"

#include <stanli/short_lse.hpp>
#include <stanli/stanlir.hpp>

#include <stan/math.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

using namespace stanli;

static void expect_ulp_or_both_nan(const std::string& what, double got,
                                   double want, int max_ulp) {
  if (!both_nan(got, want)) expect_ulp_of(what, got, want, want, max_ulp);
}

using stan::math::var;

static const std::vector<double> A{-1.3, 0.4, 2.1, -0.7};
static const std::vector<double> B{0.9, -2.2, 1.5, 0.1};
static const double S = 0.55, U = -0.8;
// log_diff_exp(a, b) is real only for a > b.
static const std::vector<double> HI{3.2, 1.7, 4.5, 0.6};
static const std::vector<double> LO{-0.4, 1.1, 2.0, -3.3};
static const double SHI = 5.0;

// ---- 1. Against the var reference -----------------------------------------
// vals[k] is len 1 or len N; ref applies the scalar stan-math function per
// element (broadcasting len-1 args), accumulating lp ascending like SUM_VEC.
template <typename F>
static void check_ref(const std::string& tag, uint16_t opcode, int64_t out_len,
                      const std::vector<std::vector<double>>& vals, F&& f) {
  auto r = stanli::testutil::run_op_sum(opcode, out_len, vals,
                                        std::vector<bool>(vals.size(), true));
  std::vector<std::vector<var>> vs;
  for (const auto& v : vals) vs.emplace_back(v.begin(), v.end());
  var lp = 0.0;
  for (int64_t n = 0; n < out_len; ++n) {
    std::vector<var> a;
    for (auto& v : vs) a.push_back(v[v.size() == 1 ? 0 : n]);
    lp += f(a);
  }
  lp.grad();
  expect_eq_or_both_nan(tag + " lp", r.value, lp.val());
  size_t gi = 0;
  for (auto& v : vs)
    for (auto& x : v)
      expect_eq_or_both_nan(tag + " g" + std::to_string(gi), r.grad[gi],
                            x.adj()),
          ++gi;
  stan::math::recover_memory();
}

// ---- 1b. Per-element partials ----------------------------------------------
// A distinct output adjoint per element (OP_DOT against a weight vector)
// separates the elements: grad at a non-broadcast argument element n is
// w[n] * partial(n), so equal gradients are equal partials one by one.
static std::vector<double> run_weighted(
    uint16_t opcode, int64_t out_len,
    const std::vector<std::vector<double>>& vals,
    const std::vector<double>& w) {
  stanli::OpList g;
  std::vector<int> slots;
  int64_t n_par = 0;
  for (const auto& v : vals) {
    slots.push_back(g.add_slot((int64_t)v.size(), true));
    n_par += (int64_t)v.size();
  }
  const int out = g.add_slot(out_len, false);
  const int ws = g.add_slot(out_len, false);
  const int lp = g.add_slot(1, false);
  stanli::OpListOp op;
  op.opcode = opcode;
  op.out = out;
  for (int s : slots) op.in[op.n_in++] = s;
  g.ops.push_back(op);
  g.add_op(OP_DOT, {out, ws}, lp);
  g.result_slot = lp;

  stanli::OpListRunner ex(std::move(g));
  for (size_t i = 0; i < vals.size(); ++i)
    for (size_t j = 0; j < vals[i].size(); ++j)
      ex.param_ptr(slots[i])[j] = vals[i][j];
  for (int64_t i = 0; i < out_len; ++i) ex.value_ptr(ws)[i] = w[(size_t)i];
  std::vector<double> grad((size_t)n_par, 0.0);
  ex.gradient(grad.data());
  return grad;
}

template <typename F>
static void check_partials(const std::string& tag, uint16_t opcode,
                           int64_t out_len,
                           const std::vector<std::vector<double>>& vals, F&& f,
                           int max_ulp = 0) {
  std::vector<double> w((size_t)out_len);
  for (int64_t i = 0; i < out_len; ++i) w[(size_t)i] = 0.75 - 0.5 * (double)i;
  const std::vector<double> got = run_weighted(opcode, out_len, vals, w);

  std::vector<std::vector<var>> vs;
  for (const auto& v : vals) vs.emplace_back(v.begin(), v.end());
  var lp = 0.0;
  for (int64_t n = 0; n < out_len; ++n) {
    std::vector<var> a;
    for (auto& v : vs) a.push_back(v[v.size() == 1 ? 0 : n]);
    lp += w[(size_t)n] * f(a);
  }
  lp.grad();
  size_t gi = 0;
  for (auto& v : vs)
    for (auto& x : v)
      expect_ulp_or_both_nan(tag + " p" + std::to_string(gi), got[gi], x.adj(),
                             max_ulp),
          ++gi;
  stan::math::recover_memory();
}

// ---- 2. Against the unrolled op list --------------------------------------
// Reference: the shape lowering emits for
//   for (n in 1:N) outvec[n] = f(args...[n]);  target += sum(outvec);
// i.e. per element INDEX each vector arg, run the scalar op, SET_INDEX into
// a threaded vector; then SUM_VEC. Fused: one op with a len-N out, SUM_VEC.
struct OpRun {
  double value;
  std::vector<double> out;  // the len-N intermediate
  std::vector<double> grad;
};

static OpRun run_fused(uint16_t opcode, int64_t n,
                       const std::vector<std::vector<double>>& vals) {
  stanli::OpList g;
  std::vector<int> slots;
  int64_t n_par = 0;
  for (const auto& v : vals) {
    slots.push_back(g.add_slot((int64_t)v.size(), true));
    n_par += (int64_t)v.size();
  }
  const int out = g.add_slot(n, false);
  const int lp = g.add_slot(1, false);
  stanli::OpListOp op;
  op.opcode = opcode;
  op.out = out;
  for (int s : slots) op.in[op.n_in++] = s;
  g.ops.push_back(op);
  g.add_op(OP_SUM_VEC, {out}, lp);
  g.result_slot = lp;

  stanli::OpListRunner ex(std::move(g));
  for (size_t i = 0; i < vals.size(); ++i)
    for (size_t j = 0; j < vals[i].size(); ++j)
      ex.value_ptr(slots[i])[j] = vals[i][j];
  OpRun r;
  r.grad.assign(n_par, 0.0);
  r.value = ex.gradient(r.grad.data());
  r.out.assign(ex.value_ptr(out), ex.value_ptr(out) + n);
  return r;
}

static OpRun run_unrolled(uint16_t opcode, int64_t n,
                          const std::vector<std::vector<double>>& vals) {
  stanli::OpList g;
  std::vector<int> slots;
  int64_t n_par = 0;
  for (const auto& v : vals) {
    slots.push_back(g.add_slot((int64_t)v.size(), true));
    n_par += (int64_t)v.size();
  }
  int vec = g.add_slot(n, false);  // zeros; SET_INDEX chain threads through
  for (int64_t i = 0; i < n; ++i) {
    std::vector<int> args;
    for (int s : slots) {
      if (g.slots[s].len == 1) {
        args.push_back(s);
      } else {
        const int e = g.add_slot(1, false);
        g.add_op(OPLIST_INDEX, {s}, e, {(int)i});
        args.push_back(e);
      }
    }
    const int fi = g.add_slot(1, false);
    stanli::OpListOp op;
    op.opcode = opcode;
    op.out = fi;
    for (int s : args) op.in[op.n_in++] = s;
    g.ops.push_back(op);
    const int next = g.add_slot(n, false);
    g.add_op(OPLIST_SET_INDEX, {vec, fi}, next, {(int)i});
    vec = next;
  }
  const int lp = g.add_slot(1, false);
  g.add_op(OP_SUM_VEC, {vec}, lp);
  g.result_slot = lp;

  stanli::OpListRunner ex(std::move(g));
  for (size_t i = 0; i < vals.size(); ++i)
    for (size_t j = 0; j < vals[i].size(); ++j)
      ex.value_ptr(slots[i])[j] = vals[i][j];
  OpRun r;
  r.grad.assign(n_par, 0.0);
  r.value = ex.gradient(r.grad.data());
  r.out.assign(ex.value_ptr(vec), ex.value_ptr(vec) + n);
  return r;
}

static void check_bitwise(const std::string& tag, uint16_t opcode, int64_t n,
                          const std::vector<std::vector<double>>& vals) {
  const OpRun f = run_fused(opcode, n, vals);
  const OpRun u = run_unrolled(opcode, n, vals);
  expect_eq_or_both_nan(tag + " lp", f.value, u.value);
  for (int64_t i = 0; i < n; ++i)
    expect_eq_or_both_nan(tag + " out" + std::to_string(i), f.out[i], u.out[i]);
  for (size_t i = 0; i < f.grad.size(); ++i)
    expect_eq_or_both_nan(tag + " g" + std::to_string(i), f.grad[i], u.grad[i]);
}

// Legacy nested-tape ops: unmodified stan-math functions behind the op
// interface. Scalar output: lp = log_sum_exp(v).
static void check_log_sum_exp() {
  const int N = 4;
  double vv[N] = {0.3, -1.2, 2.0, 0.4};
  OpList g;
  const int v = g.add_slot(N, true);
  const int lp = g.add_slot(1, false);
  g.add_op(OP_LOG_SUM_EXP, {v}, lp);
  g.result_slot = lp;
  OpListRunner ex(std::move(g));
  for (int i = 0; i < N; ++i) ex.param_ptr(v)[i] = vv[i];
  double grad[N];
  const double val = ex.gradient(grad);

  Eigen::Matrix<var, -1, 1> xv(N);
  for (int i = 0; i < N; ++i) xv(i) = vv[i];
  var vlp = stan::math::log_sum_exp(xv);
  vlp.grad();
  expect_eq("lse value", val, vlp.val());
  // The log_sum_exp partials come off Eigen's packet exp, which rounds a
  // last bit away from the var reference's scalar libm.
  for (int i = 0; i < N; ++i)
    expect_ulp_of("lse d" + std::to_string(i), grad[i], xv(i).adj(),
                  xv(i).adj(), 1);
  stan::math::recover_memory();
}

// Vector output, exercising output-adjoint seeding:
// lp = normal_lpdf(y | softmax(v), 0.5). The longer case has enough elements
// for a packet reduction of the dot product to round differently from Stan
// Math's ascending one.
static void check_softmax(int N) {
  std::vector<double> vv(N), yv(N);
  for (int i = 0; i < N; ++i) {
    vv[i] = 0.3 * std::sin(1.7 * i) - 0.05 * i;
    yv[i] = 0.4 * std::cos(0.9 * i) * std::cos(0.9 * i) / N;
  }
  OpList g;
  const int v = g.add_slot(N, true);
  const int ys = g.add_slot(N, false);
  const int half = g.add_slot(1, false);
  const int sm = g.add_slot(N, false);
  const int lp = g.add_slot(1, false);
  g.add_op(OP_SOFTMAX, {v}, sm);
  stanli::testutil::add_density(g, OP_NORMAL_LPDF, {ys, sm, half}, lp);
  g.result_slot = lp;
  OpListRunner ex(std::move(g));
  for (int i = 0; i < N; ++i) ex.param_ptr(v)[i] = vv[i];
  for (int i = 0; i < N; ++i) ex.value_ptr(ys)[i] = yv[i];
  ex.value_ptr(half)[0] = 0.5;
  std::vector<double> grad(N);
  const double val = ex.gradient(grad.data());

  // Reference with the same activity: v var, softmax through the var path,
  // then the same all-var-shape normal call the kernel makes.
  Eigen::Matrix<var, -1, 1> xv(N);
  for (int i = 0; i < N; ++i) xv(i) = vv[i];
  Eigen::Matrix<var, -1, 1> vsm = stan::math::softmax(xv);
  Eigen::Map<Eigen::VectorXd> ym(yv.data(), N);
  var vlp = stan::math::normal_lpdf<false>(ym, vsm, 0.5);
  vlp.grad();
  const std::string n = std::to_string(N);
  // At N = 4 the normal's three parts, added over the elements separately
  // by Stan Math, cancel; the kernel adds each element's term instead. That
  // value is held to the 60-digit mpmath value: 1.2 ULP away, where Stan
  // Math's is 3.0.
  if (N == 4)
    expect_ulp_measured("test_mixture", "softmax[" + n + "] value", val,
                        -1.249844581371590163694266, 2);
  else
    expect_ulp("softmax[" + n + "] value", val, vlp.val(), 2);
  for (int i = 0; i < N; ++i)
    expect_eq("softmax[" + n + "] d" + std::to_string(i), grad[i], xv(i).adj());
  stan::math::recover_memory();
}

// OP_REDUCE_ROWS: row r of the input, element k at r * row_stride +
// k * col_stride (idata {K, law, aux, row_stride, col_stride}), takes the
// interpreter's reduce_row_value and reduce_row_pullback, bit for bit, for
// every ReduceOp and a grouped sum, at widths around Eigen's packet sizes,
// with a -inf entry and a tie, in row-major and in column-major layout.
static void check_reduce_rows() {
  using stanli::ir::ReduceOp;
  const Kernel* k = find_kernel(OP_REDUCE_ROWS);
  expect_true("reduce rows registered", k != nullptr);
  if (!k) return;
  const std::pair<ReduceOp, int> cases[] = {{ReduceOp::Sum, 0},
                                            {ReduceOp::Sum, 3 /* pairwise */},
                                            {ReduceOp::Max, 0},
                                            {ReduceOp::Min, 0},
                                            {ReduceOp::LogSumExp, 0}};
  for (const auto& [op, law] : cases)
    for (bool cols : {false, true})
      for (int K : {1, 2, 5, 7, 16, 65}) {
        const int R = 3;
        std::vector<double> x((size_t)(R * K)), y((size_t)R), seed((size_t)R),
            adj((size_t)(R * K), 0.25), want_adj = adj;
        for (int i = 0; i < R * K; ++i)
          x[(size_t)i] = 0.37 * std::sin(1.3 * i) * (1 + i % 4) - 0.2;
        const int rs = cols ? 1 : K, cs = cols ? R : 1;
        if (K > 2) {
          x[(size_t)cs] = -std::numeric_limits<double>::infinity();
          x[(size_t)(rs + 2 * cs)] = x[(size_t)(rs + cs)];
        }
        for (int r = 0; r < R; ++r) seed[(size_t)r] = 0.5 - 0.75 * r;
        const int32_t idata[5] = {K, law, 0, rs, cs};
        KernelCtx c;
        c.variant = (uint8_t)op;
        c.idata = idata;
        c.n_idata = 5;
        c.n_in = 1;
        c.in[0] = Desc{x.data(), (int64_t)x.size()};
        c.out = Desc{y.data(), R};
        k->forward(c);
        c.in_adj[0] = Desc{adj.data(), (int64_t)adj.size()};
        c.out_adj_vec = Desc{seed.data(), R};
        k->backward(c);
        const std::string tag =
            "op " + std::to_string((int)op) + " law " + std::to_string(law) +
            (cols ? " cols" : " rows") + " K=" + std::to_string(K);
        for (int r = 0; r < R; ++r) {
          std::vector<double> row((size_t)K), radj((size_t)K);
          for (int q = 0; q < K; ++q) {
            row[(size_t)q] = x[(size_t)(r * rs + q * cs)];
            radj[(size_t)q] = want_adj[(size_t)(r * rs + q * cs)];
          }
          const double v =
              stanli::ir::reduce_row_value(op, (uint8_t)law, 0, row.data(), K);
          expect_eq_or_both_nan(tag + " value", y[(size_t)r], v);
          stanli::ir::reduce_row_pullback(op, row.data(), K, v, seed[(size_t)r],
                                          radj.data());
          for (int q = 0; q < K; ++q)
            want_adj[(size_t)(r * rs + q * cs)] = radj[(size_t)q];
        }
        for (size_t i = 0; i < adj.size(); ++i)
          expect_eq_or_both_nan(tag + " adj", adj[i], want_adj[i]);
      }

  // NaN and mixed-infinity rows for OP_REDUCE_ROWS(ReduceOp::Sum), plus
  // value-free backward verification (null in/out pointers).
  {
    const double inf = std::numeric_limits<double>::infinity();
    const double nan = std::numeric_limits<double>::quiet_NaN();
    std::vector<double> x = {inf, -inf, 1.0, nan, 0.0, 2.0};
    std::vector<double> y(2, 0.0);
    std::vector<double> seed = {0.5, -1.25};
    std::vector<double> adj(6, 0.25);
    const int32_t idata[5] = {3, 0 /* InOrder */, 0, 3, 1};
    KernelCtx c{};
    c.variant = (uint8_t)ReduceOp::Sum;
    c.idata = idata;
    c.n_idata = 5;
    c.n_in = 1;
    c.in[0] = Desc{x.data(), 6};
    c.out = Desc{y.data(), 2};
    k->forward(c);
    expect_true("reduce_rows sum inf row is nan", std::isnan(y[0]));
    expect_true("reduce_rows sum nan row is nan", std::isnan(y[1]));
    expect_eq_or_both_nan(
        "reduce_rows sum inf row matches scalar", y[0],
        stanli::ir::reduce_row_value(ReduceOp::Sum, 0, 0, x.data(), 3));
    expect_eq_or_both_nan(
        "reduce_rows sum nan row matches scalar", y[1],
        stanli::ir::reduce_row_value(ReduceOp::Sum, 0, 0, x.data() + 3, 3));
    // Value-free backward: null primal pointers must not be dereferenced.
    c.in[0] = Desc{nullptr, 6};
    c.out = Desc{nullptr, 2};
    c.in_adj[0] = Desc{adj.data(), 6};
    c.out_adj_vec = Desc{seed.data(), 2};
    k->backward(c);
    for (int i = 0; i < 6; ++i)
      expect_eq_or_both_nan("reduce_rows sum value-free adj", adj[(size_t)i],
                            0.25 + seed[(size_t)(i / 3)]);
  }
}

// A short log_sum_exp (up to 8 elements) is the maximum plus the log of the
// in-order sum of std::exp(x - max), one libm call per element, and its
// pullback adds t * std::exp(x - y) per element, bit for bit.
// OP_SPECIAL_ELEMENTWISE's pullback when operands share adjoint cells: one
// value passed twice, or two operands that CSE merged after vectorization.
// Each operand's partial must reach the shared cell; loading every cell
// first and storing each back at the end keeps only the last operand's.
// The shared buffer gets, at each element, the seed times each operand's
// Stan Math partial, so the check is against those partials, added up.
struct SharedAdj {
  int64_t off;  // where the operand's adjoint cells start in the buffer
  int64_t len;  // 1 (a broadcast operand) or n
};

static void check_special_shared_adjoints(
    const std::string& name, uint32_t id, int64_t n,
    const std::vector<std::vector<double>>& in,
    const std::vector<SharedAdj>& adj_at, int64_t buf_len) {
  const int n_in = static_cast<int>(in.size());
  std::vector<double> out(static_cast<size_t>(n)), seed(static_cast<size_t>(n));
  for (int64_t i = 0; i < n; ++i)
    seed[static_cast<size_t>(i)] = 0.75 - 0.3 * static_cast<double>(i);
  std::vector<double> buf(static_cast<size_t>(buf_len));
  for (int64_t j = 0; j < buf_len; ++j)
    buf[static_cast<size_t>(j)] = 0.125 * static_cast<double>(j + 1);
  std::vector<double> want = buf;
  const auto at = [&](int k, int64_t i) {
    return in[static_cast<size_t>(k)][in[static_cast<size_t>(k)].size() == 1
                                          ? 0
                                          : static_cast<size_t>(i)];
  };
  for (int64_t i = 0; i < n; ++i) {
    stan::math::nested_rev_autodiff nested;
    std::vector<var> x;
    for (int k = 0; k < n_in; ++k) x.emplace_back(at(k, i));
    var y;
    switch (id) {
      case STANLI_JIT_SPECIAL_LOG_MIX:
        y = stan::math::log_mix(x[0], x[1], x[2]);
        break;
      case STANLI_JIT_SPECIAL_LOG_SUM_EXP:
        y = stan::math::log_sum_exp(x[0], x[1]);
        break;
      case STANLI_JIT_SPECIAL_LOG_DIFF_EXP:
        y = stan::math::log_diff_exp(x[0], x[1]);
        break;
      default:
        y = stan::math::multiply_log(x[0], x[1]);
        break;
    }
    y.grad();
    for (int k = 0; k < n_in; ++k) {
      const SharedAdj& a = adj_at[static_cast<size_t>(k)];
      want[static_cast<size_t>(a.off + (a.len == 1 ? 0 : i))] +=
          seed[static_cast<size_t>(i)] * x[static_cast<size_t>(k)].adj();
    }
  }
  const int idata[1] = {static_cast<int>(id)};
  KernelCtx ctx;
  ctx.n_in = n_in;
  for (int k = 0; k < n_in; ++k) {
    ctx.in[k] = {const_cast<double*>(in[static_cast<size_t>(k)].data()),
                 static_cast<int64_t>(in[static_cast<size_t>(k)].size())};
    const SharedAdj& a = adj_at[static_cast<size_t>(k)];
    ctx.in_adj[k] = {buf.data() + a.off, a.len};
  }
  ctx.out = {out.data(), n};
  ctx.out_adj_vec = {seed.data(), n};
  ctx.idata = idata;
  ctx.n_idata = 1;
  const Kernel& kernel = *find_kernel(OP_SPECIAL_ELEMENTWISE);
  kernel.forward(ctx);
  kernel.backward(ctx);
  for (int64_t j = 0; j < buf_len; ++j)
    expect_ulp_of(name + " shared adjoint " + std::to_string(j),
                  buf[static_cast<size_t>(j)], want[static_cast<size_t>(j)],
                  want[static_cast<size_t>(j)], 8);
}

static void check_special_aliased_adjoints() {
  const int64_t n = 4;
  const std::vector<double> theta{0.3, 0.6, 0.15, 0.9};
  const std::vector<double> pos{0.7, 1.9, 0.2, 3.1};
  const SharedAdj whole{0, n};
  // Two vector operands share all their cells.
  check_special_shared_adjoints("log_sum_exp vv",
                                STANLI_JIT_SPECIAL_LOG_SUM_EXP, n, {A, B},
                                {whole, whole}, n);
  check_special_shared_adjoints("log_diff_exp vv",
                                STANLI_JIT_SPECIAL_LOG_DIFF_EXP, n, {HI, LO},
                                {whole, whole}, n);
  check_special_shared_adjoints("multiply_log vv",
                                STANLI_JIT_SPECIAL_MULTIPLY_LOG, n, {A, pos},
                                {whole, whole}, n);
  check_special_shared_adjoints("log_mix b and c", STANLI_JIT_SPECIAL_LOG_MIX,
                                n, {theta, A, B}, {{n, n}, whole, whole},
                                2 * n);
  // A broadcast operand's one cell is also the first cell of a vector's.
  check_special_shared_adjoints("log_sum_exp sv",
                                STANLI_JIT_SPECIAL_LOG_SUM_EXP, n, {{S}, B},
                                {{0, 1}, whole}, n);
  check_special_shared_adjoints("log_diff_exp sv",
                                STANLI_JIT_SPECIAL_LOG_DIFF_EXP, n, {{SHI}, LO},
                                {{0, 1}, whole}, n);
  check_special_shared_adjoints("multiply_log vs",
                                STANLI_JIT_SPECIAL_MULTIPLY_LOG, n, {A, {2.5}},
                                {whole, {2, 1}}, n);
  // All three log_mix operands share cells: theta's one cell is the first
  // of b's and c's, the path that the fast log_mix loop sends here.
  check_special_shared_adjoints("log_mix all three", STANLI_JIT_SPECIAL_LOG_MIX,
                                n, {{0.35}, A, B}, {{0, 1}, whole, whole}, n);
  check_special_shared_adjoints("log_mix theta and c",
                                STANLI_JIT_SPECIAL_LOG_MIX, n, {theta, A, {U}},
                                {whole, {n, n}, {1, 1}}, 2 * n);
}

// The short log_sum_exp (up to 8 elements, short_lse.hpp): a tile of rows
// (short_lse_rows, what OP_REDUCE_ROWS runs) has, row for row, the bits of
// reduce_row_value and reduce_row_pullback, special values included, and the
// edge cases keep Stan Math's values. test_block_math_ulp measures accuracy.
static void check_short_log_sum_exp() {
  const auto op = stanli::ir::ReduceOp::LogSumExp;
  const double inf = std::numeric_limits<double>::infinity();
  const double nan = std::numeric_limits<double>::quiet_NaN();
  uint64_t state = 12345;
  const auto uniform = [&] {
    state = state * 6364136223846793005ull + 1442695040888963407ull;
    return (double)(state >> 11) * 0x1.0p-53;
  };
  // Rows of K elements, R of them, in row-major order: spreads of a few
  // units to over a thousand (zero, underflowing and libm lanes), and now
  // and then an infinity or a NaN.
  const int R = 300;
  for (int K = 1; K <= 8; ++K)
    for (int rep = 0; rep < 40; ++rep) {
      std::vector<double> x((size_t)(R * K)), y((size_t)R), t((size_t)R);
      const double spread = rep % 4 == 0 ? 2000.0 : rep % 4 == 1 ? 60.0 : 8.0;
      for (auto& v : x) v = spread * uniform() - 0.6 * spread + 0.25 * rep;
      if (rep % 5 == 4) {
        for (int i = 0; i < R * K; i += 37) {
          const double u = uniform();
          x[(size_t)i] = u < 0.4 ? -inf : u < 0.7 ? inf : nan;
        }
      }
      for (auto& v : t) v = uniform() - 0.25;
      stanli::ir::short_lse_rows(x.data(), K, K, R, y.data());
      std::vector<double> c((size_t)(R * K), 0.0), want = c;
      stanli::ir::short_lse_rows_pullback(x.data(), K, K, R, y.data(), t.data(),
                                          c.data());
      int value_bits = 0, adj_bits = 0;
      for (int r = 0; r < R; ++r) {
        const double* row = x.data() + r * K;
        const double v = stanli::ir::reduce_row_value(op, 0, 0, row, K);
        value_bits += !same_bits(v, y[(size_t)r]) && !both_nan(v, y[(size_t)r]);
        stanli::ir::reduce_row_pullback(op, row, K, v, t[(size_t)r],
                                        want.data() + r * K);
      }
      for (size_t i = 0; i < c.size(); ++i)
        adj_bits += !same_bits(c[i], want[i]) && !both_nan(c[i], want[i]);
      const std::string tag =
          "short lse K=" + std::to_string(K) + " rep " + std::to_string(rep);
      expect_true(tag + " tile value bits", value_bits == 0);
      expect_true(tag + " tile pullback bits", adj_bits == 0);
    }

  // Edge cases: empty, one element, all -inf, +inf with -inf, a NaN first
  // or later, and terms far below the maximum.
  const auto row_value = [&](std::vector<double> v) {
    return stanli::ir::reduce_row_value(op, 0, 0, v.data(), (int64_t)v.size());
  };
  expect_eq("short lse empty", row_value({}), -inf);
  expect_eq("short lse one", row_value({-3.5}), -3.5);
  expect_eq("short lse all -inf", row_value({-inf, -inf, -inf}), -inf);
  expect_eq("short lse +inf", row_value({1.0, inf, -inf}), inf);
  expect_true("short lse NaN first", std::isnan(row_value({nan, 1.0, 2.0})));
  expect_true("short lse NaN later", std::isnan(row_value({1.0, nan, 2.0})));
  expect_true("short lse NaN pair", std::isnan(row_value({1.0, nan})));
  expect_eq("short lse far terms", row_value({0.0, -800.0, -745.0, -1e300}),
            0.0);
  expect_eq("short lse pair", row_value({0.0, 0.0}), std::log(2.0));

  // Explicit bitwise check of short_lse_row / short_lse_row_pullback (n=0..8,
  // covering the NEON n=4 fast path and mixed underflow/libm/nonfinite lanes)
  // against the scalar lse_exp reference.
  auto ref_row = [](const double* x, int64_t n) {
    if (n == 0) return -std::numeric_limits<double>::infinity();
    double m = x[0];
    for (int64_t k = 1; k < n; ++k)
      if (x[k] > m) m = x[k];
    if (!std::isfinite(m)) return stanli::ir::short_lse_nonfinite(x, n, m);
    if (n == 2)
      return m +
             std::log1p(stanli::ir::lse_exp((x[1] > x[0] ? x[0] : x[1]) - m));
    double s = 0.0;
    for (int64_t k = 0; k < n; ++k) s += stanli::ir::lse_exp(x[k] - m);
    return m + std::log(s);
  };
  const std::vector<std::vector<double>> edge_rows = {
      {0.0, -720.0, -750.0, -10.0},
      {-750.0, -800.0, -700.0, -700.0001},
      {1.0, 2.0, 3.0, 4.0},
      {nan, 1.0, 2.0, 3.0},
      {1.0, 2.0, nan, 3.0},
      {-inf, -inf, -inf, -inf},
      {-inf, 2.0, inf, 1.0},
      {-100.0, -845.0, -801.0, -101.0},
      {0.0, -710.0, -760.0, 0.5, -1.5},
      {0.0, -710.0, -760.0},
  };
  for (size_t i = 0; i < edge_rows.size(); ++i) {
    const auto& row = edge_rows[i];
    const int64_t n = (int64_t)row.size();
    const double got = stanli::ir::short_lse_row(row.data(), n);
    const double want = ref_row(row.data(), n);
    const std::string tag = "short lse edge row " + std::to_string(i);
    expect_true(tag + " value bits",
                same_bits(got, want) || both_nan(got, want));
    std::vector<double> cg((size_t)n, 0.25), cw((size_t)n, 0.25);
    stanli::ir::short_lse_row_pullback(row.data(), n, got, -1.75, cg.data());
    for (int64_t k = 0; k < n; ++k)
      cw[(size_t)k] += -1.75 * stanli::ir::lse_exp(row[(size_t)k] - want);
    bool pb_ok = true;
    for (int64_t k = 0; k < n; ++k)
      pb_ok = pb_ok && (same_bits(cg[(size_t)k], cw[(size_t)k]) ||
                        both_nan(cg[(size_t)k], cw[(size_t)k]));
    expect_true(tag + " pullback bits", pb_ok);
  }
}

static void check_log_mix_and_lse_edges() {
  const double inf = std::numeric_limits<double>::infinity();
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const int64_t n = 70;  // spans > 1 chunk of 64 elements
  std::vector<double> theta(n, 0.35), b(n, -1.2), c(n, -0.4), out(n),
      out_adj(n, 1.0), da(n, 0.0), db(n, 0.0), dc(n, 0.0);
  for (int64_t i = 0; i < n; ++i) {
    b[i] = -2.0 + 0.07 * (double)i;
    c[i] = -0.5 - 0.05 * (double)i;
    out_adj[i] = 0.25 + 0.03 * (double)(i % 7);
  }
  // Mixed boundary/non-finite elements inside both chunks.
  theta[2] = 0.0;
  theta[3] = 1.0;
  b[10] = c[10];  // exact tie
  b[11] = inf;
  c[12] = -inf;
  b[15] = 1e308;
  c[15] = -1e308;
  b[66] = -inf;
  c[66] = -1.0;
  theta[67] = 0.0;

  const Kernel& ew = *find_kernel(OP_SPECIAL_ELEMENTWISE);
  int id_lm = STANLI_JIT_SPECIAL_LOG_MIX;
  // Invalid theta (NaN, < 0, > 1) and NaN lambda1/lambda2 must still throw
  // std::domain_error.
  struct BadCase {
    double th, b, c;
  };
  for (const BadCase bc : {BadCase{nan, -1.0, -2.0}, BadCase{-0.1, -1.0, -2.0},
                           BadCase{1.1, -1.0, -2.0}, BadCase{0.5, nan, -2.0},
                           BadCase{0.5, -1.0, nan}}) {
    double th_arr[1] = {bc.th}, b1[1] = {bc.b}, c1[1] = {bc.c}, y1[1] = {0.0};
    KernelCtx ec;
    ec.idata = &id_lm;
    ec.n_idata = 1;
    ec.n_in = 3;
    ec.in[0] = {th_arr, 1};
    ec.in[1] = {b1, 1};
    ec.in[2] = {c1, 1};
    ec.out = {y1, 1};
    bool threw = false;
    try {
      ew.forward(ec);
    } catch (const std::domain_error&) {
      threw = true;
    }
    expect_true("log_mix bad arg throws", threw);
  }
  KernelCtx ctx;
  ctx.idata = &id_lm;
  ctx.n_idata = 1;
  ctx.n_in = 3;
  ctx.in[0] = {theta.data(), n};
  ctx.in[1] = {b.data(), n};
  ctx.in[2] = {c.data(), n};
  ctx.out = {out.data(), n};
  ew.forward(ctx);
  ctx.out_adj_vec = {out_adj.data(), n};
  ctx.in_adj[0] = {da.data(), n};
  ctx.in_adj[1] = {db.data(), n};
  ctx.in_adj[2] = {dc.data(), n};
  ew.backward(ctx);

  for (int64_t i = 0; i < n; ++i) {
    const double ref_y = stanli::ir::special_value(STANLI_JIT_SPECIAL_LOG_MIX,
                                                   theta[i], b[i], c[i]);
    const std::string tag = "log_mix edge vec i=" + std::to_string(i);
    if (std::isnan(ref_y)) {
      expect_true(tag + " fwd nan", std::isnan(out[i]));
    } else if (!std::isfinite(ref_y)) {
      expect_eq(tag + " fwd inf", out[i], ref_y);
    } else {
      expect_true(
          tag + " fwd close",
          std::fabs(out[i] - ref_y) <= 1e-13 * std::max(1.0, std::fabs(ref_y)));
    }
    double ref_adj[3] = {-0.0, -0.0, -0.0};
    stanli::ir::special_pullback(STANLI_JIT_SPECIAL_LOG_MIX, theta[i], b[i],
                                 c[i], ref_y, out_adj[i], ref_adj);
    auto check_a = [&](const char* nm, double got, double want) {
      if (std::isnan(want)) {
        expect_true(tag + nm + " nan", std::isnan(got));
      } else if (!std::isfinite(want)) {
        expect_eq(tag + nm + " inf", got, want);
      } else {
        expect_true(
            tag + nm + " close",
            std::fabs(got - want) <= 1e-12 * std::max(1.0, std::fabs(want)));
      }
    };
    check_a(" da", da[i], ref_adj[0]);
    check_a(" db", db[i], ref_adj[1]);
    check_a(" dc", dc[i], ref_adj[2]);
  }

  // OP_LOG_SUM_EXP with len > 64 and special inputs.
  const Kernel& lse = *find_kernel(OP_LOG_SUM_EXP);
  auto check_lse = [&](const char* lbl, std::vector<double> v) {
    const int64_t m = (int64_t)v.size();
    std::vector<double> scr((size_t)m), adj((size_t)m, 0.0);
    double y = 0.0;
    KernelCtx c1;
    c1.n_in = 1;
    c1.in[0] = {v.data(), m};
    c1.out = {&y, 1};
    c1.scratch = scr.data();
    lse.forward(c1);
    const double ref = stanli::ir::log_sum_exp_value(v.data(), m);
    if (std::isnan(ref)) {
      expect_true(std::string(lbl) + " nan", std::isnan(y));
    } else if (!std::isfinite(ref)) {
      expect_eq(std::string(lbl) + " inf", y, ref);
    } else {
      expect_true(std::string(lbl) + " close",
                  std::fabs(y - ref) <= 1e-13 * std::max(1.0, std::fabs(ref)));
      c1.out_adj = 1.5;
      c1.in_adj[0] = {adj.data(), m};
      lse.backward(c1);
      for (int64_t i = 0; i < m; ++i) {
        const double want_g = 1.5 * std::exp(v[i] - ref);
        expect_true(std::string(lbl) + " bwd",
                    std::fabs(adj[i] - want_g) <=
                        1e-13 * std::max(1.0, std::fabs(want_g)));
      }
    }
  };
  std::vector<double> big(n);
  for (int64_t i = 0; i < n; ++i) big[i] = -10.0 + 0.2 * (double)i;
  check_lse("lse70 finite", big);
  auto big_nan0 = big;
  big_nan0[0] = nan;
  check_lse("lse70 nan0", big_nan0);
  auto big_nan5 = big;
  big_nan5[5] = nan;
  check_lse("lse70 nan5", big_nan5);
  auto big_pinf = big;
  big_pinf[40] = inf;
  check_lse("lse70 +inf", big_pinf);
  std::vector<double> all_ninf(n, -inf);
  check_lse("lse70 -inf", all_ninf);

  // Strongly unequal exponentials: max term must not swallow small non-max
  // contributions sharing an accumulator lane.
  for (int64_t m : {int64_t{70}, int64_t{1000}, int64_t{100000}}) {
    std::vector<double> v((size_t)m);
    v[0] = 0.0;
    int64_t n_m37 = 0;
    for (int64_t i = 1; i < m; ++i) {
      if ((i & 1) == 0) {
        v[(size_t)i] = -37.0;
        ++n_m37;
      } else {
        v[(size_t)i] = -1000.0;
      }
    }
    const double truth = std::log1p((double)n_m37 * std::exp(-37.0));
    std::vector<double> scr((size_t)m);
    double y = 0.0;
    KernelCtx c1;
    c1.n_in = 1;
    c1.in[0] = {v.data(), m};
    c1.out = {&y, 1};
    c1.scratch = scr.data();
    lse.forward(c1);
    const double rel = std::fabs(y - truth) / truth;
    expect_true("lse unequal exp n=" + std::to_string(m), rel <= 1e-12);
  }
}

int main() {
  const int64_t N = 4;
  check_short_log_sum_exp();
  check_special_aliased_adjoints();

  // -- var reference, every shape combination --
  auto lse2 = [](const std::vector<var>& a) {
    return stan::math::log_sum_exp(a[0], a[1]);
  };
  check_ref("lse2 vv", OP_LSE2, N, {A, B}, lse2);
  check_ref("lse2 vs", OP_LSE2, N, {A, {S}}, lse2);
  check_ref("lse2 sv", OP_LSE2, N, {{S}, B}, lse2);
  check_ref("lse2 ss", OP_LSE2, 1, {{S}, {U}}, lse2);

  auto ldiff = [](const std::vector<var>& a) {
    return stan::math::log_diff_exp(a[0], a[1]);
  };
  check_ref("log_diff_exp vv", OP_LOG_DIFF_EXP, N, {HI, LO}, ldiff);
  check_ref("log_diff_exp vs", OP_LOG_DIFF_EXP, N, {HI, {U}}, ldiff);
  check_ref("log_diff_exp sv", OP_LOG_DIFF_EXP, N, {{SHI}, LO}, ldiff);
  check_ref("log_diff_exp ss", OP_LOG_DIFF_EXP, 1, {{SHI}, {U}}, ldiff);

  // -- every partial, element by element --
  check_partials("lse2 vv", OP_LSE2, N, {A, B}, lse2);
  check_partials("lse2 vs", OP_LSE2, N, {A, {S}}, lse2);
  check_partials("lse2 sv", OP_LSE2, N, {{S}, B}, lse2);
  check_partials("lse2 ss", OP_LSE2, 1, {{S}, {U}}, lse2);
  check_partials("lse2 wide", OP_LSE2, N, {{1000.0, 999.0, -1e3, 0.1}, B},
                 lse2);
  check_partials("lse2 tie", OP_LSE2, N, {A, A}, lse2);

  check_partials("log_diff_exp vv", OP_LOG_DIFF_EXP, N, {HI, LO}, ldiff, 1);
  check_partials("log_diff_exp vs", OP_LOG_DIFF_EXP, N, {HI, {U}}, ldiff, 1);
  check_partials("log_diff_exp sv", OP_LOG_DIFF_EXP, N, {{SHI}, LO}, ldiff, 1);
  check_partials("log_diff_exp ss", OP_LOG_DIFF_EXP, 1, {{SHI}, {U}}, ldiff, 1);

  // -- bit-identical to the unrolled loop it replaces --
  check_bitwise("unroll lse2 vv", OP_LSE2, N, {A, B});
  check_bitwise("unroll lse2 vs", OP_LSE2, N, {A, {S}});

  check_reduce_rows();

  check_log_sum_exp();
  check_log_mix_and_lse_edges();
  check_softmax(4);
  check_softmax(37);
  return finish("test_mixture");
}
