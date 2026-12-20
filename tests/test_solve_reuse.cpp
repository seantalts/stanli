// The solve kernel keeps its QR factor in scratch between the forward and
// the backward. Compare that with recomputing the factor: at top level, in a
// program, and at one site that runs with a different divisor on every trip
// of a loop, and across executor copies.
#include "expect.hpp"
#include "oplist.hpp"
#include <stanli/optable.hpp>
#include <Eigen/Dense>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <tuple>
#include <vector>

using namespace stanli;
static Kernel original;
static void check(bool ok, const char* message) {
  if (!ok) {
    ++failures;
    std::printf("FAIL %s\n", message);
  }
}
static void recompute_forward(KernelCtx& ctx) {
  KernelCtx copy = ctx;
  copy.scratch = nullptr;
  original.forward(copy);
}
static void recompute_backward(KernelCtx& ctx) {
  KernelCtx copy = ctx;
  copy.scratch = nullptr;
  original.backward(copy);
}

static std::vector<double> evaluate(Executor& ex, int n, int k, int point) {
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < n; ++i)
      ex.params_data()[j * n + i] =
          i == j ? n + 1.0 + 0.1 * point : 0.01 * (i - 2 * j + point);
  for (int i = 0; i < n * k; ++i)
    ex.params_data()[n * n + i] = 0.02 * (i % 7 - point);
  std::vector<double> result(1 + ex.n_params());
  result[0] = ex.gradient(result.data() + 1);
  return result;
}
static bool identical(const std::vector<double>& a,
                      const std::vector<double>& b) {
  return a.size() == b.size() &&
         std::memcmp(a.data(), b.data(), a.size() * sizeof(double)) == 0;
}

// Cover a top-level kernel call, and a StanLIR program that calls the solve
// once and repeatedly, with a new divisor on each trip.
static ModelProgram call_program(int n, int k, int path) {
  const uint8_t variant = 13u | (k == 1 ? 2u : 0u);
  if (path == 0) {
    OpList g;
    const int a = g.add_slot(n * n, true), b = g.add_slot(n * k, true);
    g.result_slot = g.add_slot(1, false);
    const int solved = g.add_slot(n * k, false);
    g.add_op(OP_MDIVIDE_LEFT, {a, b}, solved, {n, k});
    g.ops.back().variant = variant;
    g.add_op(OP_SUM_VEC, {solved}, g.result_slot);
    return lower_oplist(g, {});
  }
  // The program calls the solve kernel and sums its result: once (path 1),
  // or in a loop whose every trip shifts the matrix's diagonal and solves
  // again, adding each sum to a total (path 2). The loop's reverse sweep
  // gives each trip's backward the factor that its own forward saved.
  ensure_kernels_registered();
  auto m = std::make_shared<ir::Module>();
  ir::Builder bld(*m);
  const uint32_t fn = bld.begin_function(ir::FunctionRole::LogProb);
  const int64_t n_par = (int64_t)n * n + (int64_t)n * k;
  const ir::ValueId q = bld.param(ir::Type::vec((int32_t)n_par), true, true);
  const auto range = [&](int64_t from, int64_t len) {
    std::vector<int32_t> idx;
    for (int64_t i = 0; i < len; ++i) idx.push_back((int32_t)(from + i));
    return bld.gather(q, bld.constant_ivec(idx));
  };
  const ir::ValueId A0 = range(0, (int64_t)n * n);
  const ir::ValueId B = range((int64_t)n * n, (int64_t)n * k);
  ir::KernelSite solve_site, reduce_site;
  check(ir::bind_kernel_site(OP_MDIVIDE_LEFT, variant, {n * n, n * k}, n * k,
                             {n, k}, nullptr, &solve_site),
        "solve kernel binds in a program");
  check(ir::bind_kernel_site(OP_SUM_VEC, 0, {n * k}, 1, {}, nullptr,
                             &reduce_site),
        "sum kernel binds in a program");
  const uint32_t solve_at = bld.add_site(std::move(solve_site));
  const uint32_t reduce_at = bld.add_site(std::move(reduce_site));
  const auto solve_sum = [&](ir::ValueId A) {
    const ir::ValueId solved =
        bld.call_kernel(solve_at, {A, B}, {ir::Type::vec(n * k)})[0];
    return bld.call_kernel(reduce_at, {solved}, {ir::Type::scalar()})[0];
  };
  ir::ValueId total;
  if (path == 1) {
    total = solve_sum(A0);
  } else {
    const std::vector<ir::ValueId> out = bld.for_loop(
        bld.constant_i32(1), bld.constant_i32(3), {A0, bld.constant(0.0)},
        [&](ir::ValueId, const std::vector<ir::ValueId>& carried) {
          const ir::ValueId sum =
              bld.binary(ir::BinaryOp::Add, carried[1], solve_sum(carried[0]));
          ir::ValueId A = carried[0];
          for (int i = 0; i < n; ++i) {
            const std::vector<ir::ValueId> at_diag{
                bld.constant_i32(i * (n + 1))};
            A = bld.insert(
                A, at_diag,
                bld.binary(ir::BinaryOp::Add, bld.extract(A, at_diag),
                           bld.constant(0.125)));
          }
          return std::vector<ir::ValueId>{A, sum};
        });
    total = out[1];
  }
  bld.target_add(total);
  bld.set_results({});
  auto prog = ir::make_program(m, fn, true, false);
  prog->kind = ir::ProgramKind::Function;
  prog->ins = {ir::LiveIn{"params", n_par, true, true}};
  prog->has_target = true;
  ModelProgram mp;
  mp.add_slot(n_par);
  mp.program = std::move(prog);
  return mp;
}

static void direct_and_program_calls() {
  for (int n : {2, 10, 55})
    for (int k : {1, 3})
      for (int path : {0, 1, 2}) {
        Kernel without = original;
        without.forward = recompute_forward;
        without.backward = recompute_backward;
        without.scratch_size = nullptr;
        kernel(OP_MDIVIDE_LEFT) = without;
        Executor expected(call_program(n, k, path));
        kernel(OP_MDIVIDE_LEFT) = original;
        Executor actual(call_program(n, k, path));
        for (int point : {0, 1, 2, 0}) {
          check(identical(evaluate(actual, n, k, point),
                          evaluate(expected, n, k, point)),
                "top-level and program call factors match recomputation");
          const double v = actual.forward_value_only();
          const double w = expected.forward_value_only();
          check(std::memcmp(&v, &w, sizeof(double)) == 0,
                "CALL value-only interleave preserves prim arithmetic");
        }
        Executor copy(actual);
        check(identical(evaluate(copy, n, k, 3), evaluate(expected, n, k, 3)),
              "top-level and program copies own their factors");
        check(identical(evaluate(actual, n, k, 4), evaluate(expected, n, k, 4)),
              "CALL copy evaluation leaves source factors independent");
      }
}

static void lu_scratch_and_qr_fallbacks() {
  constexpr int n = 20;
  constexpr int k = 3;
  int dims[] = {n, k};
  const uint8_t variant = 1u;  // active, matrix, both operands active
  KernelShape shape;
  shape.variant = variant;
  shape.idata = dims;
  shape.n_idata = 2;
  const int64_t scratch_len = original.scratch_size(shape);
  check(scratch_len == int64_t{n} * (n + 1) + 1,
        "left solve scratch reserves factor, pivots, and tag");

  const auto run_once = [&](const Eigen::MatrixXd& a, const Eigen::MatrixXd& b,
                            const Eigen::MatrixXd& g, bool use_scratch,
                            Eigen::MatrixXd& x, Eigen::MatrixXd& adj_a,
                            Eigen::MatrixXd& adj_b, double& tag_out) {
    x.setZero(n, k);
    adj_a.setZero(n, n);
    adj_b.setZero(n, k);
    std::vector<double> scratch(use_scratch ? (size_t)scratch_len : 0, 999.0);
    KernelCtx ctx;
    ctx.n_in = 2;
    ctx.idata = dims;
    ctx.n_idata = 2;
    ctx.variant = variant;
    ctx.in[0] = {const_cast<double*>(a.data()), a.size()};
    ctx.in[1] = {const_cast<double*>(b.data()), b.size()};
    ctx.in_adj[0] = {adj_a.data(), adj_a.size()};
    ctx.in_adj[1] = {adj_b.data(), adj_b.size()};
    ctx.out = {x.data(), x.size()};
    ctx.out_adj_vec = {const_cast<double*>(g.data()), g.size()};
    ctx.scratch = use_scratch ? scratch.data() : nullptr;
    original.forward(ctx);
    tag_out = use_scratch ? scratch.back() : -1.0;
    original.backward(ctx);
  };
  const auto eq_bytes = [](const Eigen::MatrixXd& p, const Eigen::MatrixXd& q) {
    return p.size() == q.size() &&
           std::memcmp(p.data(), q.data(), (size_t)p.size() * sizeof(double)) ==
               0;
  };

  Eigen::MatrixXd b(n, k), g(n, k);
  for (int i = 0; i < n * k; ++i) {
    b.data()[i] = 0.1 * ((i % 7) - 3);
    g.data()[i] = 0.05 * ((i % 5) - 2);
  }
  Eigen::MatrixXd well = Eigen::MatrixXd::Identity(n, n) * (n + 1.0);
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < n; ++i)
      if (i != j) well(i, j) = 0.02 * ((i - j) % 5);

  // Well-conditioned solve above kMaxDim takes PartialPivLU and writes LU tag.
  {
    Eigen::MatrixXd x1, aa1, ab1, x2, aa2, ab2;
    double tag1 = -1.0, tag2 = -1.0;
    run_once(well, b, g, true, x1, aa1, ab1, tag1);
    run_once(well, b, g, false, x2, aa2, ab2, tag2);
    check(tag1 == 1.0, "well-conditioned n=20 solve tags LU scratch");
    check(eq_bytes(x1, x2) && eq_bytes(aa1, aa2) && eq_bytes(ab1, ab2),
          "LU scratch matches scratchless LU recomputation bitwise");
  }

  // Singular, near-singular, off-diagonal NaN, and Inf RHS all fall back to QR.
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double inf = std::numeric_limits<double>::infinity();
  Eigen::MatrixXd singular = well;
  singular.row(1) = singular.row(0);
  Eigen::MatrixXd near_sing = Eigen::MatrixXd::Identity(n, n);
  near_sing(n - 1, n - 1) = 1e-11;
  Eigen::MatrixXd offdiag_nan = Eigen::MatrixXd::Identity(n, n);
  offdiag_nan(0, 1) = nan;
  Eigen::MatrixXd b_inf = b;
  b_inf(0, 0) = inf;

  for (const auto& [name, a, rhs] : {std::tuple{"singular", singular, b},
                                     std::tuple{"near-singular", near_sing, b},
                                     std::tuple{"off-diag NaN", offdiag_nan, b},
                                     std::tuple{"Inf RHS", well, b_inf}}) {
    Eigen::MatrixXd x1, aa1, ab1, x2, aa2, ab2;
    double tag1 = -1.0, tag2 = -1.0;
    run_once(a, rhs, g, true, x1, aa1, ab1, tag1);
    run_once(a, rhs, g, false, x2, aa2, ab2, tag2);
    check(tag1 == 0.0,
          (std::string(name) + " falls back to QR scratch tag").c_str());
    check(eq_bytes(x1, x2) && eq_bytes(aa1, aa2) && eq_bytes(ab1, ab2),
          (std::string(name) + " QR fallback matches scratchless bitwise")
              .c_str());
  }

  // Verify primal-read metadata declares B for scratchless recomputation.
  {
    const BackwardPrimalReads r_b_only = original.primal_reads(9u, 2u, 2);
    check(r_b_only.input_mask == 3u && r_b_only.output_mask == 0u,
          "mdivide_left primal_reads retains A and B when A is inactive");
    const BackwardPrimalReads r_both = original.primal_reads(1u, 3u, 2);
    check(r_both.input_mask == 3u && r_both.output_mask == 1u,
          "mdivide_left primal_reads retains A, B, and X when A is active");
  }

  const auto run_variant = [&](uint8_t var, int cols, const Eigen::MatrixXd& a,
                               const Eigen::MatrixXd& rhs,
                               const Eigen::MatrixXd& grad_out,
                               bool use_scratch, Eigen::MatrixXd& x,
                               Eigen::MatrixXd& adj_a, Eigen::MatrixXd& adj_b,
                               double& tag_out) {
    int vdims[] = {n, cols};
    KernelShape vshape;
    vshape.variant = var;
    vshape.idata = vdims;
    vshape.n_idata = 2;
    const int64_t slen = original.scratch_size(vshape);
    x.setZero(n, cols);
    adj_a.setZero(n, n);
    adj_b.setZero(n, cols);
    std::vector<double> scratch(use_scratch ? (size_t)slen : 0, 999.0);
    KernelCtx ctx;
    ctx.n_in = 2;
    ctx.idata = vdims;
    ctx.n_idata = 2;
    ctx.variant = var;
    ctx.in[0] = {const_cast<double*>(a.data()), a.size()};
    ctx.in[1] = {const_cast<double*>(rhs.data()), rhs.size()};
    const bool a_var = ((var >> 2u) & 3u) != 2u;
    const bool b_var = ((var >> 2u) & 3u) != 1u;
    if (a_var) ctx.in_adj[0] = {adj_a.data(), adj_a.size()};
    if (b_var) ctx.in_adj[1] = {adj_b.data(), adj_b.size()};
    ctx.out = {x.data(), x.size()};
    ctx.out_adj_vec = {const_cast<double*>(grad_out.data()), grad_out.size()};
    ctx.scratch = use_scratch ? scratch.data() : nullptr;
    original.forward(ctx);
    tag_out = use_scratch ? scratch.back() : -1.0;
    original.backward(ctx);
  };
  const auto qr_adj_b_ref = [&](const Eigen::MatrixXd& a,
                                const Eigen::MatrixXd& grad_out) {
    const Eigen::HouseholderQR<Eigen::MatrixXd> qr(a);
    return Eigen::MatrixXd(
        qr.householderQ() *
        Eigen::MatrixXd(
            qr.matrixQR().triangularView<Eigen::Upper>().transpose().solve(
                grad_out)));
  };

  // (a) A = I_20, finite B, divisor_var=false, G = (1, ..., 1, Inf):
  //     LU backward must fall back to QR so finite entries stay 1, not NaN.
  for (int cols : {1, k}) {
    const uint8_t var = static_cast<uint8_t>(9u | (cols == 1 ? 2u : 0u));
    const Eigen::MatrixXd eye = Eigen::MatrixXd::Identity(n, n);
    Eigen::MatrixXd b_fin = Eigen::MatrixXd::Ones(n, cols);
    Eigen::MatrixXd g_inf = Eigen::MatrixXd::Ones(n, cols);
    g_inf(n - 1, 0) = inf;
    const Eigen::MatrixXd want_ab = qr_adj_b_ref(eye, g_inf);
    Eigen::MatrixXd x1, aa1, ab1, x2, aa2, ab2;
    double tag1 = -1.0, tag2 = -1.0;
    run_variant(var, cols, eye, b_fin, g_inf, true, x1, aa1, ab1, tag1);
    run_variant(var, cols, eye, b_fin, g_inf, false, x2, aa2, ab2, tag2);
    check(tag1 == 1.0, "I_20 finite RHS forward tags LU scratch");
    check(eq_bytes(ab1, want_ab) && eq_bytes(ab2, want_ab),
          "I_20 Inf adjoint falls back to QR parity (no NaN contamination)");
  }

  // (b) A = 1e-308 * I_20, finite G overflowing intermediates:
  //     LU backward must fall back to QR cleanly for both cached/scratchless.
  for (int cols : {1, k}) {
    for (uint8_t base_var : {uint8_t{1u}, uint8_t{9u}}) {
      const uint8_t var =
          static_cast<uint8_t>(base_var | (cols == 1 ? 2u : 0u));
      const Eigen::MatrixXd tiny_eye = Eigen::MatrixXd::Identity(n, n) * 1e-308;
      // Finite X = 1.0 so forward takes LU; G = 2.0 overflows Y = 2e308->Inf.
      const Eigen::MatrixXd b_small =
          Eigen::MatrixXd::Constant(n, cols, 1e-308);
      const Eigen::MatrixXd g_ovf = Eigen::MatrixXd::Constant(n, cols, 2.0);
      const Eigen::MatrixXd want_ab = qr_adj_b_ref(tiny_eye, g_ovf);
      Eigen::MatrixXd x1, aa1, ab1, x2, aa2, ab2;
      double tag1 = -1.0, tag2 = -1.0;
      run_variant(var, cols, tiny_eye, b_small, g_ovf, true, x1, aa1, ab1,
                  tag1);
      run_variant(var, cols, tiny_eye, b_small, g_ovf, false, x2, aa2, ab2,
                  tag2);
      check(tag1 == 1.0, "1e-308*I_20 finite X forward tags LU scratch");
      check(eq_bytes(ab1, want_ab) && eq_bytes(ab2, want_ab),
            "1e-308*I_20 overflowing backward matches QR parity");
    }
  }

  // (c) variant=9/11 (divisor_var=false) with nonfinite B:
  //     scratchless backward must agree bitwise with forward+cached QR choice.
  for (int cols : {1, k}) {
    const uint8_t var = static_cast<uint8_t>(9u | (cols == 1 ? 2u : 0u));
    Eigen::MatrixXd b_c = b.leftCols(cols);
    Eigen::MatrixXd g_c = g.leftCols(cols);
    b_c(0, 0) = inf;
    Eigen::MatrixXd x1, aa1, ab1, x2, aa2, ab2;
    double tag1 = -1.0, tag2 = -1.0;
    run_variant(var, cols, well, b_c, g_c, true, x1, aa1, ab1, tag1);
    run_variant(var, cols, well, b_c, g_c, false, x2, aa2, ab2, tag2);
    check(tag1 == 0.0, "divisor_var=false Inf RHS tags QR scratch");
    check(eq_bytes(x1, x2) && eq_bytes(ab1, ab2),
          "divisor_var=false Inf RHS scratch matches scratchless bitwise");
  }

  // (d) Finite B where LU forward overflows (and QR forward stays finite):
  //     scratchless backward must run the same B/lu.solve(B) check for all
  //     active variants (both divisor_var=true and divisor_var=false).
  {
    Eigen::MatrixXd blk = Eigen::MatrixXd::Identity(n, n);
    blk(0, 1) = -1.0;
    blk(1, 0) = 1.0;
    for (uint8_t var :
         {uint8_t{1u}, uint8_t{3u}, uint8_t{5u}, uint8_t{7u}, uint8_t{9u},
          uint8_t{11u}, uint8_t{13u}, uint8_t{15u}}) {
      const int cols = (var & 2u) ? 1 : k;
      Eigen::MatrixXd b_d = Eigen::MatrixXd::Zero(n, cols);
      b_d(0, 0) = 1e308;
      b_d(1, 0) = -1e308;
      Eigen::MatrixXd g_d = Eigen::MatrixXd::Zero(n, cols);
      g_d(0, 0) = -0.1;
      g_d(1, 0) = -0.05;
      Eigen::MatrixXd x1, aa1, ab1, x2, aa2, ab2;
      double tag1 = -1.0, tag2 = -1.0;
      run_variant(var, cols, blk, b_d, g_d, true, x1, aa1, ab1, tag1);
      run_variant(var, cols, blk, b_d, g_d, false, x2, aa2, ab2, tag2);
      check(tag1 == 0.0,
            "finite-B LU-overflow forward falls back to QR scratch tag");
      check(eq_bytes(x1, x2) && eq_bytes(aa1, aa2) && eq_bytes(ab1, ab2),
            "finite-B LU-overflow scratch matches scratchless bitwise");
    }
  }
}

int main() {
  original = *find_kernel(OP_MDIVIDE_LEFT);
  check(original.scratch_size != nullptr,
        "plain-left solve retains its factorization");
  direct_and_program_calls();
  lu_scratch_and_qr_fallbacks();
  return finish("test_solve_reuse");
}
