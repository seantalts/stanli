// Crossover sweep for the accelerated dense kernels (STANLI_ACCELERATE):
// forward plus backward time of each plain kernel and its accelerated form
// at one size, on one thread. The thresholds in runtime/src/dense_blas.cpp
// come from this output.
//
//   bench_dense_blas [min_ms]
//
// Prints one line per op and size: plain ns, accelerated ns, plain/accelerated.
#include <stanli/dense_blas.hpp>
#include <stanli/optable.hpp>

#include <Eigen/Dense>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <vector>

#if defined(STANLI_ACCELERATE) && !defined(STANLI_NO_DEBUG_SWITCHES)
namespace {

using Mat = Eigen::MatrixXd;
using Clock = std::chrono::steady_clock;

Mat filled(int64_t r, int64_t c, double phase) {
  Mat m(r, c);
  for (int64_t j = 0; j < c; ++j)
    for (int64_t i = 0; i < r; ++i)
      m(i, j) = std::sin(phase + 0.37 * double(i) + 0.11 * double(j));
  return m;
}

// Best of 7 rounds, each long enough to resolve a few nanoseconds.
double ns_per_call(const std::function<void()>& f, double min_ms) {
  f();
  long reps = 1;
  for (;;) {
    const auto t0 = Clock::now();
    for (long r = 0; r < reps; ++r) f();
    const double ms =
        std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    if (ms >= min_ms) break;
    reps *= 2;
  }
  double best = 1e300;
  for (int round = 0; round < 7; ++round) {
    const auto t0 = Clock::now();
    for (long r = 0; r < reps; ++r) f();
    best = std::min(
        best,
        std::chrono::duration<double, std::nano>(Clock::now() - t0).count() /
            double(reps));
  }
  return best;
}

struct Case {
  stanli::ScratchArena work;
  stanli::EvalState eval;
  stanli::KernelCtx ctx;
  std::vector<std::vector<double>> buffers;
  std::vector<int> idata;
  Case() {
    eval.work = &work;
    ctx.eval_state = &eval;
  }
  double* add(int64_t len, double phase) {
    buffers.emplace_back((size_t)len);
    for (int64_t i = 0; i < len; ++i)
      buffers.back()[(size_t)i] = std::sin(phase + 0.29 * double(i));
    return buffers.back().data();
  }
};

void compare(const char* name, const char* shape, Case& c, uint16_t opcode,
             bool expect_blas, double min_ms) {
  using namespace stanli;
  const Kernel* k = find_kernel(opcode);
  auto run_once = [&] {
    c.work.reset();
    k->forward(c.ctx);
    k->backward(c.ctx);
  };
  // Each backward accumulates into its input adjoints; their values do not
  // affect the timing.
  setenv("STANLI_NO_ACCELERATE", "1", 1);
  const uint64_t bp = blas::call_count();
  run_once();
  const uint64_t plain_calls = blas::call_count() - bp;
  if (plain_calls != 0) {
    std::fprintf(stderr,
                 "bench_dense_blas: STANLI_NO_ACCELERATE=1 did not disable "
                 "BLAS for %s %s (%llu calls)\n",
                 name, shape, (unsigned long long)plain_calls);
    std::exit(2);
  }
  const double tp = ns_per_call(run_once, min_ms);

  unsetenv("STANLI_NO_ACCELERATE");
  const uint64_t bf = blas::call_count();
  run_once();
  const uint64_t fast_calls = blas::call_count() - bf;
  if (expect_blas && fast_calls == 0) {
    std::fprintf(stderr,
                 "bench_dense_blas: expected BLAS dispatch for %s %s but got "
                 "0 BLAS calls\n",
                 name, shape);
    std::exit(2);
  }
  if (!expect_blas && fast_calls != 0) {
    std::fprintf(stderr,
                 "bench_dense_blas: unexpected BLAS dispatch for %s %s "
                 "(%llu calls)\n",
                 name, shape, (unsigned long long)fast_calls);
    std::exit(2);
  }
  if (!expect_blas) {
    std::printf(
        "%-22s %-16s plain %12.1f ns  (below threshold, 0 BLAS calls)\n", name,
        shape, tp);
    std::fflush(stdout);
    return;
  }
  const double tf = ns_per_call(run_once, min_ms);
  std::printf("%-22s %-16s plain %12.1f ns  accelerated %12.1f ns  %.2fx\n",
              name, shape, tp, tf, tp / tf);
  std::fflush(stdout);
}

}  // namespace
#endif

int main(int argc, char** argv) {
#if !defined(STANLI_ACCELERATE)
  (void)argc;
  (void)argv;
  std::printf("bench_dense_blas needs a STANLI_ACCELERATE build\n");
  return 1;
#elif defined(STANLI_NO_DEBUG_SWITCHES)
  (void)argc;
  (void)argv;
  std::printf(
      "bench_dense_blas needs STANLI_DEBUG_SWITCHES=ON to toggle "
      "STANLI_NO_ACCELERATE\n");
  return 1;
#else
  using namespace stanli;
  if (!accelerated_kernels_active()) {
    std::printf("bench_dense_blas needs active accelerated kernels\n");
    return 1;
  }
  const double min_ms = argc > 1 ? std::atof(argv[1]) : 20.0;
  const blas::Thresholds& t = blas::thresholds();
  char shape[64];

  // gemm: square, and the rectangular shapes of corpus models.
  static const int kGemmShapes[][3] = {
      {4, 4, 4},       {6, 6, 6},       {8, 8, 8},       {10, 10, 10},
      {12, 12, 12},    {16, 16, 16},    {24, 24, 24},    {32, 32, 32},
      {48, 48, 48},    {64, 64, 64},    {96, 96, 96},    {128, 128, 128},
      {192, 192, 192}, {256, 256, 256}, {512, 512, 512}, {512, 128, 128},
      {512, 128, 512}, {1000, 10, 10},  {1000, 100, 10}, {100, 100, 100},
      {64, 64, 4},     {256, 256, 8},   {4096, 64, 64},  {32, 32, 512},
      {100, 2, 2},     {1000, 2, 1},    {2, 100, 2},     {4, 4, 100},
      {8, 8, 64},      {64, 8, 8},      {8, 64, 8},      {100, 3, 3},
      {20, 20, 2},     {16, 16, 1},     {64, 64, 1},     {3, 3, 1000},
      {14, 14, 14},    {24, 1000, 24},  {1000, 24, 24},  {24, 24, 1000},
      {24, 24, 24}};
  for (const auto& s : kGemmShapes) {
    Case c;
    c.idata = {s[0], s[1], s[2]};
    c.ctx.n_in = 2;
    c.ctx.idata = c.idata.data();
    c.ctx.n_idata = 3;
    const int64_t la = int64_t(s[0]) * s[1], lb = int64_t(s[1]) * s[2],
                  lo = int64_t(s[0]) * s[2];
    c.ctx.in[0] = {c.add(la, 0.1), la};
    c.ctx.in[1] = {c.add(lb, 0.2), lb};
    c.ctx.out = {c.add(lo, 0.3), lo};
    c.ctx.in_adj[0] = {c.add(la, 0.4), la};
    c.ctx.in_adj[1] = {c.add(lb, 0.5), lb};
    c.ctx.out_adj_vec = {c.add(lo, 0.6), lo};
    std::snprintf(shape, sizeof shape, "%dx%dx%d", s[0], s[1], s[2]);
    compare("gemm", shape, c, OP_GEMM,
            std::min({s[0], s[1], s[2]}) >= t.gemm_min_dim, min_ms);
  }

  // matrix-vector product with data X: rows x cols.
  static const int kMatvecShapes[][2] = {
      {32, 32},   {48, 48},    {64, 64},     {96, 96},     {128, 128},
      {256, 256}, {512, 512},  {1024, 1024}, {2048, 2048}, {100, 5},
      {100, 10},  {100, 24},   {100, 64},    {1000, 5},    {1000, 10},
      {1000, 16}, {1000, 24},  {1000, 32},   {1000, 64},   {1000, 100},
      {10000, 5}, {10000, 10}, {10000, 20},  {10000, 100}, {100000, 10},
      {5000, 24}, {20, 1000},  {5, 10000},   {256, 32},    {512, 32},
      {2048, 32}, {5000, 10},  {256, 64},    {300, 40},    {2000, 16}};
  for (const auto& s : kMatvecShapes) {
    Case c;
    c.idata = {s[0], s[1]};
    c.ctx.n_in = 2;
    c.ctx.idata = c.idata.data();
    c.ctx.n_idata = 2;
    const int64_t lx = int64_t(s[0]) * s[1];
    c.ctx.in[0] = {c.add(lx, 0.1), lx};
    c.ctx.in[1] = {c.add(s[1], 0.2), s[1]};
    c.ctx.out = {c.add(s[0], 0.3), s[0]};
    c.ctx.in_adj[0] = {nullptr, lx};
    c.ctx.in_adj[1] = {c.add(s[1], 0.5), s[1]};
    c.ctx.out_adj_vec = {c.add(s[0], 0.6), s[0]};
    std::snprintf(shape, sizeof shape, "%dx%d", s[0], s[1]);
    const bool matvec_blas =
        (s[0] >= t.gemv_min_rows && s[1] >= t.gemv_min_cols) ||
        (s[0] >= t.gemv_tall_min_rows && s[1] >= t.gemv_tall_min_cols);
    compare("matvec", shape, c, OP_MATVEC, matvec_blas, min_ms);
  }

  // normal_id_glm with data y and X, active alpha, beta and sigma (0x1c).
  static const int kGlmShapes[][2] = {
      {100, 4},   {236, 4},   {919, 2},    {1000, 10},  {1000, 24},
      {1000, 32}, {2000, 24}, {4096, 16},  {4096, 24},  {5000, 10},
      {5000, 24}, {10000, 5}, {10000, 10}, {10000, 24}, {20000, 24}};
  for (const auto& sh : kGlmShapes) {
    const int rows = sh[0], cols = sh[1];
    Case c;
    c.idata = {rows, cols, 0};
    c.ctx.n_in = 5;
    c.ctx.idata = c.idata.data();
    c.ctx.n_idata = 3;
    c.ctx.variant = 0x1c;
    const int64_t lx = int64_t(rows) * cols;
    c.ctx.in[0] = {c.add(rows, 0.1), rows};
    c.ctx.in[1] = {c.add(lx, 0.2), lx};
    double* alpha = c.add(1, 0.0);
    alpha[0] = 0.1;
    c.ctx.in[2] = {alpha, 1};
    c.ctx.in[3] = {c.add(cols, 0.4), cols};
    double* sigma = c.add(1, 0.0);
    sigma[0] = 0.8;
    c.ctx.in[4] = {sigma, 1};
    c.ctx.in_adj[0] = {nullptr, rows};
    c.ctx.in_adj[1] = {nullptr, lx};
    c.ctx.in_adj[2] = {c.add(1, 0.5), 1};
    c.ctx.in_adj[3] = {c.add(cols, 0.6), cols};
    c.ctx.in_adj[4] = {c.add(1, 0.7), 1};
    double out = 0;
    c.ctx.out = {&out, 1};
    c.ctx.out_adj = 1.0;
    c.ctx.scratch = c.add(rows + lx + 2 + cols, 0.0);
    std::snprintf(shape, sizeof shape, "%dx%d", rows, cols);
    compare("normal_id_glm", shape, c, OP_NORMAL_ID_GLM_LPDF,
            rows >= t.glm_min_rows && cols >= t.glm_min_cols, min_ms);
  }

  for (int n : {4,  8,  12, 16, 24,  32,  36,  40,  44,  48,
                56, 64, 80, 96, 128, 192, 256, 384, 512, 1024}) {
    const int64_t nn = int64_t(n) * n;
    Mat m = filled(n, n, 0.3);
    Mat a = (m * m.transpose()).eval() / double(n);
    a.diagonal().array() += 1.0;
    const Mat L = a.llt().matrixL();

    Case c;
    c.idata = {n};
    c.ctx.n_in = 1;
    c.ctx.idata = c.idata.data();
    c.ctx.n_idata = 1;
    double* in = c.add(nn, 0);
    std::copy(a.data(), a.data() + nn, in);
    c.ctx.in[0] = {in, nn};
    c.ctx.out = {c.add(nn, 0.1), nn};
    c.ctx.in_adj[0] = {c.add(nn, 0.2), nn};
    c.ctx.out_adj_vec = {c.add(nn, 0.3), nn};
    c.ctx.scratch = c.add(nn, 0.4);
    std::snprintf(shape, sizeof shape, "%d", n);
    compare("cholesky", shape, c, OP_CHOLESKY, n >= t.cholesky_min_n, min_ms);

    Case d;
    d.idata = {n, 1, 1, 0};
    d.ctx.n_in = 3;
    d.ctx.idata = d.idata.data();
    d.ctx.n_idata = 4;
    d.ctx.variant = 0x84;
    d.ctx.in[0] = {d.add(n, 0.5), n};
    d.ctx.in[1] = {d.add(n, 0.6), n};
    double* l = d.add(nn, 0);
    std::copy(L.data(), L.data() + nn, l);
    d.ctx.in[2] = {l, nn};
    d.ctx.in_adj[0] = {nullptr, n};
    d.ctx.in_adj[1] = {nullptr, n};
    d.ctx.in_adj[2] = {d.add(nn, 0.7), nn};
    double out = 0;
    d.ctx.out = {&out, 1};
    d.ctx.out_adj = 1.0;
    d.ctx.scratch = d.add(2 * n + nn, 0.8);
    compare("multi_normal_cholesky", shape, d, OP_MULTI_NORMAL_CHOL_LPDF,
            n >= t.tri_inverse_min_n, min_ms);
    // multi_normal with data y and active mu and covariance (0x86).
    Case e;
    e.idata = {n, 1, 1, 0};
    e.ctx.n_in = 3;
    e.ctx.idata = e.idata.data();
    e.ctx.n_idata = 4;
    e.ctx.variant = 0x86;
    e.ctx.in[0] = {e.add(n, 0.5), n};
    e.ctx.in[1] = {e.add(n, 0.6), n};
    double* s = e.add(nn, 0);
    std::copy(a.data(), a.data() + nn, s);
    e.ctx.in[2] = {s, nn};
    e.ctx.in_adj[0] = {nullptr, n};
    e.ctx.in_adj[1] = {e.add(n, 0.7), n};
    e.ctx.in_adj[2] = {e.add(nn, 0.7), nn};
    double out_e = 0;
    e.ctx.out = {&out_e, 1};
    e.ctx.out_adj = 1.0;
    e.ctx.scratch = e.add(2 * n + nn, 0.8);
    compare("multi_normal", shape, e, OP_MULTI_NORMAL_LPDF, n >= t.mn_cov_min_n,
            min_ms);
  }
  return 0;
#endif
}
