// Crossover sweep for the sparse paths of OP_MATVEC and OP_GEMM
// (sparse_data_product.hpp): forward plus backward time of the dense kernel
// and of the same kernel given a compressed X, over shapes and nonzero
// fractions, for a general X and for a 0/1 X. The limits in
// SparseProductLimits come from this output.
//
//   bench_sparse_product [min_ms [shape_prefix]]
//
// Prints one line per case: dense ns, sparse ns, dense/sparse.
#include <stanli/optable.hpp>
#include <stanli/sparse_data_product.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace stanli {
void ensure_kernels_registered();  // kernel_registry.cpp
}

namespace {

using Clock = std::chrono::steady_clock;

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

// A column-major rows x cols X with about `density` nonzeros, placed by a
// fixed hash; 1.0 for a 0/1 X, else a non-dyadic value.
std::vector<double> sparse_x(int64_t rows, int64_t cols, double density,
                             bool indicator) {
  std::vector<double> x((size_t)(rows * cols), 0.0);
  uint64_t h = 0x9e3779b97f4a7c15ull;
  for (size_t i = 0; i < x.size(); ++i) {
    h ^= h << 13;
    h ^= h >> 7;
    h ^= h << 17;
    if ((double)(h >> 11) * 0x1.0p-53 < density)
      x[i] = indicator ? 1.0 : std::sin(0.37 * (double)i) + 1.5;
  }
  return x;
}

std::vector<double> filled(int64_t n, double phase) {
  std::vector<double> v((size_t)n);
  for (int64_t i = 0; i < n; ++i) v[(size_t)i] = std::sin(phase + 0.29 * i);
  return v;
}

void compare(int64_t rows, int64_t cols, int64_t cb, double density,
             bool indicator, double min_ms) {
  using namespace stanli;
  std::vector<double> x = sparse_x(rows, cols, density, indicator);
  SparseProductLimits any;
  any.min_elems = 0;
  any.max_density = any.max_indicator_density = 1.0;
  std::shared_ptr<const SparseDataMatrix> s =
      compress_sparse_data_matrix(x.data(), rows, cols, any);
  // cb == 0 is a matrix-vector product, with one column of B.
  const int64_t nb = std::max<int64_t>(cb, 1);
  std::vector<double> b = filled(cols * nb, 0.2), out((size_t)(rows * nb)),
                      adj = filled(cols * nb, 0.5),
                      dout = filled(rows * nb, 0.6);
  std::vector<int> idata = {(int)rows, (int)cols, (int)cb};
  ScratchArena work;
  EvalState eval;
  eval.work = &work;
  KernelCtx ctx;
  ctx.eval_state = &eval;
  ctx.n_in = 2;
  ctx.idata = idata.data();
  ctx.n_idata = cb > 0 ? 3 : 2;
  ctx.in[0] = {x.data(), rows * cols};
  ctx.in[1] = {b.data(), (int64_t)b.size()};
  ctx.out = {out.data(), (int64_t)out.size()};
  ctx.in_adj[0] = {nullptr, rows * cols};
  ctx.in_adj[1] = {adj.data(), (int64_t)adj.size()};
  ctx.out_adj_vec = {dout.data(), (int64_t)dout.size()};
  const Kernel* k = find_kernel(cb > 0 ? OP_GEMM : OP_MATVEC);
  auto run_once = [&] {
    work.reset();
    k->forward(ctx);
    k->backward(ctx);
  };
  ctx.udata = nullptr;
  const double td = ns_per_call(run_once, min_ms);
  ctx.udata = s.get();
  const double ts = ns_per_call(run_once, min_ms);
  char shape[64];
  if (cb > 0)
    std::snprintf(shape, sizeof shape, "%lldx%lldx%lld", (long long)rows,
                  (long long)cols, (long long)cb);
  else
    std::snprintf(shape, sizeof shape, "%lldx%lld", (long long)rows,
                  (long long)cols);
  std::printf(
      "%-6s %-16s %-9s density %.3f  dense %11.1f ns  sparse %11.1f "
      "ns  %.2fx\n",
      cb > 0 ? "gemm" : "matvec", shape, indicator ? "0/1" : "general",
      (double)s->nnz() / (rows * cols), td, ts, td / ts);
  std::fflush(stdout);
}

}  // namespace

int main(int argc, char** argv) {
  stanli::ensure_kernels_registered();
  const double min_ms = argc > 1 ? std::atof(argv[1]) : 20.0;
  // Optional second argument: only the shapes whose name starts with it.
  const std::string only = argc > 2 ? argv[2] : "";
  static const int kShapes[][3] = {
      {8, 8, 0},
      {16, 16, 0},
      {32, 8, 0},
      {64, 16, 0},
      {100, 10, 0},
      {100, 50, 0},
      {300, 40, 0},
      {1000, 10, 0},
      {1000, 100, 0},
      {5000, 24, 0},
      {10000, 100, 0},
      {100, 785, 10},
      {1000, 785, 10},
      {1000, 50, 4},
      {100, 20, 4},
      // GEMM shapes at which the dense kernel calls BLAS.
      {256, 64, 32},
      {1000, 100, 32},
      {512, 512, 64}};
  for (const auto& sh : kShapes) {
    const std::string name = std::to_string(sh[0]) + "x" +
                             std::to_string(sh[1]) +
                             (sh[2] > 0 ? "x" + std::to_string(sh[2]) : "");
    if (name.rfind(only, 0) != 0) continue;
    for (bool indicator : {false, true})
      for (double density :
           {0.005, 0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.25, 0.35, 0.5})
        compare(sh[0], sh[1], sh[2], density, indicator, min_ms);
  }
  return 0;
}
