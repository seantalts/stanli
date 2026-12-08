// The OP_DYNAMIC_SLICE kernel: a runtime index into an array of
// fixed-width blocks.
#include <stanli/kernel_types.hpp>
#include <stanli/optable.hpp>

#include <algorithm>
#include <cstdio>
#include <iterator>
#include <limits>
#include <stdexcept>

using namespace stanli;

static int failures = 0;

// The structural kernel selects fixed-width outer-array elements and
// scatters their adjoints back to the chosen block only.
static void test_dynamic_slice_kernel() {
  const Kernel* k = find_kernel(OP_DYNAMIC_SLICE);
  double base[6] = {10, 11, 20, 21, 30, 31};
  double index = 2.0, out[2] = {0, 0};
  double base_adj[6] = {0, 0, 0, 0, 0, 0};
  double out_adj[2] = {3, 5};
  const int idata[1] = {3};
  KernelCtx ctx;
  ctx.n_in = 2;
  ctx.in[0] = Desc{base, 6};
  ctx.in[1] = Desc{&index, 1};
  ctx.out = Desc{out, 2};
  ctx.idata = idata;
  ctx.n_idata = 1;
  k->forward(ctx);
  if (out[0] != 20 || out[1] != 21) {
    ++failures;
    std::printf("FAIL dynamic slice selected the wrong block\n");
  }
  ctx.in_adj[0] = Desc{base_adj, 6};
  ctx.out_adj_vec = Desc{out_adj, 2};
  k->backward(ctx);
  const double want_adj[6] = {0, 0, 3, 5, 0, 0};
  if (!std::equal(std::begin(base_adj), std::end(base_adj), want_adj)) {
    ++failures;
    std::printf("FAIL dynamic slice scattered to the wrong block\n");
  }
  for (double bad : {0.0, 1.5, 4.0, std::numeric_limits<double>::quiet_NaN()}) {
    index = bad;
    bool threw = false;
    try {
      k->forward(ctx);
    } catch (const std::out_of_range&) {
      threw = true;
    }
    if (!threw) {
      ++failures;
      std::printf("FAIL dynamic slice accepted invalid index %.17g\n", bad);
    }
  }
  KernelCtx malformed = ctx;
  malformed.in[0].len = 5;
  bool malformed_threw = false;
  try {
    k->forward(malformed);
  } catch (const std::logic_error&) {
    malformed_threw = true;
  }
  if (!malformed_threw) {
    ++failures;
    std::printf("FAIL dynamic slice accepted malformed geometry\n");
  }
}

int main() {
  test_dynamic_slice_kernel();
  if (failures == 0) std::printf("test_dynamic_index OK\n");
  return failures == 0 ? 0 : 1;
}
