// Every registered micro-op against the kernel call it stands for, on
// length-1 contexts: Kernel::fwd_micro against Kernel::forward, and
// Kernel::cached_micro against Kernel::backward. A micro-op must give the
// same bits, or throw the same exception, for every input and seed below,
// including signed zeros, subnormals and infinities. The retained loop's
// frozen stream and the executor's fused backward rely on this.
//
// One exception: when both results are NaN, their sign bits may differ.
// IEEE 754 leaves the sign of a NaN result unspecified. The test prints the
// opcodes where this happens.
//
// In the backward, it happens on arm64 for some unary and CDF kernels. Many
// of them start their delta with a negation, so the compiler may fold
// `adj += -(t)` into `adj -= t` inside the kernel but not across the
// micro-op's call; that cause is not verified. The executor's fused
// backward has used these micro-ops all along.
//
// In the forward, GCC on aarch64 gives OP_ADD and OP_MUL a different sign
// for (NaN, -NaN). An arm64 add or multiply of two NaNs returns the first
// operand's NaN, so the compiler may have swapped the operands of the
// commutative operation in one of the two paths; that cause is not
// verified either.
#include <stanli/kernel_types.hpp>
#include <stanli/optable.hpp>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <string>
#include <typeinfo>
#include <vector>

using namespace stanli;

static int failures = 0;

static void check(bool ok, const std::string& what) {
  if (ok) return;
  ++failures;
  std::printf("FAIL %s\n", what.c_str());
}

static bool same_bits(double a, double b) {
  return std::memcmp(&a, &b, sizeof(double)) == 0;
}

static const double kInf = std::numeric_limits<double>::infinity();
static const double kNaN = std::numeric_limits<double>::quiet_NaN();
static const double kTiny = std::numeric_limits<double>::denorm_min();

static const std::vector<double> kValues = {
    0.0,    -0.0,  1.0,    -1.0, 0.5,   -2.0, 3.7,   -0.999999, 1e-300, 1e308,
    -1e308, kTiny, -kTiny, kInf, -kInf, kNaN, -kNaN, 40.0,      -745.5};

struct Outcome {
  bool threw = false;
  std::string error;
  double value = 0;
};

static bool same(const Outcome& a, const Outcome& b) {
  if (a.threw || b.threw) return a.threw == b.threw && a.error == b.error;
  return same_bits(a.value, b.value);
}

static bool both_nan(const Outcome& a, const Outcome& b) {
  return !a.threw && !b.threw && std::isnan(a.value) && std::isnan(b.value);
}

template <class F>
static Outcome outcome(F&& f) {
  Outcome o;
  try {
    o.value = f();
  } catch (const std::exception& e) {
    o.threw = true;
    o.error = std::string(typeid(e).name()) + ": " + e.what();
  }
  return o;
}

static std::string name(uint16_t opcode) { return opcode_name(opcode); }

// ---- forward ---------------------------------------------------------------
static KernelCtx scalar_ctx(int n_in, uint8_t variant, double* in,
                            double* out) {
  KernelCtx c;
  c.n_in = n_in;
  c.variant = variant;
  for (int k = 0; k < n_in; ++k) c.in[k] = Desc{in + k, 1};
  c.out = Desc{out, 1};
  return c;
}

static void forward_case(uint16_t opcode, const Kernel& k, int n_in,
                         uint8_t variant, size_t& compared, bool& nan_sign) {
  const auto run = [&](const double* x) {
    double in[2] = {x[0], n_in > 1 ? x[1] : 0.0};
    double kernel_out = 0, micro_out = 0;
    KernelCtx kc = scalar_ctx(n_in, variant, in, &kernel_out);
    const Outcome a = outcome([&] {
      k.forward(kc);
      return kernel_out;
    });
    KernelCtx mc = scalar_ctx(n_in, variant, in, &micro_out);
    FwdMicro m{};
    check(k.fwd_micro(mc, m), name(opcode) + " fwd_micro accepts once more");
    const Outcome b = outcome([&] {
      run_fwd_micros(&m, &m + 1);
      return micro_out;
    });
    ++compared;
    if (same(a, b)) return;
    if (both_nan(a, b)) {
      nan_sign = true;
      return;
    }
    std::printf("  %s variant=%d x=(%.17g, %.17g): %s / %.17g vs %s / %.17g\n",
                name(opcode).c_str(), variant, in[0], in[1], a.error.c_str(),
                a.value, b.error.c_str(), b.value);
    check(false, name(opcode) + " forward micro-op matches its kernel");
  };
  for (double x : kValues) {
    if (n_in == 1) {
      const double one[1] = {x};
      run(one);
      continue;
    }
    for (double y : kValues) {
      const double two[2] = {x, y};
      run(two);
    }
  }
}

static void forward_tests() {
  size_t opcodes = 0, compared = 0;
  std::vector<std::string> nan_signs;
  for (uint16_t opcode = 1; opcode < OP_COUNT_; ++opcode) {
    const Kernel* k = find_kernel(opcode);
    if (!k || !k->fwd_micro) continue;
    ++opcodes;
    bool nan_sign = false;
    check(k->fwd_micro_forward == k->forward,
          name(opcode) + " fwd_micro describes the registered forward");
    // The builder decides from n_in, lengths and variant alone.
    size_t accepted = 0;
    for (int n_in = 1; n_in <= 2; ++n_in) {
      for (int variant = 0; variant < 256; ++variant) {
        double in[2] = {1.0, 2.0}, out = 0;
        KernelCtx c = scalar_ctx(n_in, static_cast<uint8_t>(variant), in, &out);
        FwdMicro m{};
        if (!k->fwd_micro(c, m)) continue;
        ++accepted;
        check(m.out == &out && m.a == in, name(opcode) + " micro operands");
        forward_case(opcode, *k, n_in, static_cast<uint8_t>(variant), compared,
                     nan_sign);
        // A vector output or operand is never a micro-op.
        double wide_in[4] = {1, 2, 3, 4}, wide_out[2] = {};
        KernelCtx wide =
            scalar_ctx(n_in, static_cast<uint8_t>(variant), wide_in, wide_out);
        wide.out.len = 2;
        for (int i = 0; i < n_in; ++i) wide.in[i] = Desc{wide_in + 2 * i, 2};
        check(!k->fwd_micro(wide, m), name(opcode) + " refuses vectors");
      }
    }
    check(accepted > 0, name(opcode) + " accepts some scalar context");
    if (nan_sign) nan_signs.push_back(name(opcode));
  }
  for (const auto& s : nan_signs)
    std::printf("NOTE forward %s: a NaN result can differ in sign\n",
                s.c_str());
  check(opcodes >= 10, "forward micro-ops are registered");
  std::printf("forward: %zu opcodes, %zu comparisons\n", opcodes, compared);
}

// ---- backward --------------------------------------------------------------
// Input counts for the families with a cached_micro, and the variant that
// marks every input active for the densities.
struct BackwardShape {
  int n_in = 0;
  bool density = false;
  int idata = -1;  // OP_INDEX: the selected position
};

static std::map<uint16_t, BackwardShape> backward_shapes() {
  std::map<uint16_t, BackwardShape> shapes;
#define STANLI_TEST_UNARY(code, fn, value, delta, topology) shapes[code] = {1};
  STANLI_SCALAR_UNARY_LIST(STANLI_TEST_UNARY)
#undef STANLI_TEST_UNARY
#define STANLI_TEST_DENSITY(code, fn, arity, ...) shapes[code] = {arity, true};
  STANLI_SCALAR_DENSITY_LIST(STANLI_TEST_DENSITY)
  STANLI_SCALAR_CDF_LIST(STANLI_TEST_DENSITY)
#undef STANLI_TEST_DENSITY
  for (uint16_t code : {OP_ADD, OP_SUB, OP_MUL, OP_LSE2, OP_LOG_DIFF_EXP})
    shapes[code] = {2};
  for (uint16_t code : {OP_NEG, OP_LOGV, OP_INV_LOGIT, OP_SQUARE, OP_LOG1M})
    shapes[code] = {1};
  shapes[OP_LOG_MIX] = {3};
  shapes[OP_INDEX] = {1, false, 0};
  return shapes;
}

// Rows of inputs; a row whose forward throws is skipped. Positive rows keep
// most densities in their domain.
static const std::vector<std::vector<double>> kRows = {
    {0.3, 1.7, 0.6, 2.2, 0.45, 1.1},  {0.8, 0.2, 1.3, 0.7, 3.0, 0.9},
    {-1.2, 0.8, 1.3, 0.2, 3.0, 0.9},  {2.5, 0.1, 4.0, 0.35, 1.5, 2.0},
    {0.0, 1.0, 0.5, 1.0, 0.5, 1.0},   {-0.0, 2.0, 0.25, 3.0, 0.75, 1.0},
    {kTiny, 1.0, 0.5, 2.0, 0.5, 1.0}, {30.0, 0.5, 2.0, 0.1, 0.2, 0.3},
    {-30.0, 0.5, 2.0, 0.1, 0.2, 0.3}, {kInf, 1.0, 0.5, 2.0, 0.5, 1.0},
    {kNaN, 1.0, 0.5, 2.0, 0.5, 1.0}};
static const std::vector<double> kSeeds = {1.0,  -0.0, 0.0,   2.5,
                                           kInf, kNaN, -kTiny};

struct Bound {
  Op op;
  std::vector<Slot> slots;
  std::vector<double> in, scratch;
  double out = 0;
  KernelCtx ctx;
};

// Runs the forward; false when it throws for these inputs.
static bool bind_forward(const Kernel& k, uint16_t opcode,
                         const BackwardShape& shape, uint8_t variant,
                         const std::vector<double>& row, bool shared,
                         Bound& b) {
  b.op = Op{};
  b.op.opcode = opcode;
  b.op.variant = variant;
  b.op.n_in = shape.n_in;
  for (int i = 0; i < shape.n_in; ++i) b.op.in[i] = i;
  b.op.out = shape.n_in;
  b.slots.assign(static_cast<size_t>(shape.n_in) + 1, Slot{0, 1});
  b.in.assign(row.begin(), row.begin() + shape.n_in);
  b.scratch.assign(
      static_cast<size_t>(k.scratch_size ? k.scratch_size(b.op, b.slots.data())
                                         : 0),
      0.0);
  static const int index_idata[1] = {0};
  b.ctx = KernelCtx{};
  b.ctx.n_in = shape.n_in;
  b.ctx.variant = variant;
  for (int i = 0; i < shape.n_in; ++i)
    b.ctx.in[i] = Desc{b.in.data() + (shared ? 0 : i), 1};
  b.ctx.out = Desc{&b.out, 1};
  b.ctx.scratch = b.scratch.empty() ? nullptr : b.scratch.data();
  if (shape.idata >= 0) {
    b.ctx.idata = index_idata;
    b.ctx.n_idata = 1;
  }
  try {
    k.forward(b.ctx);
  } catch (const std::exception&) {
    return false;
  }
  return true;
}

// The adjoints of the inputs after the kernel's backward and after the
// micro-ops, from the same starting values. `active` is a mask of inputs.
static bool backward_compare(const Kernel& k, uint16_t opcode,
                             const Bound& bound, unsigned active, bool shared,
                             double seed, bool& accepted, bool& nan_sign) {
  const int n = bound.ctx.n_in;
  std::vector<double> kernel_adj(6, 0.25), micro_adj(6, 0.25);
  const std::vector<double> scratch = bound.scratch;
  const auto wire = [&](KernelCtx& c, std::vector<double>& adj,
                        std::vector<double>& scr, double& seed_cell) {
    for (int i = 0; i < n; ++i)
      c.in_adj[i] =
          Desc{(active >> i) & 1u ? adj.data() + (shared ? 0 : i) : nullptr, 1};
    seed_cell = seed;
    c.out_adj = seed;
    c.out_adj_vec = Desc{&seed_cell, 1};
    if (!scr.empty()) c.scratch = scr.data();
  };
  KernelCtx kc = bound.ctx, mc = bound.ctx;
  std::vector<double> kernel_scratch = scratch, micro_scratch = scratch;
  double kernel_seed = 0, micro_seed = 0;
  wire(kc, kernel_adj, kernel_scratch, kernel_seed);
  wire(mc, micro_adj, micro_scratch, micro_seed);
  std::vector<BwdMicro> micros;
  if (!k.cached_micro(mc, micros)) {
    check(micros.empty(), name(opcode) + " a refusal appends nothing");
    return true;
  }
  accepted = true;
  k.backward(kc);
  for (const BwdMicro& m : micros) run_bwd_micro(m);
  for (int i = 0; i < 6; ++i) {
    if (same_bits(kernel_adj[i], micro_adj[i])) continue;
    if (std::isnan(kernel_adj[i]) && std::isnan(micro_adj[i])) {
      nan_sign = true;
      continue;
    }
    {
      std::printf(
          "  %s active=%u shared=%d seed=%.17g x0=%.17g adj[%d]: %.17g vs "
          "%.17g\n",
          name(opcode).c_str(), active, shared, seed, bound.in[0], i,
          kernel_adj[i], micro_adj[i]);
      return false;
    }
  }
  return true;
}

static void backward_tests() {
  const auto shapes = backward_shapes();
  size_t opcodes = 0, compared = 0;
  std::vector<std::string> skipped, nan_signs;
  for (uint16_t opcode = 1; opcode < OP_COUNT_; ++opcode) {
    const Kernel* k = find_kernel(opcode);
    if (!k || !k->cached_micro) continue;
    check(k->cached_micro_backward == k->backward,
          name(opcode) + " cached_micro describes the registered backward");
    const auto found = shapes.find(opcode);
    if (found == shapes.end()) {
      skipped.push_back(name(opcode));
      continue;
    }
    ++opcodes;
    const BackwardShape& shape = found->second;
    const unsigned all = (1u << shape.n_in) - 1u;
    // Every input active, only the first, and only the last.
    std::vector<unsigned> patterns = {all, 1u};
    if (shape.n_in > 1) patterns.push_back(1u << (shape.n_in - 1));
    size_t ran = 0;
    bool nan_sign = false;
    for (unsigned active : patterns) {
      const uint8_t variant =
          shape.density ? DensityMode{static_cast<uint8_t>(active)}.byte()
                        : uint8_t{0};
      for (bool shared : {false, true}) {
        // Both inputs on one cell, as in x * x.
        if (shared && (shape.n_in != 2 || active != all)) continue;
        bool accepted = false;
        for (const auto& row : kRows) {
          Bound bound;
          if (!bind_forward(*k, opcode, shape, variant, row, shared, bound))
            continue;
          for (double seed : kSeeds) {
            ++compared;
            ++ran;
            check(backward_compare(*k, opcode, bound, active, shared, seed,
                                   accepted, nan_sign),
                  name(opcode) + " backward micro-ops match the kernel");
          }
        }
        check(accepted, name(opcode) + " cached_micro accepts a scalar call");
      }
    }
    check(ran > 0, name(opcode) + " has a backward input in its domain");
    if (nan_sign) nan_signs.push_back(name(opcode));
  }
  for (const auto& s : skipped)
    std::printf("SKIP backward %s: no length-1 context in this test\n",
                s.c_str());
  for (const auto& s : nan_signs)
    std::printf("NOTE backward %s: a NaN adjoint can differ in sign\n",
                s.c_str());
  check(opcodes >= 20, "backward micro-ops are registered");
  std::printf("backward: %zu opcodes, %zu comparisons, %zu skipped\n", opcodes,
              compared, skipped.size());
}

static void log_softmax_edge_tests() {
  const Kernel* k = find_kernel(OP_LOG_SOFTMAX);
  check(k != nullptr, "OP_LOG_SOFTMAX registered");
  if (!k) return;
  auto run_case = [&](std::vector<double> x, std::vector<double> dy) {
    std::vector<double> y(x.size(), 0.0);
    std::vector<double> dx(x.size(), 0.0);
    KernelCtx ctx{};
    ctx.n_in = 1;
    ctx.in[0] = Desc{x.data(), static_cast<int64_t>(x.size())};
    ctx.out = Desc{y.data(), static_cast<int64_t>(y.size())};
    k->forward(ctx);
    ctx.in_adj[0] = Desc{dx.data(), static_cast<int64_t>(dx.size())};
    ctx.out_adj_vec = Desc{dy.data(), static_cast<int64_t>(dy.size())};
    k->backward(ctx);
    return dx;
  };
  // Cancelling 1e308 seeds must not overflow sum(dy) to +/-inf.
  {
    const std::vector<double> x = {0.0, 0.0, 0.0, 0.0};
    const std::vector<double> dy = {1e308, 1e308, -1e308, -1e308};
    const auto dx = run_case(x, dy);
    for (size_t i = 0; i < 4; ++i)
      check(dx[i] == dy[i],
            "log_softmax cancelling 1e308 seeds stay exact and finite");
  }
  // Large + small cancelling seeds must preserve unit-seed precision.
  {
    const std::vector<double> x = {0.0, 0.0, 0.0, 0.0};
    const std::vector<double> dy = {1e16, 1.0, -1e16, 1.0};
    const auto dx = run_case(x, dy);
    check(std::fabs(dx[1] - 0.5) < 1e-15 && std::fabs(dx[3] - 0.5) < 1e-15,
          "log_softmax [1e16, 1, -1e16, 1] preserves cancellation");
  }
  // Equal 1e308 seeds must multiply by p_i before unscaling so [1e308, 1e308]
  // yields exact 0.0 rather than overflowing sum(dy) to +inf.
  {
    const std::vector<double> x = {0.0, 0.0};
    const std::vector<double> dy = {1e308, 1e308};
    const auto dx = run_case(x, dy);
    check(dx[0] == 0.0 && dx[1] == 0.0,
          "log_softmax [1e308, 1e308] yields exact 0.0");
  }
  // Cancelling 1e308 seeds with a tiny residual 1e-100 must not underflow the
  // residual when scaled by 2^-max_exp.
  {
    const std::vector<double> x = {0.0, 0.0, 0.0, 0.0};
    const std::vector<double> dy = {0.0, 1e308, -1e308, 1e-100};
    const auto dx = run_case(x, dy);
    check(std::fabs(dx[0] - (-2.5e-101)) < 1e-115 &&
              std::fabs(dx[3] - 7.5e-101) < 1e-115,
          "log_softmax [0, 1e308, -1e308, 1e-100] preserves tiny residual");
  }
}

int main() {
  forward_tests();
  backward_tests();
  log_softmax_edge_tests();
  if (failures == 0) std::printf("test_micro OK\n");
  return failures != 0;
}
