// The runtime computes exp and log of doubles with stanli::vmath, so that
// every path gives the same bits for the same op: the graph kernels, and the
// register program on doubles and on vars, which islands, the region map's
// scalar form and its lanes run. Each site must give vmath's bits, on inputs
// where vmath and this platform's libm differ as well as elsewhere.
#include "expect.hpp"
#include "vmath_known_answers.hpp"

#include <stanli/graph.hpp>
#include <stanli/kernel_types.hpp>
#include <stanli/optable.hpp>
#include <stanli/program.hpp>
#include <stanli/vmath.hpp>

#include <stan/math.hpp>

#include <cmath>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

double ours(bool is_log, double x) {
  return is_log ? stanli::vmath::log(x) : stanli::vmath::exp(x);
}
double libm(bool is_log, double x) {
  return is_log ? std::log(x) : std::exp(x);
}
const char* name(bool is_log) { return is_log ? "log" : "exp"; }

// Up to 24 inputs where vmath and libm differ, ordinary inputs where they
// agree, and special values.
std::vector<double> inputs(bool is_log) {
  std::vector<double> differ, agree;
  for (int i = 1; i < 200000 && differ.size() < 24; ++i) {
    const double x = is_log ? 0.25 + i * 1.37e-5 : -20 + i * 2.1e-4;
    const bool same = same_bits(ours(is_log, x), libm(is_log, x));
    if (!same)
      differ.push_back(x);
    else if (agree.size() < 9)
      agree.push_back(x);
  }
  std::printf("%s: %zu inputs where vmath and libm differ\n", name(is_log),
              differ.size());
  std::vector<double> x = differ;
  x.insert(x.end(), agree.begin(), agree.end());
  return x;
}

std::vector<double> specials(bool is_log) {
  if (is_log) return {0.0, -0.0, -1.0, 0x1p-1060, kInf, kNaN, 1.0};
  return {0.0, -kInf, kInf, kNaN, -800.0, 800.0, 0x1p-1060};
}

void expect_bits(const std::string& what, double got, double want) {
  expect_eq_or_both_nan(what, got, want);
}

// One OP_EXPV or OP_LOGV over x with x a parameter, its output summed into
// the result. Checks each output's bits, and each gradient entry: the
// output for exp and 1 / x for log.
void check_graph_op(bool is_log, const std::vector<double>& x, bool grads) {
  using namespace stanli;
  Graph g;
  const int64_t n = static_cast<int64_t>(x.size());
  const int in = g.add_slot(n, true);
  const int out = g.add_slot(n, false);
  const int lp = g.add_slot(1, false);
  g.add_op(is_log ? OP_LOGV : OP_EXPV, {in}, out);
  g.add_op(n == 1 ? OP_ADD_N : OP_SUM_VEC, {out}, lp);
  g.result_slot = lp;
  Executor ex(std::move(g));
  std::copy(x.begin(), x.end(), ex.value_ptr(in));
  std::vector<double> grad(x.size(), 0.0);
  ex.gradient(grad.data());
  const double* y = ex.value_ptr(out);
  for (size_t i = 0; i < x.size(); ++i) {
    char at[96];
    std::snprintf(at, sizeof at, "graph %s n=%zu (%a)", name(is_log), x.size(),
                  x[i]);
    expect_bits(at, y[i], ours(is_log, x[i]));
    if (grads)
      expect_bits(std::string(at) + " gradient", grad[i],
                  is_log ? 1.0 / x[i] : ours(false, x[i]));
  }
}

// A register program of one EXP or LOG per register, or one EXP_RANGE or
// LOG_RANGE over all of them, on doubles and on vars.
void check_program(bool is_log, bool range, const std::vector<double>& x,
                   bool grads) {
  using namespace stanli;
  const int n = static_cast<int>(x.size());
  Program p;
  p.n_regs = 2 * n;
  if (range) {
    p.code.emplace_back(is_log ? Program::LOG_RANGE : Program::EXP_RANGE, n, 0,
                        0, 0, n);
  } else {
    for (int i = 0; i < n; ++i)
      p.code.emplace_back(is_log ? Program::LOG : Program::EXP, n + i, i);
  }
  const std::string form = std::string(range ? "range " : "") + name(is_log);
  std::vector<double> reg(p.n_regs, 0.0);
  std::copy(x.begin(), x.end(), reg.begin());
  run_program(p, reg);
  for (int i = 0; i < n; ++i) {
    char at[96];
    std::snprintf(at, sizeof at, "program %s (%a)", form.c_str(), x[i]);
    expect_bits(at, reg[n + i], ours(is_log, x[i]));
  }
  for (int i = 0; i < n; ++i) {
    stan::math::nested_rev_autodiff nested;
    std::vector<stan::math::var> vr(p.n_regs, 0.0);
    for (int k = 0; k < n; ++k) vr[k] = x[k];
    run_program(p, vr);
    char at[96];
    std::snprintf(at, sizeof at, "program %s on var (%a)", form.c_str(), x[i]);
    expect_bits(at, vr[n + i].val(), ours(is_log, x[i]));
    if (!grads) continue;
    vr[n + i].grad();
    expect_bits(std::string(at) + " gradient", vr[i].adj(),
                is_log ? 1.0 / x[i] : ours(false, x[i]));
  }
}

// LSE_RANGE on vars: the value is Stan Math's log_sum_exp, and each partial
// is exp(x_k - value) with vmath's exp, as the graph kernel, the native
// adjoint and the region map's lanes form it.
void check_program_lse() {
  using namespace stanli;
  std::vector<double> x;
  for (int i = 0; i < 5000; ++i) x.push_back(-3 + i * 1.3e-3);
  const int n = static_cast<int>(x.size());
  Program p;
  p.n_regs = n + 1;
  p.code.emplace_back(Program::LSE_RANGE, n, 0, 0, 0, n);
  std::vector<double> reg(p.n_regs, 0.0);
  std::copy(x.begin(), x.end(), reg.begin());
  run_program(p, reg);
  stan::math::nested_rev_autodiff nested;
  std::vector<stan::math::var> vr(p.n_regs, 0.0);
  for (int k = 0; k < n; ++k) vr[k] = x[k];
  run_program(p, vr);
  expect_bits("program LSE_RANGE on var value", vr[n].val(), reg[n]);
  vr[n].grad();
  int differ = 0;
  for (int k = 0; k < n; ++k)
    differ +=
        !same_bits(std::exp(x[k] - reg[n]), stanli::vmath::exp(x[k] - reg[n]));
  std::printf("log_sum_exp: %d partials where vmath and libm differ\n", differ);
  for (int k = 0; k < n; ++k) {
    char at[96];
    std::snprintf(at, sizeof at, "program LSE_RANGE on var partial (%a)", x[k]);
    expect_bits(at, vr[k].adj(), stanli::vmath::exp(x[k] - reg[n]));
  }
}

// The known-answer hash through the OP_EXPV and OP_LOGV kernels, which are
// compiled as every kernel is and inline vmath's one-value form for short
// spans. Spans of 1 to 12 values take both that loop and the packets.
void check_kernel_known_answers() {
  using namespace stanli;
  for (bool is_log : {false, true}) {
    const Kernel* k = find_kernel(is_log ? OP_LOGV : OP_EXPV);
    if (!k) {
      expect_true(std::string(name(is_log)) + " kernel registered", false);
      continue;
    }
    std::vector<double> x = vmath_known_answers::inputs(is_log);
    std::vector<double> y(x.size());
    size_t len = 1;
    for (size_t i = 0; i < x.size(); i += len, len = len % 12 + 1) {
      const size_t m = std::min(len, x.size() - i);
      KernelCtx ctx;
      ctx.n_in = 1;
      ctx.in[0] = Desc{x.data() + i, static_cast<int64_t>(m)};
      ctx.out = Desc{y.data() + i, static_cast<int64_t>(m)};
      k->forward(ctx);
    }
    const uint64_t want =
        is_log ? vmath_known_answers::kLogHash : vmath_known_answers::kExpHash;
    expect_true(std::string(name(is_log)) + " kernel known-answer hash",
                vmath_known_answers::fnv(y) == want);
  }
}

}  // namespace

int main() {
  check_kernel_known_answers();
  check_program_lse();
  for (bool is_log : {false, true}) {
    const std::vector<double> x = inputs(is_log), s = specials(is_log);
    for (size_t n : {size_t{1}, x.size()})
      check_graph_op(is_log, std::vector<double>(x.begin(), x.begin() + n),
                     true);
    for (double v : s) check_graph_op(is_log, {v}, false);
    check_graph_op(is_log, s, false);
    for (bool range : {false, true}) {
      check_program(is_log, range, x, true);
      check_program(is_log, range, s, false);
    }
  }
  return finish("test_exp_log_sites");
}
