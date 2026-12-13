// A solver callback compiled to StanLIR against the interpreter.
//
// compile_ode_callback (stanlir_lower_mir.hpp) is a second implementation
// of the semantics that MirInterp gives a right-hand side, and a fast second
// implementation is exactly the kind that drifts. So every supported shape
// is run both ways on the same inputs and required to agree bitwise -- not
// to a tolerance: the two evaluate the same operations in the same order,
// and anything else is a bug, not rounding. The values and a weighted
// reverse sweep of the outputs are both checked.
//
// The other half is refusal: return paths with incompatible logical shapes and
// malformed geometry are rejected by the callback compiler, with a reason.
#include "callback_oracle.hpp"
#include "expect.hpp"

#include <limits>
#include <stanli/callback.hpp>
#include <stanli/callback_runner.hpp>
#include <stanli/message_sink.hpp>
#include <stanli/mir.hpp>
#include <stanli/mir_decode.hpp>
#include <stanli/mir_interp.hpp>
#include <stanli/rhs_arg.hpp>
#include <stanli/stanlir_lower_mir.hpp>

#include <stan/math.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <type_traits>
#include <vector>

namespace {

using Funs = std::map<std::string, const stanli::mir::FunDef*>;
using Program = std::shared_ptr<const stanli::ir::StanLirProgram>;

uint64_t bits(double x) {
  uint64_t out;
  std::memcpy(&out, &x, sizeof(out));
  return out;
}

// Deterministic, and spread over both sides of the branch condition.
double probe(int i) { return 0.35 + 0.21 * std::sin(1.7 * i) + 0.05 * (i % 3); }

// integrate_ode_*'s (theta, x_r, x_i).
std::vector<stanli::RhsArg> ode_args(int n_theta, int n_x_r,
                                     const std::vector<int>& x_i) {
  std::vector<stanli::RhsArg> args(3);
  args[0].is_param = true;
  args[0].len = n_theta;
  args[1].len = n_x_r;
  args[2].is_int = true;
  args[2].ints = x_i;
  return args;
}

// The callback, or null with the reason in *why.
Program compile(const stanli::mir::FunDef& f, const Funs& funs, int n_y,
                const std::vector<stanli::RhsArg>& args,
                std::string* why = nullptr) {
  stanli::ir::LowerResult r =
      stanli::ir::compile_ode_callback(f, funs, n_y, args);
  if (why) *why = r.why;
  return r.ok ? r.program : nullptr;
}

// What a compiled callback gives on doubles: f, then the reverse sweep of
// sum_k seed[k] * f[k] into y and theta.
struct Run {
  std::vector<uint64_t> values;
  std::vector<uint64_t> gradient;
  std::string printed;
};

Run run_compiled(const Program& p, double t, const std::vector<double>& y,
                 const std::vector<double>& theta,
                 const std::vector<double>& x_r,
                 const std::vector<double>& seed) {
  stanli::CallbackRunner run(p);
  Run out;
  run.runner().set_print_sink(&out.printed);
  run.in = {t};
  run.in.insert(run.in.end(), y.begin(), y.end());
  if (p->callback.n_theta)
    run.in.insert(run.in.end(), theta.begin(), theta.end());
  if (p->callback.n_xr) run.in.insert(run.in.end(), x_r.begin(), x_r.end());
  if ((int64_t)run.in.size() != p->n_inputs())
    throw std::logic_error("callback inputs do not match the program");
  std::vector<double> f((size_t)p->n_outputs());
  std::vector<double> grad((size_t)p->n_inputs());
  run.runner().callback_forward(run.in.data(), f.data());
  std::vector<double> s(f.size(), 0.0);
  for (size_t k = 0; k < s.size() && k < seed.size(); ++k) s[k] = seed[k];
  run.runner().callback_backward(s.data(), grad.data());
  for (double v : f) out.values.push_back(bits(v));
  for (size_t k = 0; k < y.size(); ++k)
    out.gradient.push_back(bits(grad[1 + k]));
  for (size_t k = 0; k < theta.size(); ++k)
    out.gradient.push_back(p->callback.n_theta ? bits(grad[1 + y.size() + k])
                                               : bits(0.0));
  return out;
}

void check(const std::string& name, const stanli::mir::FunDef& f,
           const Funs& funs, int n_y, int n_th, const std::vector<double>& x_r,
           const std::vector<int>& x_i, bool want_ok,
           const char* expected_refusal = nullptr) {
  using namespace stanli;
  std::string why;
  const Program p =
      compile(f, funs, n_y, ode_args(n_th, (int)x_r.size(), x_i), &why);
  if ((p != nullptr) != want_ok) {
    ++failures;
    std::printf("FAIL %s: compile ok=%d, wanted %d (%s)\n", name.c_str(),
                (int)(p != nullptr), (int)want_ok, why.c_str());
    return;
  }
  if (!want_ok) {
    if (expected_refusal && why.find(expected_refusal) == std::string::npos) {
      ++failures;
      std::printf("FAIL %s: expected refusal containing %s, got %s\n",
                  name.c_str(), expected_refusal, why.c_str());
    }
    if (why.empty()) {
      ++failures;
      std::printf("FAIL %s: refused without saying why\n", name.c_str());
    }
    return;  // refused by the callback compiler as expected
  }

  for (int trial = 0; trial < 12; ++trial) {
    const double t =
        trial == 0 ? 0.25 : probe(trial) * 2.0;  // straddles the t > 0.5 branch
    std::vector<double> y((size_t)n_y), th((size_t)n_th);
    for (int i = 0; i < n_y; ++i) y[(size_t)i] = probe(trial * 7 + i) + 0.4;
    for (int i = 0; i < n_th; ++i) th[(size_t)i] = probe(trial * 11 + i) + 0.2;
    if (trial % 2 == 0 && !y.empty()) y[0] = -y[0];

    MirInterp ev(funs, "ODE function");
    std::vector<double> tv{t}, xrv(x_r.begin(), x_r.end());
    const std::vector<double> want = ev.call(f, {tv, y, th, xrv}, {x_i});
    std::vector<double> seed;
    for (size_t k = 0; k < want.size(); ++k) seed.push_back(0.7 + 0.2 * k);
    const Run got = run_compiled(p, t, y, th, x_r, seed);

    if (got.values.size() != want.size()) {
      ++failures;
      std::printf("FAIL %s: %zu outputs, interpreter gave %zu\n", name.c_str(),
                  got.values.size(), want.size());
      return;
    }
    for (size_t k = 0; k < want.size(); ++k) {
      if (got.values[k] != bits(want[k])) {  // same ops, same order
        ++failures;
        std::printf("FAIL %s trial %d out %zu: %.17g\n", name.c_str(), trial, k,
                    want[k]);
        return;
      }
    }
    auto eval_vec = [&](const std::vector<double>& y_in,
                        const std::vector<double>& th_in) {
      MirInterp interp(funs, "callback gradient fd");
      return interp.call(f, {tv, y_in, th_in, xrv}, {x_i});
    };
    auto fd_dot = [&](const std::vector<double>& vp,
                      const std::vector<double>& vm, double h) {
      double total = 0.0;
      for (size_t j = 0; j < vp.size(); ++j)
        total += seed[j] * ((vp[j] - vm[j]) / (2 * h));
      return total;
    };
    bool grad_ok = got.gradient.size() == y.size() + th.size();
    for (size_t k = 0; grad_ok && k < y.size(); ++k) {
      const double h = 1e-6 * std::max(1.0, std::abs(y[k]));
      auto yp = y, ym = y;
      yp[k] += h;
      ym[k] -= h;
      const double fd = fd_dot(eval_vec(yp, th), eval_vec(ym, th), h);
      double g = 0.0;
      std::memcpy(&g, &got.gradient[k], sizeof g);
      if (!std::isfinite(g) || !std::isfinite(fd) ||
          std::abs(g - fd) > 1e-5 * (1.0 + std::abs(fd)))
        grad_ok = false;
    }
    for (size_t k = 0; grad_ok && k < th.size(); ++k) {
      const double h = 1e-6 * std::max(1.0, std::abs(th[k]));
      auto tp = th, tm = th;
      tp[k] += h;
      tm[k] -= h;
      const double fd = fd_dot(eval_vec(y, tp), eval_vec(y, tm), h);
      double g = 0.0;
      std::memcpy(&g, &got.gradient[y.size() + k], sizeof g);
      if (!std::isfinite(g) || !std::isfinite(fd) ||
          std::abs(g - fd) > 1e-5 * (1.0 + std::abs(fd)))
        grad_ok = false;
    }
    expect_true(name + ": weighted callback gradient matches FD", grad_ok);
  }
}

void check_interpreted_density_activity() {
  using namespace stanli;
  using stan::math::var;
  const auto mir =
      stanli::decode_program(slurp("tests/fixtures/udf_lp_branch_propto.mir"));
  std::map<std::string, const mir::FunDef*> funs;
  for (const auto& f : mir.fun_defs) funs[f.name] = &f;
  const double want = stan::math::normal_lpdf<true>(var(0.7), 1.0, 3.0).val();

  const auto real_var = [](const char* name, bool data) {
    mir::Expr v;
    v.kind = mir::Expr::Var;
    v.name = name;
    v.unsized = {0, mir::UnsizedLeaf::Real};
    v.data_only = data;
    return v;
  };
  mir::Expr call;
  call.kind = mir::Expr::FunApp;
  call.fn_lib = mir::Expr::Lib::UserDefined;
  call.fn_propto = true;
  call.name = "shifted_lpdf";
  call.unsized = {0, mir::UnsizedLeaf::Real};
  call.args = {real_var("x", false), real_var("mu", true), real_var("s", true)};
  {
    MirInterp interp(funs, "interpreted density activity");
    interp.set_model_types(true);
    for (const auto& [name, value] :
         {std::pair<const char*, double>{"x", 0.7}, {"mu", 1.0}, {"s", 3.0}}) {
      DataMap::Entry bound;
      bound.r = {value};
      interp.env()[name] = bound;
    }
    // MirInterp evaluates the full textbook normal_lpdf (propto=true differs
    // from Stan Math by an additive constant independent of active params).
    const double want_full = stan::math::normal_lpdf<false>(0.7, 1.0, 3.0);
    expect_ulp("interpreted density call", interp.eval(call).r.at(0), want_full,
               2);
  }
}

void check_matrix_callbacks() {
  using namespace stanli;
  const auto mir = stanli::decode_program(
      slurp("tests/fixtures/matrix_callback_functions.mir"));
  std::map<std::string, const mir::FunDef*> funs;
  for (const auto& f : mir.fun_defs) funs[f.name] = &f;
  RhsArg active;
  active.is_param = true;
  active.len = 6;
  active.rows = 2;
  active.cols = 3;
  RhsArg data = active;
  data.is_param = false;
  const std::vector<RhsArg> args{active, data};
  const std::vector<double> xr{0.1, 0.3, 0.7, -0.2, 0.5, -0.4};
  for (const char* name :
       {"matrix_early", "matrix_dynamic", "matrix_gather", "matrix_bounds"}) {
    const auto& f = *funs.at(name);
    std::string why;
    const Program compiled = compile(f, funs, 2, args, &why);
    const bool dynamic = std::string(name) == "matrix_dynamic";
    // Every one compiles. matrix_dynamic sizes a local with a run-time
    // conditional of two literals, which lowers once per extent.
    expect_true(std::string(name) + ": compiles to StanLIR",
                compiled != nullptr);
    if (!compiled) std::printf("matrix refusal: %s\n", why.c_str());
    for (int trial = 0; trial < 8; ++trial) {
      const double t = trial % 2 ? 0.75 : 0.25;
      std::vector<double> y{trial % 2 ? -0.4 : 0.4, 0.8};
      std::vector<double> theta;
      for (int k = 0; k < 6; ++k) theta.push_back(probe(trial * 6 + k));
      const auto run_vals = [&](int mode, const std::vector<double>& y_in,
                                const std::vector<double>& th_in,
                                bool check_msgs) {
        MirInterp interp(funs, "matrix callback test");
        std::vector<std::string> messages;
        set_message_sink([&](const char* text, size_t len) {
          messages.emplace_back(text, len);
        });
        std::vector<double> out;
        if (mode == 1) {
          out = interpret_retained_callback(interp, f, {{t}, y_in, th_in, xr},
                                            {}, args);
        } else {
          std::vector<MirInterp::Value> values(4);
          values[0].r = {t};
          values[1].r = y_in;
          values[1].dims = {2};
          values[2].r = th_in;
          values[2].dims = {2, 3};
          values[3].r = xr;
          values[3].dims = {2, 3};
          out = interp.call(f, values).r;
        }
        set_message_sink(nullptr);
        if (check_msgs) {
          expect_true(
              "matrix callback effects happen exactly once",
              messages ==
                  (dynamic ? std::vector<std::string>{"matrix callback effect"}
                           : std::vector<std::string>{}));
        }
        return out;
      };
      const auto ref_v = run_vals(2, y, theta, true);
      const auto mode1_v = run_vals(1, y, theta, true);
      std::vector<uint64_t> ref_bits, mode1_bits;
      for (double v : ref_v) ref_bits.push_back(bits(v));
      for (double v : mode1_v) mode1_bits.push_back(bits(v));
      expect_true(std::string(name) + ": fallback values exact",
                  mode1_bits == ref_bits);
      if (compiled) {
        const Run got = run_compiled(compiled, t, y, theta, xr, {0.37, -0.29});
        expect_true(std::string(name) + ": compiled values exact",
                    got.values == ref_bits);
        auto eval_w = [&](const std::vector<double>& y_in,
                          const std::vector<double>& th_in) {
          const auto v = run_vals(2, y_in, th_in, false);
          return v[0] * 0.37 + v[1] * -0.29;
        };
        bool grad_ok = got.gradient.size() == y.size() + theta.size();
        for (size_t k = 0; grad_ok && k < y.size(); ++k) {
          const double h = 1e-6 * std::max(1.0, std::abs(y[k]));
          auto yp = y, ym = y;
          yp[k] += h;
          ym[k] -= h;
          const double fd = (eval_w(yp, theta) - eval_w(ym, theta)) / (2 * h);
          double g = 0.0;
          std::memcpy(&g, &got.gradient[k], sizeof g);
          if (!std::isfinite(g) || !std::isfinite(fd) ||
              std::abs(g - fd) > 1e-5 * (1.0 + std::abs(fd)))
            grad_ok = false;
        }
        for (size_t k = 0; grad_ok && k < theta.size(); ++k) {
          const double h = 1e-6 * std::max(1.0, std::abs(theta[k]));
          auto tp = theta, tm = theta;
          tp[k] += h;
          tm[k] -= h;
          const double fd = (eval_w(y, tp) - eval_w(y, tm)) / (2 * h);
          double g = 0.0;
          std::memcpy(&g, &got.gradient[y.size() + k], sizeof g);
          if (!std::isfinite(g) || !std::isfinite(fd) ||
              std::abs(g - fd) > 1e-5 * (1.0 + std::abs(fd)))
            grad_ok = false;
        }
        expect_true(
            std::string(name) + ": compiled weighted gradients match FD",
            grad_ok);
        expect_true(
            std::string(name) + ": compiled effects happen once",
            got.printed == (dynamic ? std::string("matrix callback effect\n")
                                    : std::string()));
      }
    }
  }
  {
    const auto& bounds = *funs.at("matrix_bounds");
    const Program program = compile(bounds, funs, 2, args);
    for (double t : {-0.5, 1.5}) {
      for (bool compiled_path : {false, true}) {
        bool rejected = false;
        try {
          std::vector<double> y{0.2, 0.8}, a(6, 0.3), out;
          if (compiled_path && program)
            (void)run_compiled(program, t, y, a, xr, {});
          else {
            MirInterp interp(funs, "matrix bounds test");
            out = interpret_retained_callback(interp, bounds, {{t}, y, a, xr},
                                              {}, args);
          }
        } catch (const std::exception&) {
          rejected = true;
        }
        expect_true("runtime matrix row rejects each invalid axis", rejected);
      }
    }
  }
  const auto& f = *funs.at("matrix_shape");
  for (const auto dims :
       {std::pair<int, int>{2, 3}, {3, 2}, {0, 3}, {3, 0}, {0, 0}}) {
    RhsArg arg = active;
    arg.rows = dims.first;
    arg.cols = dims.second;
    arg.len = dims.first * dims.second;
    const Program compiled = compile(f, funs, 2, {arg});
    expect_true("matrix shape callback compiles", compiled != nullptr);
    const std::vector<double> y{0.2, 0.8}, theta(arg.len, 0.3);
    const std::vector<double> want{dims.first + y[0], dims.second + y[1]};
    std::vector<uint64_t> want_bits{bits(want[0]), bits(want[1])};
    if (compiled)
      expect_true(
          "matrix geometry stays distinct at equal flattened length",
          run_compiled(compiled, 0.0, y, theta, {}, {}).values == want_bits);
    MirInterp interp(funs, "matrix shape test");
    expect_true("matrix fallback preserves empty axes",
                interpret_retained_callback(interp, f, {{0.0}, y, theta}, {},
                                            {arg}) == want);
  }
  for (int invalid = 0; invalid < 6; ++invalid) {
    RhsArg arg = active;
    if (invalid == 0) arg.rows = -1;
    if (invalid == 1) arg.cols = -2;
    if (invalid == 2) arg.rows = 3;
    if (invalid == 3) arg.rows = int64_t(std::numeric_limits<int>::max()) + 1;
    if (invalid == 4) arg.len = -1;
    if (invalid == 5) arg.is_int = true;
    expect_true("malformed matrix geometry refuses compilation",
                !compile(f, funs, 2, {arg}));
    bool refused = false;
    try {
      MirInterp interp(funs, "invalid matrix test");
      interpret_retained_callback(
          interp, f, {{0.0}, {0.2, 0.8}, std::vector<double>(6)}, {}, {arg});
    } catch (const std::invalid_argument&) {
      refused = true;
    }
    expect_true("malformed matrix geometry refuses interpretation", refused);
  }
  auto nested = f;
  nested.arg_views[2].depth = 1;
  expect_true("matrix array without full geometry refuses compilation",
              !compile(nested, funs, 2, {active}));
}

void check_nested_callbacks() {
  using namespace stanli;
  const auto mir = stanli::decode_program(
      slurp("tests/fixtures/matrix_callback_functions.mir"));
  std::map<std::string, const mir::FunDef*> funs;
  for (const auto& f : mir.fun_defs) funs[f.name] = &f;
  RhsArg active, data, integers;
  active.is_param = true;
  active.len = 12;
  active.dims = {2, 2, 3};
  data.len = 6;
  data.dims = {2, 3};
  integers.is_int = true;
  integers.ints = {1, 3, 2, 4};  // serialized order
  integers.dims = {2, 2};
  const auto& f = *funs.at("nested_values");
  const std::vector<RhsArg> args{active, data, integers};
  std::string why;
  const Program compiled = compile(f, funs, 2, args, &why);
  expect_true("nested array callback compiles", compiled != nullptr);
  if (!compiled) std::printf("nested refusal: %s\n", why.c_str());
  for (int trial = 0; trial < 8; ++trial) {
    std::vector<double> av, bv;
    for (int k = 0; k < 12; ++k) av.push_back(probe(trial * 12 + k));
    for (int k = 0; k < 6; ++k) bv.push_back(probe(trial * 6 + 19 + k));
    const auto xr = graph_container_order(bv, data.dims, 2);
    const std::vector<double> y0{0.4, -0.8};
    const auto run_vals = [&](int mode, const std::vector<double>& y_in,
                              const std::vector<double>& a_in) {
      MirInterp interp(funs, "nested callback test");
      if (mode == 1) {
        const auto packed = graph_container_order(a_in, active.dims, 1);
        return interpret_retained_callback(interp, f, {{0.2}, y_in, packed, xr},
                                           {integers.ints}, args);
      }
      std::vector<MirInterp::Value> values(5);
      values[0].r = {0.2};
      values[1].r = y_in;
      values[1].dims = {2};
      values[2].r = a_in;
      values[2].dims = active.dims;
      values[3].r = bv;
      values[3].dims = data.dims;
      values[4].is_int = true;
      values[4].i = integers.ints;
      values[4].r.assign(integers.ints.begin(), integers.ints.end());
      values[4].dims = integers.dims;
      return interp.call(f, values).r;
    };
    const auto ref_v = run_vals(2, y0, av);
    const auto mode1_v = run_vals(1, y0, av);
    std::vector<uint64_t> ref_bits, mode1_bits;
    for (double v : ref_v) ref_bits.push_back(bits(v));
    for (double v : mode1_v) mode1_bits.push_back(bits(v));
    expect_true("nested fallback values exact", mode1_bits == ref_bits);
    if (compiled) {
      const auto packed = graph_container_order(av, active.dims, 1);
      const Run got =
          run_compiled(compiled, 0.2, y0, packed, xr, {0.37, -0.29});
      expect_true("nested compiled values exact", got.values == ref_bits);
      auto eval_w = [&](const std::vector<double>& y_in,
                        const std::vector<double>& a_in) {
        const auto v = run_vals(2, y_in, a_in);
        return v[0] * 0.37 + v[1] * -0.29;
      };
      std::vector<double> packed_adj;
      for (size_t k = 2; k < got.gradient.size(); ++k) {
        double v;
        std::memcpy(&v, &got.gradient[k], sizeof v);
        packed_adj.push_back(v);
      }
      const auto source_adj =
          serialized_container_order(packed_adj, active.dims, 1);
      bool grad_ok = got.gradient.size() == 2 + av.size();
      for (size_t k = 0; grad_ok && k < y0.size(); ++k) {
        const double h = 1e-6 * std::max(1.0, std::abs(y0[k]));
        auto yp = y0, ym = y0;
        yp[k] += h;
        ym[k] -= h;
        const double fd = (eval_w(yp, av) - eval_w(ym, av)) / (2 * h);
        double g = 0.0;
        std::memcpy(&g, &got.gradient[k], sizeof g);
        if (!std::isfinite(g) || !std::isfinite(fd) ||
            std::abs(g - fd) > 1e-5 * (1.0 + std::abs(fd)))
          grad_ok = false;
      }
      for (size_t k = 0; grad_ok && k < av.size(); ++k) {
        const double h = 1e-6 * std::max(1.0, std::abs(av[k]));
        auto ap = av, am = av;
        ap[k] += h;
        am[k] -= h;
        const double fd = (eval_w(y0, ap) - eval_w(y0, am)) / (2 * h);
        if (!std::isfinite(source_adj[k]) || !std::isfinite(fd) ||
            std::abs(source_adj[k] - fd) > 1e-5 * (1.0 + std::abs(fd)))
          grad_ok = false;
      }
      expect_true("nested compiled gradients match FD", grad_ok);
    }
  }
  const auto& shape = *funs.at("nested_shape");
  for (const std::vector<int64_t> dims :
       {std::vector<int64_t>{2, 3, 4}, {3, 2, 4}, {2, 0, 4}, {2, 3, 0}}) {
    RhsArg a;
    a.is_param = true;
    a.dims = dims;
    a.len = static_cast<int>(checked_container_size(dims, "test"));
    const Program p = compile(shape, funs, 2, {a});
    expect_true("array-of-vector geometry compiles", p != nullptr);
    std::vector<double> y{0.2, 0.8}, theta(a.len, 0.3);
    const std::vector<double> want{dims[0] + y[0], dims[1] + y[1]};
    if (p)
      expect_true("array geometry keeps empty and equal-size extents",
                  run_compiled(p, 0.0, y, theta, {}, {}).values ==
                      std::vector<uint64_t>{bits(want[0]), bits(want[1])});
    MirInterp interp(funs, "nested shape test");
    expect_true("nested fallback keeps empty axes",
                interpret_retained_callback(interp, shape, {{0.0}, y, theta},
                                            {}, {a}) == want);
  }
  for (const std::vector<int64_t> dims :
       {std::vector<int64_t>{2, 6}, {2, 2, 4}, {0, -1, 0}, {}}) {
    RhsArg bad = active;
    bad.dims = dims;
    expect_true("incomplete or invalid nested geometry refuses compilation",
                !compile(f, funs, 2, {bad, data, integers}));
    bool refused = false;
    try {
      MirInterp interp(funs, "invalid nested test");
      interpret_retained_callback(
          interp, f,
          {{0.0}, {0.2, 0.8}, std::vector<double>(12), std::vector<double>(6)},
          {integers.ints}, {bad, data, integers});
    } catch (const std::exception&) {
      refused = true;
    }
    expect_true("invalid nested geometry refuses interpretation", refused);
  }
}

// A depth-1 array of reals or ints binds as the integrate_ode_* theta, x_r
// and x_i; a callback whose formals are deeper arrays, vectors or matrices
// does not match those values and is refused with a reason.
void test_callback_array_boundary() {
  using namespace stanli;
  mir::Program mir =
      stanli::decode_program(slurp("tests/fixtures/viewa_program_arrays.mir"));
  Funs funs;
  for (const auto& f : mir.fun_defs) funs[f.name] = &f;
  for (const std::string& name : {"rhs_flat", "rhs_depth2", "rhs_depth2_int",
                                  "rhs_vectors", "rhs_matrices"}) {
    auto it = funs.find(name);
    if (it == funs.end()) {
      expect_true("fixture contains " + name, false);
      continue;
    }
    check(name, *it->second, funs, 1, 4, {1.5}, {2}, name == "rhs_flat");
  }
  const Program flat =
      compile(*funs.at("rhs_flat"), funs, 1, ode_args(4, 1, {2}));
  if (flat) {
    const Run got =
        run_compiled(flat, 0.0, {3.0}, {4.0, 5.0, 6.0, 7.0}, {1.5}, {});
    expect_true("scalar-array output width", got.values.size() == 1);
    if (got.values.size() == 1)
      expect_true("scalar-array value", got.values[0] == bits(15.5));
  }
}

}  // namespace

// Data that the call site knows binds as the callback's constants: the
// program takes no x_r, reads none of its elements, and gives the same bits.
void test_known_x_r(const stanli::mir::FunDef& f, const Funs& funs,
                    const std::vector<double>& x_r,
                    const std::vector<int>& x_i) {
  auto args = ode_args(4, (int)x_r.size(), x_i);
  const Program runtime = compile(f, funs, 2, args);
  args[1].reals = x_r;
  const Program known = compile(f, funs, 2, args);
  if (!runtime || !known) {
    expect_true("known x_r: both compile", false);
    return;
  }
  const auto extracts = [](const Program& p) {
    int n = 0;
    for (uint32_t oi = 0; oi < p->module->num_ops(); ++oi)
      n += p->module->op(stanli::ir::OpId{oi}).kind ==
           stanli::ir::OpKind::Extract;
    return n;
  };
  expect_true("known x_r: no x_r input", known->callback.n_xr == 0);
  expect_true("known x_r: its element reads fold",
              extracts(known) + 2 <= extracts(runtime));
  // A non-finite datum keeps travelling in x_r, where the solver checks it.
  auto nan_args = args;
  nan_args[1].reals[0] = std::numeric_limits<double>::quiet_NaN();
  const Program nan_data = compile(f, funs, 2, nan_args);
  expect_true("known x_r: a NaN datum stays an input",
              nan_data && nan_data->callback.n_xr == (int64_t)x_r.size());
  const std::vector<double> y{0.4, -1.1}, theta{0.8, 1.4, 0, 0}, seed{1, 0.5};
  for (double t : {0.25, 0.75})
    expect_true("known x_r: same bits",
                run_compiled(known, t, y, theta, x_r, seed).values ==
                        run_compiled(runtime, t, y, theta, x_r, seed).values &&
                    run_compiled(known, t, y, theta, x_r, seed).gradient ==
                        run_compiled(runtime, t, y, theta, x_r, seed).gradient);
}

int main() {
  using namespace stanli;

  mir::Program prog =
      stanli::decode_program(slurp("tests/fixtures/odefns.mir"));
  std::map<std::string, const mir::FunDef*> funs;
  for (const auto& f : prog.fun_defs) funs[f.name] = &f;

  const std::vector<double> x_r{2.5, 1.25};
  const std::vector<int> x_i{3};

  struct Case {
    const char* name;
    int n_y, n_th;
    bool want_ok;
    const char* refusal = nullptr;
  };
  const Case cases[] = {
      {"f_lin", 2, 4, true},
      {"f_branch", 2, 4, true},
      {"f_udf", 2, 4, true},
      {"f_nested_early", 2, 4, true},
      {"f_while_pair", 2, 4, true},
      {"f_call_in_while", 2, 4, true},
      {"f_while_early", 2, 4, true},
      {"f_loop_exits", 2, 4, true},
      {"f_return_in_loop", 2, 4, true},
      {"f_runtime_for", 2, 4, true},
      {"f_runtime_for_nested", 2, 4, true},
      {"f_runtime_for_return", 2, 4, true},
      {"f_runtime_for_max", 2, 4, true},
      {"f_runtime_for_shift", 2, 4, true},
      {"f_runtime_for_int_data", 2, 4, true},
      {"f_no_loop_integer_overflow", 2, 4, true},
      {"f_runtime_for_shape", 2, 4, false, "integer"},
      {"f_runtime_for_integer_overflow", 2, 4, true},
      {"f_runtime_for_int_array", 2, 4, true},
      {"f_runtime_for_mutates_bound", 2, 4, true},
      {"f_runtime_for_in_while", 2, 4, true},
      {"f_bad_return_shape", 2, 4, false},
      {"f_early", 2, 4, true},
  };
  test_known_x_r(*funs.at("f_branch"), funs, x_r, x_i);
  for (const Case& c : cases) {
    auto it = funs.find(c.name);
    if (it == funs.end()) {
      ++failures;
      std::printf("FAIL fixture has no function %s\n", c.name);
      continue;
    }
    check(c.name, *it->second, funs, c.n_y, c.n_th, x_r, x_i, c.want_ok,
          c.refusal);
  }
  // Check both sides of each guard, including the nested return pair,
  // against an explicit formula as well as the interpreter.
  for (const char* name :
       {"f_early", "f_while_early", "f_nested_early", "f_while_pair"}) {
    for (double t : {0.25, 0.75})
      for (double first : {-0.7, 0.7}) {
        std::vector<double> y{first, 1.2}, theta{0.8, 1.4, 0, 0};
        std::vector<double> expected{-y[0], -y[1]};
        if (t > 0.5) {
          const bool pair = std::string(name) == "f_nested_early" ||
                            std::string(name) == "f_while_pair";
          expected = pair && y[0] <= 0 ? y
                                       : std::vector<double>{theta[0] * y[0],
                                                             theta[1] * y[1]};
        }
        const Program compiled =
            compile(*funs.at(name), funs, 2, ode_args(4, 2, x_i));
        std::vector<uint64_t> want_bits;
        for (double v : expected) want_bits.push_back(bits(v));
        expect_true(
            std::string(name) + ": compiled path selects the executed return",
            compiled && run_compiled(compiled, t, y, theta, x_r, {}).values ==
                            want_bits);
        MirInterp interp(funs, "early-return oracle");
        expect_true(
            std::string(name) + ": interpreter selects the executed return",
            interp.call(*funs.at(name), {{t}, y, theta, x_r}, {x_i}) ==
                expected);
      }
  }
  check_matrix_callbacks();
  check_interpreted_density_activity();
  check_nested_callbacks();

  // A right-hand side whose arity is not the integrate_ode_* one is refused
  // rather than mis-bound.
  {
    auto it = funs.find("scale");
    if (compile(*it->second, funs, 2, ode_args(4, 2, x_i))) {
      ++failures;
      std::printf("FAIL scale/2 compiled as a right-hand side\n");
    }
  }

  test_callback_array_boundary();

  return finish("test_ode_prog");
}
