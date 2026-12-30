// StanLIR MIR-lowered reductions, matrix algebra and discrete densities vs
// the graph kernel table; the discrete densities by the default tier's
// contract against 60-digit values.
#include <stanli/kernel_call.hpp>
#include <stanli/mir.hpp>
#include <stanli/optable.hpp>
#include <stanli/stanlir_lower_mir.hpp>
#include <stanli/stanlir_runner.hpp>

#include <stan/math.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace {

using namespace stanli;

// The reference-side kernel invoker: a throwaway KernelCall over a
// local register file, formerly runtime kernel_bridge.hpp. The runtime
// dispatches through the registry's own bridge now, so this harness
// lives with the test that needs a registry-independent baseline.
template <typename T>
void call_kernel(uint16_t opcode, uint8_t variant, uint8_t /*unused_mask*/,
                 std::vector<int> idata,
                 const std::vector<const std::vector<T>*>& in,
                 std::vector<T>& out) {
  const Kernel* kernel = find_kernel(opcode);
  if (kernel == nullptr)
    throw std::logic_error(std::string("kernel_bridge: unavailable opcode ") +
                           opcode_name(opcode));
  KernelCall call;
  call.opcode = opcode;
  call.variant = variant;
  call.n_in = (int8_t)in.size();
  int32_t total = 0;
  for (size_t k = 0; k < in.size(); ++k) {
    call.in[k] = total;
    call.in_len[k] = (int32_t)in[k]->size();
    total += call.in_len[k];
  }
  call.out = total;
  call.out_len = (int32_t)out.size();
  total += call.out_len;
  call.idata = std::move(idata);
  const int64_t scratch =
      kernel->scratch_size ? kernel->scratch_size(call_shape(call)) : 0;
  call.scratch = total;
  call.scratch_len = (int32_t)scratch;
  total += call.scratch_len;
  if (!bind_call(call))
    throw std::logic_error(std::string("kernel_bridge: unbound opcode ") +
                           opcode_name(opcode));

  std::vector<T> reg((size_t)total, T(0.0));
  for (size_t k = 0; k < in.size(); ++k)
    for (size_t i = 0; i < in[k]->size(); ++i)
      reg[(size_t)(call.in[k] + i)] = (*in[k])[i];

  run_call(call, reg.data(), nullptr);
  for (int i = 0; i < call.out_len; ++i)
    out[(size_t)i] = reg[(size_t)(call.out + i)];
}

using stanli::mir::Expr;
using stanli::mir::FunDef;
using stanli::mir::Stmt;
using stanli::mir::UnsizedLeaf;
using stanli::mir::UnsizedView;

int failures = 0;

template <typename T>
struct Val {
  std::vector<T> r;
  std::vector<int> i;
  std::vector<int64_t> dims;
  bool is_int = false;
};

// One test argument: a real/int scalar, vector or (with explicit dims) matrix.
struct Arg {
  bool is_int = false;
  std::vector<double> vals;
  std::vector<int64_t> dims;
};
Arg real(std::vector<double> v) {
  std::vector<int64_t> dims;
  if (v.size() != 1) dims = {(int64_t)v.size()};
  return {false, std::move(v), std::move(dims)};
}
Arg mat(std::vector<double> v, int64_t rows, int64_t cols) {
  return {false, std::move(v), {rows, cols}};
}
Arg ints(std::vector<int> v) {
  std::vector<int64_t> dims;
  if (v.size() != 1) dims = {(int64_t)v.size()};
  return {true, std::vector<double>(v.begin(), v.end()), std::move(dims)};
}

template <typename T>
Val<T> to_val(const Arg& a) {
  Val<T> v;
  v.r.assign(a.vals.begin(), a.vals.end());
  v.dims = a.dims;
  v.is_int = a.is_int;
  if (a.is_int) v.i.assign(a.vals.begin(), a.vals.end());
  return v;
}

// A fresh output Value of the same T as `a`'s elements, shaped as given.
template <typename VecOfVal>
auto out_like(VecOfVal& a, std::vector<int64_t> dims, size_t len) {
  std::decay_t<decltype(a[0])> r;
  r.dims = std::move(dims);
  r.r.resize(len);
  return r;
}

// Dispatches through call_kernel over the first n_in entries of `a`.
template <typename VecOfVal>
auto kernel(VecOfVal& a, size_t n_in, uint16_t opcode, uint8_t variant,
            std::vector<int> idata, std::vector<int64_t> out_dims,
            size_t out_len) {
  using T = typename decltype(a[0].r)::value_type;
  auto r = out_like(a, std::move(out_dims), out_len);
  std::vector<const std::vector<T>*> in;
  for (size_t k = 0; k < n_in; ++k) in.push_back(&a[k].r);
  call_kernel<T>(opcode, variant, 0x3f, idata, in, r.r);
  return r;
}

uint64_t ordered(double x) {
  uint64_t b;
  std::memcpy(&b, &x, sizeof(b));
  return (b >> 63) ? ~b : (b | (uint64_t(1) << 63));
}
bool close(double got, double want) {
  if (std::isnan(want)) return std::isnan(got);
  if (!std::isfinite(want) || !std::isfinite(got)) return got == want;
  const uint64_t g = ordered(got), w = ordered(want);
  return (g > w ? g - w : w - g) <= 2;
}
void expect_close(const std::string& what, double got, double want) {
  if (close(got, want)) return;
  ++failures;
  std::printf("FAIL %-40s got %.17g want %.17g\n", what.c_str(), got, want);
}
double sum_r(const std::vector<double>& r) {
  double s = 0;
  for (double x : r) s += x;
  return s;
}

// Reference log-density values to 60 digits (mpmath at mp.dps = 60, evaluated
// at the same binary inputs) for value-only contract checks.
struct Truth {
  const char* name;
  double lp;
};
const std::vector<Truth> kTruth = {
    {"bernoulli_lpmf", -2.428148315969391555249393},
    {"bernoulli_logit_lpmf", -3.017092472031114346522167},
    {"poisson_lpmf", -9.847484484290574720412373},
    {"poisson_log_lpmf", -7.664775642929616515490639},
    {"neg_binomial_2_lpmf", -8.393082432742638242310968},
    {"neg_binomial_2_log_lpmf", -7.588123888644611696570964},
    {"binomial_lpmf", -5.263607191846095179827618},
    {"binomial_logit_lpmf", -5.379860695746480842043512},
};
const Truth* truth_of(const std::string& name) {
  for (const Truth& t : kTruth)
    if (name == t.name) return &t;
  return nullptr;
}

// The default tier's contract (tools/hp/contract.py, with A = 0): y passes
// against the true value t when |y - t| <= max(20 U |t|, |c - t|), or when y
// is within 10 ULP of the reference c (the kernel, standing in for CmdStan).
void expect_contract(const std::string& what, double got, double ref,
                     double t) {
  const double U = std::ldexp(1.0, -53);
  const double S = std::fabs(t);
  const double err = std::fabs(got - t);
  const uint64_t g = ordered(got), c = ordered(ref);
  if (err <= std::max(20 * U * S, std::fabs(ref - t)) ||
      (g > c ? g - c : c - g) <= 10)
    return;
  ++failures;
  std::printf("FAIL %-40s got %.17g kernel %.17g true %.17g\n", what.c_str(),
              got, ref, t);
}

// call_shape fills KernelShape's fixed in_len array, so it accepts
// KernelShape::kMaxInputs inputs and rejects one more before it indexes
// the array. It carries the udata that the call's forward receives.
void check_call_shape() {
  auto expect = [](const char* what, bool ok) {
    if (ok) return;
    std::printf("FAIL call_shape: %s\n", what);
    ++failures;
  };
  const int max = KernelShape::kMaxInputs;
  int payload = 7;
  KernelCall call;
  call.opcode = OP_ADD;
  call.n_in = (int8_t)max;
  for (int k = 0; k < max; ++k) call.in_len[k] = 20 + k;
  call.out_len = 2;
  call.udata_owner = std::shared_ptr<void>(&payload, [](void*) {});
  const KernelShape shape = call_shape(call);
  expect("keeps six inputs",
         shape.n_in == max && shape.in_len[max - 1] == 20 + max - 1);
  expect("carries udata",
         shape.udata == call.udata_owner.get() && shape.udata == &payload);
  call.n_in = (int8_t)(max + 1);
  bool rejected = false;
  try {
    call_shape(call);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  expect("rejects seven inputs", rejected);
}

UnsizedView arg_view_of(const Arg& a) {
  if (a.is_int) {
    return a.dims.empty()
               ? UnsizedView{0, UnsizedLeaf::Int}
               : UnsizedView{(uint8_t)a.dims.size(), UnsizedLeaf::Int};
  }
  if (a.dims.empty()) return {0, UnsizedLeaf::Real};
  if (a.dims.size() == 1) return {0, UnsizedLeaf::Vector};
  return {0, UnsizedLeaf::Matrix};
}

UnsizedView result_view_of(const std::vector<int64_t>& dims) {
  if (dims.empty()) return {0, UnsizedLeaf::Real};
  if (dims.size() == 1) return {0, UnsizedLeaf::Vector};
  return {0, UnsizedLeaf::Matrix};
}

// Lowers name(args...) through StanLIR (compile_standalone_function) and
// compares value against expected(vals): within 2 ULP, or by the contract
// against kTruth where it holds the call.
template <typename Expected>
void check(const std::string& name, std::vector<Arg> args, Expected expected) {
  const Truth* truth = truth_of(name);
  std::vector<Val<double>> vals;
  for (auto& a : args) vals.push_back(to_val<double>(a));
  Val<double> ref = expected(vals);
  const UnsizedView res_view = result_view_of(ref.dims);

  FunDef f;
  f.name = "rhs";
  f.results = {res_view};
  Expr call;
  call.kind = Expr::FunApp;
  call.name = name;
  call.unsized = res_view;
  call.fn_lib = Expr::Lib::StanLib;
  std::vector<ir::CallbackArg> cb_args;
  std::vector<double> flat_in;
  for (size_t i = 0; i < args.size(); ++i) {
    const std::string nm = "a" + std::to_string(i);
    const UnsizedView av = arg_view_of(args[i]);
    f.arg_names.push_back(nm);
    f.arg_views.push_back(av);
    Expr v;
    v.kind = Expr::Var;
    v.name = nm;
    v.unsized = av;
    call.args.push_back(v);

    ir::CallbackArg ca;
    ca.is_int = args[i].is_int;
    ca.len = (int)args[i].vals.size();
    ca.dims = args[i].dims;
    if (args[i].dims.size() == 2 && !args[i].is_int) {
      ca.rows = (int)args[i].dims[0];
      ca.cols = (int)args[i].dims[1];
    }
    if (args[i].is_int) {
      ca.ints.assign(args[i].vals.begin(), args[i].vals.end());
    } else {
      flat_in.insert(flat_in.end(), args[i].vals.begin(), args[i].vals.end());
    }
    cb_args.push_back(std::move(ca));
  }
  Stmt ret;
  ret.kind = Stmt::Return;
  ret.has_init = true;
  ret.rhs = std::move(call);
  f.body = {std::move(ret)};
  const std::map<std::string, const FunDef*> defs{{f.name, &f}};

  const auto r = ir::compile_standalone_function(f, defs, cb_args, false);
  if (!r.ok) {
    ++failures;
    std::printf("FAIL %-40s compile refused: %s\n", name.c_str(),
                r.why.c_str());
    return;
  }
  ir::StanLirRunner run(r.program);
  std::vector<double> out((size_t)r.program->n_outputs());
  run.forward_values(flat_in.data(), out.data());
  if (out.size() != ref.r.size()) {
    ++failures;
    std::printf("FAIL %-40s size mismatch: got %zu want %zu\n", name.c_str(),
                out.size(), ref.r.size());
    return;
  }
  if (truth) {
    expect_contract(name + " StanLIR", sum_r(out), sum_r(ref.r), truth->lp);
  } else {
    for (size_t i = 0; i < out.size(); ++i) {
      expect_close(name + " StanLIR[" + std::to_string(i) + "]", out[i],
                   ref.r[i]);
    }
  }
}

// Reference Stan Math evaluators for the discrete LPMF checks.
template <typename Fn>
auto lpmf_ref(Fn fn) {
  return [fn](auto& a) {
    auto r = out_like(a, {}, 1);
    r.r[0] = fn(a);
    return r;
  };
}

}  // namespace

int main() {
  using namespace stanli;

  const std::vector<double> xs{0.7, -1.3, 2.1, 0.4, -0.6};
  const std::vector<double> as{0.5, -1.2, 2.0, 0.3, 1.1};
  const std::vector<double> bs{1.5, 0.7, -0.4, 2.2, -0.8};

  check("sum", {real(xs)},
        [](auto& a) { return kernel(a, 1, OP_SUM_VEC, 0, {}, {}, 1); });
  check("mean", {real(xs)},
        [](auto& a) { return kernel(a, 1, OP_MEAN, 0, {}, {}, 1); });
  check("sd", {real(xs)},
        [](auto& a) { return kernel(a, 1, OP_SD, 0, {}, {}, 1); });
  check("variance", {real(xs)},
        [](auto& a) { return kernel(a, 1, OP_VARIANCE, 0, {}, {}, 1); });
  check("prod", {real(xs)}, [](auto& a) {
    using T = typename decltype(a[0].r)::value_type;
    const uint8_t variant = std::is_same_v<T, stan::math::var> ? 2u : 1u;
    return kernel(a, 1, OP_PROD_VEC, variant, {}, {}, 1);
  });
  check("log_sum_exp", {real(xs)},
        [](auto& a) { return kernel(a, 1, OP_LOG_SUM_EXP, 0, {}, {}, 1); });
  check("dot_product", {real(as), real(bs)},
        [](auto& a) { return kernel(a, 2, OP_DOT, 0, {}, {}, 1); });
  check("dot_self", {real(as)}, [](auto& a) {
    using T = typename decltype(a[0].r)::value_type;
    auto r = out_like(a, {}, 1);
    const std::vector<const std::vector<T>*> in{&a[0].r, &a[0].r};
    call_kernel<T>(OP_DOT, 0, 0x3f, {}, in, r.r);
    return r;
  });
  check("squared_distance", {real(as), real(bs)}, [](auto& a) {
    using T = typename decltype(a[0].r)::value_type;
    auto diff = out_like(a, {}, a[0].r.size());
    const std::vector<const std::vector<T>*> sub_in{&a[0].r, &a[1].r};
    call_kernel<T>(OP_SUB, 0, 0x3f, {}, sub_in, diff.r);
    auto r = out_like(a, {}, 1);
    const std::vector<const std::vector<T>*> dot_in{&diff.r, &diff.r};
    call_kernel<T>(OP_DOT, 0, 0x3f, {}, dot_in, r.r);
    return r;
  });

  // spd: symmetric positive definite 3x3. gen: general invertible 3x3.
  const std::vector<double> spd{4, 1, 0, 1, 3, 1, 0, 1, 2};
  const std::vector<double> gen{2, 1, 0, 0, 3, 1, 1, 0, 2};
  const std::vector<double> rect{1, 2, 3, 0, 1, 1};
  const std::vector<double> v3{0.5, -0.3, 0.8};
  const std::vector<double> d2{0.3, -0.2};

  check("crossprod", {mat(rect, 3, 2)}, [](auto& a) {
    using T = typename decltype(a[0].r)::value_type;
    const uint8_t variant = std::is_same_v<T, stan::math::var> ? 1u : 0u;
    return kernel(a, 1, OP_CROSSPROD, variant, {3, 2}, {2, 2}, 4);
  });
  check("multiply_lower_tri_self_transpose", {mat(rect, 3, 2)}, [](auto& a) {
    using T = typename decltype(a[0].r)::value_type;
    const uint8_t variant = std::is_same_v<T, stan::math::var> ? 1u : 0u;
    return kernel(a, 1, OP_MULT_LOWER_TRI_SELF_TRANSPOSE, variant, {3, 2},
                  {3, 3}, 9);
  });
  check("tcrossprod", {mat(rect, 3, 2)}, [](auto& a) {
    using T = typename decltype(a[0].r)::value_type;
    auto transpose = out_like(a, {2, 3}, 6);
    const std::vector<const std::vector<T>*> t_in{&a[0].r};
    call_kernel<T>(OP_TRANSPOSE, 0, 0x3f, {3, 2}, t_in, transpose.r);
    auto r = out_like(a, {3, 3}, 9);
    const std::vector<const std::vector<T>*> g_in{&a[0].r, &transpose.r};
    call_kernel<T>(OP_GEMM, 0, 0x3f, {3, 2, 3}, g_in, r.r);
    return r;
  });
  check("cholesky_decompose", {mat(spd, 3, 3)},
        [](auto& a) { return kernel(a, 1, OP_CHOLESKY, 0, {3}, {3, 3}, 9); });
  check("inverse", {mat(gen, 3, 3)},
        [](auto& a) { return kernel(a, 1, OP_INVERSE, 0, {3}, {3, 3}, 9); });
  check("inverse_spd", {mat(spd, 3, 3)}, [](auto& a) {
    using T = typename decltype(a[0].r)::value_type;
    const uint8_t variant = std::is_same_v<T, stan::math::var> ? 1u : 0u;
    return kernel(a, 1, OP_INVERSE_SPD, variant, {3}, {3, 3}, 9);
  });
  check("log_determinant", {mat(gen, 3, 3)}, [](auto& a) {
    return kernel(a, 1, OP_LOG_DETERMINANT, 0, {3}, {}, 1);
  });
  check("matrix_exp", {mat(gen, 3, 3)},
        [](auto& a) { return kernel(a, 1, OP_MATRIX_EXP, 0, {3}, {3, 3}, 9); });
  check("diag_matrix", {real(v3)},
        [](auto& a) { return kernel(a, 1, OP_DIAG_MATRIX, 0, {}, {3, 3}, 9); });
  check("quad_form", {mat(spd, 3, 3), real(v3)}, [](auto& a) {
    using T = typename decltype(a[0].r)::value_type;
    const uint8_t variant =
        (uint8_t)(1u | (std::is_same_v<T, stan::math::var> ? 2u : 0u));
    return kernel(a, 2, OP_QUAD_FORM, variant, {3, 1}, {}, 1);
  });
  check("quad_form_sym", {mat(spd, 3, 3), real(v3)}, [](auto& a) {
    using T = typename decltype(a[0].r)::value_type;
    const uint8_t variant =
        (uint8_t)(1u | (std::is_same_v<T, stan::math::var> ? 2u : 0u));
    return kernel(a, 2, OP_QUAD_FORM_SYM, variant, {3, 1}, {}, 1);
  });
  check("add_diag", {mat(rect, 3, 2), real(d2)}, [](auto& a) {
    return kernel(a, 2, OP_ADD_DIAG, 0, {3, 2}, {3, 2}, 6);
  });
  check("multiply", {mat(rect, 3, 2), real(d2)}, [](auto& a) {
    using T = typename decltype(a[0].r)::value_type;
    auto r = out_like(a, {3}, 3);
    const std::vector<const std::vector<T>*> in{&a[0].r, &a[1].r};
    if constexpr (std::is_same_v<T, double>) {
      call_kernel<T>(OP_MATVEC, 0, 0x3f, {3, 2}, in, r.r);
    } else {
      call_kernel<T>(OP_GEMM, 0, 0x3f, {3, 2, 1}, in, r.r);
    }
    return r;
  });
  check("fma", {real(as), real(bs), real(xs)}, [](auto& a) {
    const size_t n = a[0].r.size();
    auto r = out_like(a, {(int64_t)n}, n);
    for (size_t i = 0; i < n; ++i)
      r.r[i] = stan::math::fma(a[0].r[i], a[1].r[i], a[2].r[i]);
    return r;
  });
  check("gp_exp_quad_cov", {real(xs), real({1.3}), real({0.9})}, [](auto& a) {
    const int64_t n = (int64_t)a[0].r.size();
    return kernel(a, 3, OP_GP_COV, kGpExpQuad, {(int)n, 1}, {n, n},
                  (size_t)(n * n));
  });

  check("bernoulli_lpmf",
        {ints({0, 1, 1, 0, 1}), real({0.3, 0.6, 0.7, 0.4, 0.5})},
        lpmf_ref([](auto& a) {
          return stan::math::bernoulli_lpmf<false>(a[0].i, a[1].r);
        }));
  check("bernoulli_logit_lpmf",
        {ints({0, 1, 1, 0, 1}), real({0.2, -0.5, 1.1, -0.3, 0.7})},
        lpmf_ref([](auto& a) {
          return stan::math::bernoulli_logit_lpmf<false>(a[0].i, a[1].r);
        }));
  check("poisson_lpmf",
        {ints({0, 2, 1, 3, 0}), real({1.2, 0.5, 2.0, 0.8, 1.5})},
        lpmf_ref([](auto& a) {
          return stan::math::poisson_lpmf<false>(a[0].i, a[1].r);
        }));
  check("poisson_log_lpmf",
        {ints({0, 2, 1, 3, 0}), real({0.1, -0.2, 0.3, 0.05, -0.1})},
        lpmf_ref([](auto& a) {
          return stan::math::poisson_log_lpmf<false>(a[0].i, a[1].r);
        }));
  check("neg_binomial_2_lpmf",
        {ints({0, 2, 1, 3, 0}), real({1.1, 0.7, 2.0, 0.9, 1.3}),
         real({2.0, 1.5, 3.0, 1.0, 2.5})},
        lpmf_ref([](auto& a) {
          return stan::math::neg_binomial_2_lpmf<false>(a[0].i, a[1].r, a[2].r);
        }));
  check("neg_binomial_2_log_lpmf",
        {ints({0, 2, 1, 3, 0}), real({0.2, -0.1, 0.4, 0.1, -0.2}),
         real({2.0, 1.5, 3.0, 1.0, 2.5})},
        lpmf_ref([](auto& a) {
          return stan::math::neg_binomial_2_log_lpmf<false>(a[0].i, a[1].r,
                                                            a[2].r);
        }));
  check("binomial_lpmf",
        {ints({1, 0, 2, 1, 3}), ints({3, 2, 4, 2, 5}),
         real({0.3, 0.4, 0.5, 0.6, 0.35})},
        lpmf_ref([](auto& a) {
          return stan::math::binomial_lpmf<false>(a[0].i, a[1].i, a[2].r);
        }));
  check("binomial_logit_lpmf",
        {ints({1, 0, 2, 1, 3}), ints({3, 2, 4, 2, 5}),
         real({-0.2, 0.1, 0.4, 0.3, -0.1})},
        lpmf_ref([](auto& a) {
          return stan::math::binomial_logit_lpmf<false>(a[0].i, a[1].i, a[2].r);
        }));

  check_call_shape();

  if (failures == 0)
    std::printf("test_stanlir_reduction_ops: all cases passed\n");
  return failures == 0 ? 0 : 1;
}
