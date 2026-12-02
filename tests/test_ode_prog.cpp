// The compiled ODE right-hand side against the interpreter it replaces.
//
// compile_rhs is a second implementation of the same semantics, and a fast
// second implementation is exactly the kind that drifts. So every supported
// shape is run both ways on the same inputs and required to agree bitwise --
// not to a tolerance: the two evaluate the same operations in the same order,
// and anything else is a bug, not rounding.
//
// The other half is the fallback: return paths with incompatible logical
// shapes still refuse, with a reason, while supported early exits select the
// shared register compiler. Both values and weighted derivatives are checked.
#include "expect.hpp"

#include <stanli/mir_decode.hpp>
#include <stanli/mir.hpp>
#include <stanli/callback.hpp>
#include <stanli/message_sink.hpp>
#include <stanli/mir_interp.hpp>
#include <stanli/island.hpp>
#include <stanli/ode_prog.hpp>

#include <stan/math.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <type_traits>
#include <vector>

namespace {

uint64_t bits(double x) {
  uint64_t out;
  std::memcpy(&out, &x, sizeof(out));
  return out;
}

// Deterministic, and spread over both sides of the branch condition.
double probe(int i) { return 0.35 + 0.21 * std::sin(1.7 * i) + 0.05 * (i % 3); }

void check_generated_local(const std::string& name, const stanli::RhsProgram& p,
                           const stanli::IslandProg& generated, double t,
                           const std::vector<double>& y,
                           const std::vector<double>& theta,
                           const std::vector<double>& x_r) {
  using namespace stanli;
  const size_t width = y.size() + theta.size();
  std::vector<double> want_values(p.out_regs.size());
  std::vector<double> want_jacobian(p.out_regs.size() * width);
  {
    stan::math::nested_rev_autodiff nested;
    std::vector<stan::math::var> y_vars(y.begin(), y.end());
    std::vector<stan::math::var> theta_vars(theta.begin(), theta.end());
    std::vector<stan::math::var> outputs(p.out_regs.size());
    std::vector<stan::math::var> registers;
    run_rhs_into<stan::math::var>(p, t, y_vars.data(), theta_vars.data(),
                                  theta_vars.size(), x_r.data(), outputs.data(),
                                  registers);
    for (size_t output = 0; output < outputs.size(); ++output)
      want_values[output] = outputs[output].val();
    for (size_t output = 0; output < outputs.size(); ++output) {
      stan::math::grad(outputs[output].vi_);
      for (size_t input = 0; input < y.size(); ++input)
        want_jacobian[output * width + input] = y_vars[input].adj();
      for (size_t input = 0; input < theta.size(); ++input)
        want_jacobian[output * width + y.size() + input] =
            theta_vars[input].adj();
      if (output + 1 < outputs.size()) nested.set_zero_all_adjoints();
    }
  }

  std::vector<double> values((size_t)generated.n_regs);
  for (int i = 0; i < p.n_y; ++i) values[(size_t)(p.y0 + i)] = y[(size_t)i];
  for (int i = 0; i < p.n_th; ++i)
    values[(size_t)(p.th0 + i)] = theta[(size_t)i];
  values[(size_t)p.t_reg] = t;
  for (int i = 0; i < p.n_xr; ++i) values[(size_t)(p.xr0 + i)] = x_r[(size_t)i];
  run_program(generated, values);

  std::vector<double> got_values(p.out_regs.size());
  std::vector<double> got_jacobian(p.out_regs.size() * width);
  std::vector<double> adjoints((size_t)generated.adj.n_regs);
  for (size_t output = 0; output < p.out_regs.size(); ++output) {
    const int output_reg = generated.out_regs[output];
    got_values[output] = values[(size_t)output_reg];
    std::fill(adjoints.begin(), adjoints.end(), 0.0);
    adjoints[(size_t)generated.adj.adj_reg[(size_t)output_reg]] = 1.0;
    run_adjoint(generated, generated.adj, values.data(), adjoints.data());
    for (int input = 0; input < p.n_y; ++input) {
      const int reg = p.y0 + input;
      got_jacobian[output * width + (size_t)input] =
          adjoints[(size_t)generated.adj.adj_reg[(size_t)reg]];
    }
    for (int input = 0; input < p.n_th; ++input) {
      const int reg = p.th0 + input;
      got_jacobian[output * width + y.size() + (size_t)input] =
          adjoints[(size_t)generated.adj.adj_reg[(size_t)reg]];
    }
  }

  bool values_exact = got_values.size() == want_values.size();
  for (size_t i = 0; i < got_values.size() && values_exact; ++i)
    values_exact = bits(got_values[i]) == bits(want_values[i]);
  bool jacobian_exact = got_jacobian.size() == want_jacobian.size();
  for (size_t i = 0; i < got_jacobian.size() && jacobian_exact; ++i)
    jacobian_exact = bits(got_jacobian[i]) == bits(want_jacobian[i]);
  expect_true(name + ": generated local values are bitwise exact",
              values_exact);
  expect_true(name + ": generated local Jacobian is bitwise exact",
              jacobian_exact);
}

void check_exact_opcode_contract() {
  using namespace stanli;
  RhsProgram p;
  p.ok = true;
  p.t_reg = 0;
  p.y0 = 1;
  p.n_y = 2;
  p.th0 = 3;
  p.n_th = 3;
  p.xr0 = 6;
  p.n_xr = 2;
  p.n_regs = 8;
  auto alloc = [&](int len = 1) {
    const int reg = p.n_regs;
    p.n_regs += len;
    return reg;
  };
  auto emit = [&](Program::Code code, int a, int b = 0, int c = 0, int len = 0,
                  int out_len = 1) {
    const int dst = alloc(out_len);
    p.code.push_back(Program::Instr{code, dst, a, b, c, len});
    for (int i = 0; i < out_len; ++i) p.out_regs.push_back(dst + i);
  };

  p.pool = {0.375, -0.25, 1.5};
  emit(Program::CONST, 0);
  emit(Program::FILL, 1, 0, 0, 3, 3);
  emit(Program::CONSTR, 1, 0, 0, 2, 2);
  emit(Program::MOV, p.y0);
  emit(Program::MOVR, p.y0, 0, 0, 2, 2);
  for (Program::Code code :
       {Program::ADD, Program::SUB, Program::MUL, Program::DIV, Program::POW})
    emit(code, p.y0, p.th0);
  for (Program::Code code :
       {Program::NEG, Program::EXP, Program::LOG, Program::SQRT,
        Program::SQUARE, Program::INV, Program::FABS, Program::INV_LOGIT,
        Program::LOG1M, Program::LOG1P_EXP, Program::TANH})
    emit(code, code == Program::LOG1M ? p.th0 : p.y0);
  for (Program::Code code : {Program::GT, Program::GE, Program::LT, Program::LE,
                             Program::EQ, Program::NE})
    emit(code, p.y0, p.th0);
  emit(Program::LOG_RANGE, p.y0, 0, 0, 2, 2);
  emit(Program::EXP_RANGE, p.y0, 0, 0, 2, 2);
  emit(Program::LSE2, p.y0, p.y0 + 1);
  emit(Program::LOG_MIX, p.th0, p.y0, p.y0 + 1);
  emit(Program::FMA, p.y0, p.th0, p.xr0);

  std::string refusal;
  const std::shared_ptr<const IslandProg> generated =
      make_rhs_adjoint_program(p, &refusal);
  expect_true("exact opcode contract is eligible", (bool)generated);
  expect_true("exact opcode contract has no refusal", refusal.empty());
  if (generated)
    check_generated_local("exact opcode contract", p, *generated, 0.25,
                          {0.7, 1.2}, {0.3, 0.8, 1.1}, {0.4, 0.6});
}

void check(const std::string& name, const stanli::mir::FunDef& f,
           const std::map<std::string, const stanli::mir::FunDef*>& funs,
           int n_y, int n_th, const std::vector<double>& x_r,
           const std::vector<int>& x_i, bool want_ok, bool want_generated,
           const char* expected_refusal = nullptr) {
  using namespace stanli;
  RhsProgram p = compile_rhs(f, funs, n_y, n_th, (int)x_r.size(), x_i);
  if (p.ok != want_ok) {
    ++failures;
    std::printf("FAIL %s: compile ok=%d, wanted %d (%s)\n", name.c_str(),
                (int)p.ok, (int)want_ok, p.why.c_str());
    return;
  }
  const int canonical_n_regs = p.n_regs;
  const std::vector<Program::Instr> canonical_code = p.code;
  std::string refusal;
  const std::shared_ptr<const IslandProg> generated =
      make_rhs_adjoint_program(p, &refusal);
  bool canonical_unchanged =
      p.n_regs == canonical_n_regs && p.code.size() == canonical_code.size();
  for (size_t i = 0; i < p.code.size() && canonical_unchanged; ++i) {
    const Program::Instr& got = p.code[i];
    const Program::Instr& want = canonical_code[i];
    canonical_unchanged = got.code == want.code && got.dst == want.dst &&
                          got.a == want.a && got.b == want.b &&
                          got.c == want.c && got.len == want.len;
  }
  expect_true(name + ": derivative builder preserves canonical bytecode",
              canonical_unchanged);
  if (!want_ok) {
    if (expected_refusal && p.why.find(expected_refusal) == std::string::npos) {
      ++failures;
      std::printf("FAIL %s: expected refusal containing %s, got %s\n",
                  name.c_str(), expected_refusal, p.why.c_str());
    }
    if (p.why.empty()) {
      ++failures;
      std::printf("FAIL %s: refused without saying why\n", name.c_str());
    }
    expect_true(name + ": compiler refusal has no derivative payload",
                !generated);
    expect_true(name + ": compiler refusal is observable", !refusal.empty());
    return;  // the interpreter still serves it; the ODE kernel falls back
  }
  expect_true(name + ": generated derivative eligibility",
              (bool)generated == want_generated);
  expect_true(name + ": generated derivative disposition is observable",
              generated ? refusal.empty() : !refusal.empty());
  if (!generated && (name == "f_call_in_while" || name == "f_runtime_for"))
    expect_true(name + ": active loop refusal is observable", !refusal.empty());

  // The general region derivative engine supports forward-only branches even
  // though the stricter direct-RK eligibility contract still excludes them.
  IslandProg branch_adjoint;
  const bool check_branch_adjoint =
      name == "f_early" || name == "f_nested_early" || name == "f_loop_exits";
  if (check_branch_adjoint) {
    static_cast<Program&>(branch_adjoint) = static_cast<const Program&>(p);
    branch_adjoint.ins = {{p.t_reg, 1, -1, 0, false},
                          {p.y0, p.n_y, -1, 0, true},
                          {p.th0, p.n_th, -1, 0, true},
                          {p.xr0, p.n_xr, -1, 0, false}};
    expect_true(name + ": acyclic exit supports generated reverse",
                gen_adjoint(branch_adjoint));
  }

  for (int trial = 0; trial < 12; ++trial) {
    const double t =
        trial == 0 ? 0.25 : probe(trial) * 2.0;  // straddles the t > 0.5 branch
    std::vector<double> y((size_t)n_y), th((size_t)n_th);
    for (int i = 0; i < n_y; ++i) y[(size_t)i] = probe(trial * 7 + i) + 0.4;
    for (int i = 0; i < n_th; ++i) th[(size_t)i] = probe(trial * 11 + i) + 0.2;
    if (trial % 2 == 0 && !y.empty()) y[0] = -y[0];

    std::vector<double> got;
    std::vector<double> registers;
    run_rhs<double>(p, t, y.data(), th.data(), x_r.data(), got, registers);
    std::vector<double> got_into(p.out_regs.size());
    run_rhs_into<double>(p, t, y.data(), th.data(), x_r.data(), got_into.data(),
                         registers);
    if (got_into != got) {
      ++failures;
      std::printf("FAIL %s: caller-owned output differs\n", name.c_str());
      return;
    }

    MirInterp<double> ev(funs, "ODE function");
    std::vector<double> tv{t}, xrv(x_r.begin(), x_r.end());
    const std::vector<double> want = ev.call(f, {tv, y, th, xrv}, {x_i});

    if (got.size() != want.size()) {
      ++failures;
      std::printf("FAIL %s: %zu outputs, interpreter gave %zu\n", name.c_str(),
                  got.size(), want.size());
      return;
    }
    for (size_t k = 0; k < got.size(); ++k) {
      if (bits(got[k]) != bits(want[k])) {  // same ops, same order
        ++failures;
        std::printf("FAIL %s trial %d out %zu: %.17g vs %.17g\n", name.c_str(),
                    trial, k, got[k], want[k]);
        return;
      }
    }
    if (generated) check_generated_local(name, p, *generated, t, y, th, x_r);
    if (check_branch_adjoint && branch_adjoint.native_adj)
      check_generated_local(name + " branch", p, branch_adjoint, t, y, th, x_r);
    const auto gradient = [&](bool compiled) {
      stan::math::nested_rev_autodiff nested;
      using stan::math::var;
      std::vector<var> yv(y.begin(), y.end()), tv(th.begin(), th.end());
      std::vector<var> values;
      if (compiled) {
        std::vector<var> registers;
        run_rhs<var>(p, t, yv.data(), tv.data(), x_r.data(), values, registers);
      } else {
        MirInterp<var> ev(funs, "callback gradient reference");
        std::vector<var> xr(x_r.begin(), x_r.end());
        values = ev.call(f, {{var(t)}, yv, tv, xr}, {x_i});
      }
      var target = 0;
      for (size_t k = 0; k < values.size(); ++k)
        target += values[k] * (0.7 + 0.2 * k);
      target.grad();
      std::vector<uint64_t> result;
      for (auto v : yv) result.push_back(bits(v.adj()));
      for (auto v : tv) result.push_back(bits(v.adj()));
      return result;
    };
    expect_true(name + ": weighted callback gradient bits",
                gradient(true) == gradient(false));
  }
}

// Capture the observable result and the exact scalar tape written by one RHS
// replay. The staged case spells the old MirRhs path: promote all y/theta
// values first, then t, before entering the register machine. The direct case
// is the allocation-free path. Tape values as well as counts make moving one
// of those promotions across t visible even when the gradient is unchanged.
struct MixedRun {
  std::vector<uint64_t> values;
  std::vector<uint64_t> y_grads;
  std::vector<uint64_t> theta_grads;
  std::vector<uint64_t> chain_tape;
  std::vector<uint64_t> nochain_tape;
};

std::vector<uint64_t> tape_bits(const std::vector<stan::math::vari_base*>& tape,
                                size_t first) {
  std::vector<uint64_t> out;
  out.reserve(tape.size() - first);
  for (size_t i = first; i < tape.size(); ++i) {
    const auto* scalar = dynamic_cast<const stan::math::vari*>(tape[i]);
    if (!scalar) {
      ++failures;
      std::printf("FAIL mixed seed produced a non-scalar tape node\n");
      return {};
    }
    out.push_back(bits(scalar->val_));
  }
  return out;
}

template <bool YAutodiff, bool ThetaAutodiff, bool Staged, bool Into = false>
MixedRun mixed_run(const stanli::RhsProgram& p, double t,
                   const std::vector<double>& y_values,
                   const std::vector<double>& theta_values,
                   const std::vector<double>& x_r) {
  using T_y = std::conditional_t<YAutodiff, stan::math::var, double>;
  using T_theta = std::conditional_t<ThetaAutodiff, stan::math::var, double>;
  using T = stan::return_type_t<T_y, T_theta>;

  stan::math::nested_rev_autodiff nested;
  std::vector<T_y> y(y_values.begin(), y_values.end());
  std::vector<T_theta> theta(theta_values.begin(), theta_values.end());
  auto* stack = stan::math::ChainableStack::instance_;
  const size_t chain_first = stack->var_stack_.size();
  const size_t nochain_first = stack->var_nochain_stack_.size();

  std::vector<T> out;
  std::vector<T> registers;
  if constexpr (Into) {
    out.resize(p.out_regs.size());
    stanli::run_rhs_into<T>(p, t, y.data(), theta.data(), theta.size(),
                            x_r.data(), out.data(), registers);
  } else if constexpr (Staged) {
    std::vector<T> staged_y(y.begin(), y.end());
    std::vector<T> staged_theta(theta.begin(), theta.end());
    const T staged_t(t);
    stanli::run_rhs<T>(p, staged_t, staged_y.data(), staged_theta.data(),
                       staged_theta.size(), x_r.data(), out, registers);
  } else {
    stanli::run_rhs<T>(p, t, y.data(), theta.data(), theta.size(), x_r.data(),
                       out, registers);
  }

  MixedRun run;
  for (const T& value : out)
    run.values.push_back(bits(stan::math::value_of(value)));
  run.chain_tape = tape_bits(stack->var_stack_, chain_first);
  run.nochain_tape = tape_bits(stack->var_nochain_stack_, nochain_first);

  if constexpr (std::is_same_v<T, stan::math::var>) {
    const stan::math::var root = out.at(0) * 0.37 + out.at(1) * -0.29;
    stan::math::grad(root.vi_);
  }
  run.y_grads.reserve(y.size());
  for (size_t i = 0; i < y.size(); ++i) {
    if constexpr (YAutodiff)
      run.y_grads.push_back(bits(y[i].adj()));
    else
      run.y_grads.push_back(bits(0.0));
  }
  run.theta_grads.reserve(theta.size());
  for (size_t i = 0; i < theta.size(); ++i) {
    if constexpr (ThetaAutodiff)
      run.theta_grads.push_back(bits(theta[i].adj()));
    else
      run.theta_grads.push_back(bits(0.0));
  }
  return run;
}

template <bool YAutodiff, bool ThetaAutodiff>
void check_mixed_seed(const stanli::RhsProgram& p, const char* label) {
  const std::vector<double> y{1.1, 0.7};
  // The fifth value models lower_ode_variadic's unread scalar placeholder.
  // The program consumes four, but the old staging vector promoted all five.
  const std::vector<double> theta{0.2, 0.35, 0.17, 0.41, 19.25};
  const std::vector<double> x_r{2.5, 1.25};
  const MixedRun staged =
      mixed_run<YAutodiff, ThetaAutodiff, true>(p, 0.73, y, theta, x_r);
  const MixedRun direct =
      mixed_run<YAutodiff, ThetaAutodiff, false>(p, 0.73, y, theta, x_r);
  const MixedRun into =
      mixed_run<YAutodiff, ThetaAutodiff, false, true>(p, 0.73, y, theta, x_r);
  const std::string prefix = std::string("mixed seed ") + label + ": ";
  expect_true(prefix + "output bits", direct.values == staged.values);
  expect_true(prefix + "y gradient bits", direct.y_grads == staged.y_grads);
  expect_true(prefix + "theta gradient bits",
              direct.theta_grads == staged.theta_grads);
  expect_true(prefix + "chain tape order",
              direct.chain_tape == staged.chain_tape);
  expect_true(prefix + "nochain tape order",
              direct.nochain_tape == staged.nochain_tape);
  expect_true(prefix + "caller-owned output bits",
              into.values == staged.values);
  expect_true(prefix + "caller-owned y gradient bits",
              into.y_grads == staged.y_grads);
  expect_true(prefix + "caller-owned theta gradient bits",
              into.theta_grads == staged.theta_grads);
  expect_true(prefix + "caller-owned chain tape order",
              into.chain_tape == staged.chain_tape);
  expect_true(prefix + "caller-owned nochain tape order",
              into.nochain_tape == staged.nochain_tape);
}

// The interpreter instantiates a user density with its actual argument types,
// as CmdStan does: under propto only -0.5 z^2 survives when the location and
// scale are data, both through an ordinary call and a retained callback.
void check_interpreted_density_activity() {
  using namespace stanli;
  using stan::math::var;
  const auto mir =
      stanli::decode_program(slurp("tests/fixtures/udf_lp_branch_propto.mir"));
  std::map<std::string, const mir::FunDef*> funs;
  for (const auto& f : mir.fun_defs) funs[f.name] = &f;
  const mir::FunDef& shifted = *funs.at("shifted_lpdf");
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
    stan::math::nested_rev_autodiff nested;
    MirInterp<var> interp(funs, "interpreted density activity");
    for (const auto& [name, value] :
         {std::pair<const char*, double>{"x", 0.7}, {"mu", 1.0}, {"s", 3.0}}) {
      MirVal<var> bound;
      bound.r = {var(value)};
      interp.env()[name] = bound;
    }
    expect_ulp("interpreted density call", interp.eval(call).r.at(0).val(),
               want, 2);
  }
  {
    stan::math::nested_rev_autodiff nested;
    RhsArg x;
    x.is_param = true;
    x.len = 1;
    RhsArg data = x;
    data.is_param = false;
    const std::vector<var> theta{var(0.7)};
    const std::vector<double> x_r{1.0, 3.0};
    const std::vector<var> got = interpret_packed_callback<var>(
        funs, "retained density callback", shifted, {}, {x, data, data},
        theta.data(), x_r.data());
    expect_ulp("retained density callback", got.at(0).val(), want, 2);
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
    const auto compiled = compile_rhs_args(f, funs, 2, args);
    const bool dynamic = std::string(name) == "matrix_dynamic";
    expect_true(std::string(name) + ": correct compiler selection",
                compiled.ok != dynamic);
    if (!compiled.ok && !dynamic)
      std::printf("matrix refusal: %s\n", compiled.why.c_str());
    for (int trial = 0; trial < 8; ++trial) {
      const double t = trial % 2 ? 0.75 : 0.25;
      std::vector<double> y{trial % 2 ? -0.4 : 0.4, 0.8};
      std::vector<double> theta;
      for (int k = 0; k < 6; ++k) theta.push_back(probe(trial * 6 + k));
      const auto run = [&](int mode) {
        stan::math::nested_rev_autodiff nested;
        using stan::math::var;
        std::vector<var> yv(y.begin(), y.end()), av(theta.begin(), theta.end());
        std::vector<var> bv(xr.begin(), xr.end()), out, registers;
        MirInterp<var> interp(funs, "matrix callback test");
        std::vector<std::string> messages;
        set_message_sink([&](const char* text, size_t len) {
          messages.emplace_back(text, len);
        });
        if (mode == 0) {
          run_rhs<var>(compiled, t, yv.data(), av.data(), xr.data(), out,
                       registers);
        } else if (mode == 1) {
          out = interpret_retained_callback(interp, f, {{var(t)}, yv, av, bv},
                                            {}, args);
        } else {
          std::vector<MirInterp<var>::Value> values(4);
          values[0].r = {var(t)};
          values[1].r = yv;
          values[1].dims = {2};
          values[2].r = av;
          values[2].dims = {2, 3};
          values[3].r = bv;
          values[3].dims = {2, 3};
          out = interp.call(f, values).r;
        }
        set_message_sink(nullptr);
        expect_true(
            "matrix callback effects happen exactly once",
            messages ==
                (dynamic ? std::vector<std::string>{"matrix callback effect"}
                         : std::vector<std::string>{}));
        var root = out[0] * 0.37 + out[1] * -0.29;
        root.grad();
        std::vector<uint64_t> result;
        for (const auto& v : out) result.push_back(bits(v.val()));
        for (const auto& v : yv) result.push_back(bits(v.adj()));
        for (const auto& v : av) result.push_back(bits(v.adj()));
        return result;
      };
      const auto reference = run(2);
      expect_true(
          std::string(name) + ": fallback values and weighted gradients exact",
          run(1) == reference);
      if (compiled.ok)
        expect_true(std::string(name) +
                        ": compiled values and weighted gradients exact",
                    run(0) == reference);
    }
  }
  {
    const auto& bounds = *funs.at("matrix_bounds");
    const auto program = compile_rhs_args(bounds, funs, 2, args);
    for (double t : {-0.5, 1.5}) {
      for (bool compiled_path : {false, true}) {
        bool rejected = false;
        try {
          std::vector<double> y{0.2, 0.8}, a(6, 0.3), out, registers;
          if (compiled_path && program.ok)
            run_rhs<double>(program, t, y.data(), a.data(), xr.data(), out,
                            registers);
          else {
            MirInterp<double> interp(funs, "matrix bounds test");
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
    const auto compiled = compile_rhs_args(f, funs, 2, {arg});
    expect_true("matrix shape callback compiles", compiled.ok);
    const std::vector<double> y{0.2, 0.8}, theta(arg.len, 0.3);
    const std::vector<double> want{dims.first + y[0], dims.second + y[1]};
    std::vector<double> got, registers;
    if (compiled.ok)
      run_rhs<double>(compiled, 0.0, y.data(), theta.data(), nullptr, got,
                      registers);
    expect_true("matrix geometry stays distinct at equal flattened length",
                got == want);
    MirInterp<double> interp(funs, "matrix shape test");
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
                !compile_rhs_args(f, funs, 2, {arg}).ok);
    bool refused = false;
    try {
      MirInterp<double> interp(funs, "invalid matrix test");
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
              !compile_rhs_args(nested, funs, 2, {active}).ok);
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
  const auto compiled = compile_rhs_args(f, funs, 2, args);
  expect_true("nested array callback compiles", compiled.ok);
  if (!compiled.ok) std::printf("nested refusal: %s\n", compiled.why.c_str());
  for (int trial = 0; trial < 8; ++trial) {
    std::vector<double> av, bv;
    for (int k = 0; k < 12; ++k) av.push_back(probe(trial * 12 + k));
    for (int k = 0; k < 6; ++k) bv.push_back(probe(trial * 6 + 19 + k));
    const auto xr = graph_container_order(bv, data.dims, 2);
    const auto run = [&](int mode) {
      stan::math::nested_rev_autodiff nested;
      using stan::math::var;
      std::vector<var> y{0.4, -0.8}, a(av.begin(), av.end());
      const auto packed = graph_container_order(a, active.dims, 1);
      std::vector<var> b(xr.begin(), xr.end()), out, registers;
      MirInterp<var> interp(funs, "nested callback test");
      if (mode == 0) {
        run_rhs<var>(compiled, 0.2, y.data(), packed.data(), xr.data(), out,
                     registers);
      } else if (mode == 1) {
        out = interpret_retained_callback(interp, f, {{var(0.2)}, y, packed, b},
                                          {integers.ints}, args);
      } else {
        std::vector<MirInterp<var>::Value> values(5);
        values[0].r = {var(0.2)};
        values[1].r = y;
        values[1].dims = {2};
        values[2].r = a;
        values[2].dims = active.dims;
        values[3].r.assign(bv.begin(), bv.end());
        values[3].dims = data.dims;
        values[4].is_int = true;
        values[4].i = integers.ints;
        values[4].r.assign(integers.ints.begin(), integers.ints.end());
        values[4].dims = integers.dims;
        out = interp.call(f, values).r;
      }
      var root = out[0] * 0.37 + out[1] * -0.29;
      root.grad();
      std::vector<uint64_t> result;
      for (const auto& v : out) result.push_back(bits(v.val()));
      for (const auto& v : y) result.push_back(bits(v.adj()));
      for (const auto& v : a) result.push_back(bits(v.adj()));
      return result;
    };
    const auto reference = run(2);
    expect_true("nested fallback values and gradients exact",
                run(1) == reference);
    if (compiled.ok)
      expect_true("nested compiled values and gradients exact",
                  run(0) == reference);
  }
  const auto& shape = *funs.at("nested_shape");
  for (const std::vector<int64_t> dims :
       {std::vector<int64_t>{2, 3, 4}, {3, 2, 4}, {2, 0, 4}, {2, 3, 0}}) {
    RhsArg a;
    a.is_param = true;
    a.dims = dims;
    a.len = static_cast<int>(checked_container_size(dims, "test"));
    const auto p = compile_rhs_args(shape, funs, 2, {a});
    expect_true("array-of-vector geometry compiles", p.ok);
    std::vector<double> y{0.2, 0.8}, theta(a.len, 0.3), out, registers;
    const std::vector<double> want{dims[0] + y[0], dims[1] + y[1]};
    if (p.ok)
      run_rhs<double>(p, 0.0, y.data(), theta.data(), nullptr, out, registers);
    expect_true("array geometry keeps empty and equal-size extents",
                out == want);
    MirInterp<double> interp(funs, "nested shape test");
    expect_true("nested fallback keeps empty axes",
                interpret_retained_callback(interp, shape, {{0.0}, y, theta},
                                            {}, {a}) == want);
  }
  for (const std::vector<int64_t> dims :
       {std::vector<int64_t>{2, 6}, {2, 2, 4}, {0, -1, 0}, {}}) {
    RhsArg bad = active;
    bad.dims = dims;
    expect_true("incomplete or invalid nested geometry refuses compilation",
                !compile_rhs_args(f, funs, 2, {bad, data, integers}).ok);
    bool refused = false;
    try {
      MirInterp<double> interp(funs, "invalid nested test");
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

void test_register_array_boundary() {
  using namespace stanli;
  mir::Program mir =
      stanli::decode_program(slurp("tests/fixtures/viewa_program_arrays.mir"));
  std::map<std::string, const mir::FunDef*> funs;
  for (const auto& f : mir.fun_defs) funs[f.name] = &f;

  auto compile = [&](const std::string& name) {
    auto it = funs.find(name);
    if (it == funs.end()) {
      expect_true("register fixture contains " + name, false);
      return RhsProgram{};
    }
    return compile_rhs(*it->second, funs, 1, 4, 1, {2});
  };

  RhsProgram flat = compile("rhs_flat");
  expect_true("register accepts depth-1 scalar real/int arrays: " + flat.why,
              flat.ok);
  if (flat.ok) {
    const double y[1] = {3.0};
    const double theta[4] = {4.0, 5.0, 6.0, 7.0};
    const double xr[1] = {1.5};
    std::vector<double> out;
    std::vector<double> rhs_registers;
    run_rhs<double>(flat, 0.0, y, theta, xr, out, rhs_registers);
    expect_true("register scalar-array output width", out.size() == 1);
    if (out.size() == 1) expect_eq("register scalar-array value", out[0], 15.5);
  }

  for (const std::string& name :
       {"rhs_depth2", "rhs_depth2_int", "rhs_vectors", "rhs_matrices"}) {
    RhsProgram refused = compile(name);
    expect_true("register refuses " + name, !refused.ok);
    expect_true("register explains refusal for " + name, !refused.why.empty());
  }
}

}  // namespace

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
    bool want_generated;
    const char* refusal = nullptr;
  };
  const Case cases[] = {
      {"f_lin", 2, 4, true, true},
      {"f_branch", 2, 4, true, true},
      {"f_udf", 2, 4, true, true},
      {"f_nested_early", 2, 4, true, true},
      {"f_while_pair", 2, 4, true, true},
      {"f_call_in_while", 2, 4, true, false},
      {"f_while_early", 2, 4, true, true},
      {"f_loop_exits", 2, 4, true, true},
      {"f_return_in_loop", 2, 4, true, false},
      {"f_runtime_for", 2, 4, true, false},
      {"f_runtime_for_nested", 2, 4, true, false},
      {"f_runtime_for_return", 2, 4, true, true},
      {"f_runtime_for_max", 2, 4, true, false},
      {"f_runtime_for_shift", 2, 4, true, false},
      {"f_runtime_for_int_data", 2, 4, true, false},
      {"f_no_loop_integer_overflow", 2, 4, true, true},
      {"f_runtime_for_shape", 2, 4, false, false, "integer"},
      {"f_runtime_for_integer_overflow", 2, 4, true, true},
      {"f_runtime_for_int_array", 2, 4, true, true},
      {"f_runtime_for_mutates_bound", 2, 4, true, false},
      {"f_runtime_for_in_while", 2, 4, true, false},
      {"f_bad_return_shape", 2, 4, false, false},
      {"f_early", 2, 4, true, true},
  };
  for (const Case& c : cases) {
    auto it = funs.find(c.name);
    if (it == funs.end()) {
      ++failures;
      std::printf("FAIL fixture has no function %s\n", c.name);
      continue;
    }
    check(c.name, *it->second, funs, c.n_y, c.n_th, x_r, x_i, c.want_ok,
          c.want_generated, c.refusal);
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
        const auto compiled = compile_rhs(*funs.at(name), funs, 2, 4, 2, x_i);
        std::vector<double> values, registers;
        if (compiled.ok)
          run_rhs<double>(compiled, t, y.data(), theta.data(), x_r.data(),
                          values, registers);
        expect_true(
            std::string(name) + ": compiled path selects the executed return",
            compiled.ok && values == expected);
        MirInterp<double> interp(funs, "early-return oracle");
        expect_true(
            std::string(name) + ": interpreter selects the executed return",
            interp.call(*funs.at(name), {{t}, y, theta, x_r}, {x_i}) ==
                expected);
      }
  }
  check_exact_opcode_contract();
  check_matrix_callbacks();
  check_interpreted_density_activity();
  check_nested_callbacks();

  // stan-math instantiates a var state whenever either side is active. The
  // data-y/active-theta case is included too: run_rhs is a generic boundary,
  // and this is the combination most likely to expose a changed y promotion.
  {
    const auto it = funs.find("f_lin");
    const RhsProgram p = compile_rhs(*it->second, funs, 2, 4, 2, x_i);
    expect_true("mixed seed fixture compiles", p.ok);
    if (p.ok) {
      const bool compact =
          p.code.size() == 6 &&
          std::none_of(p.code.begin(), p.code.end(), [](const auto& i) {
            return i.code == Program::CONST || i.code == Program::MOV;
          });
      if (!compact) {
        std::printf("optimized f_lin has %zu instructions:", p.code.size());
        for (const auto& i : p.code)
          std::printf(" %s", program_code_spec(i.code).name);
        std::printf("\n");
      }
      expect_true("straight-line RHS drops initializer/copy bookkeeping",
                  compact);
      check_mixed_seed<true, false>(p, "var/double");
      check_mixed_seed<false, true>(p, "double/var");
      check_mixed_seed<true, true>(p, "var/var");
      check_mixed_seed<false, false>(p, "double/double");

      // gen_adjoint can differentiate DOT, but its double packet reduction is
      // not the var replay's scalar grouping. The ODE-specific exact whitelist
      // must refuse it before generated-adjoint construction.
      RhsProgram with_dot = p;
      with_dot.code.push_back(Program::Instr{Program::DOT, with_dot.n_regs,
                                             with_dot.y0, with_dot.y0, 0, 2});
      ++with_dot.n_regs;
      std::string refusal;
      expect_true("direct RK refuses DOT value grouping",
                  !make_rhs_adjoint_program(with_dot, &refusal));
      expect_true("direct RK DOT refusal is observable",
                  refusal.find("DOT") != std::string::npos);

      // C99 fmax/fmin and Stan Math's var overload choose different operands
      // for signed-zero ties. Even an otherwise unused occurrence makes the
      // program ineligible until the double forward can mirror var exactly.
      for (const Program::Code opcode : {Program::FMAX, Program::FMIN}) {
        RhsProgram with_signed_zero_tie = p;
        with_signed_zero_tie.code.push_back(Program::Instr{
            opcode, with_signed_zero_tie.n_regs, with_signed_zero_tie.y0,
            with_signed_zero_tie.y0 + 1, 0, 0});
        ++with_signed_zero_tie.n_regs;
        refusal.clear();
        const char* name = program_code_spec(opcode).name;
        expect_true(
            std::string("direct RK refuses ") + name + " signed-zero grouping",
            !make_rhs_adjoint_program(with_signed_zero_tie, &refusal));
        expect_true(std::string("direct RK ") + name + " refusal is observable",
                    refusal.find(name) != std::string::npos);
      }
    }
  }

  // A right-hand side whose arity is not the integrate_ode_* one is refused
  // rather than mis-bound.
  {
    auto it = funs.find("scale");
    RhsProgram p = compile_rhs(*it->second, funs, 2, 4, 2, x_i);
    if (p.ok) {
      ++failures;
      std::printf("FAIL scale/2 compiled as a right-hand side\n");
    }
  }

  // Synthetic check for data-only loop + DYN_INDEX + active EXTREMA_RANGE +
  // y_active=false (quadrature mode).
  {
    RhsProgram p;
    p.t_reg = 0;
    p.y0 = 1;
    p.n_y = 1;
    p.th0 = 2;
    p.n_th = 2;
    p.xr0 = 4;
    p.n_xr = 4;  // [x0, x1, v0, v1]
    p.pool = {0.0, 1.0, 2.0};
    p.n_regs = 18;
    // r8 = idx = 1; while (idx < 2 && t >= xr[idx]) idx += 1;
    // r13 = xr[2 + idx]; r14 = 0.0; r15 = y[0] - th[0];
    // r16 = max(r14, r15); r17 = th[1] * r16 + r13
    p.code = {
        {Program::CONST, 8, 1, 0, 0, 1},   // idx = 1
        {Program::CONST, 9, 2, 0, 0, 1},   // 2
        {Program::CONST, 10, 1, 0, 0, 1},  // 1
        {Program::LT, 11, 8, 9, 0, 0},     // 3: idx < 2
        {Program::JZ, 10, 11, 0, 0, 0},    // 4: if !cond -> 10
        {Program::DYN_INDEX, 12, 4, 8, 0, 2},
        {Program::GE, 11, 0, 12, 0, 0},   // 6: t >= xr[idx]
        {Program::JZ, 10, 11, 0, 0, 0},   // 7: if !cond -> 10
        {Program::IADD, 8, 8, 10, 0, 0},  // 8: idx += 1
        {Program::JMP, 3, 0, 0, 0, 0},    // 9: back-edge
        {Program::DYN_INDEX, 13, 6, 8, 0, 2},
        {Program::CONST, 14, 0, 0, 0, 1},  // 0.0
        {Program::SUB, 15, 1, 2, 0, 0},    // y[0] - th[0]
        {Program::EXTREMA_RANGE, 16, 14, 1, kProgramExtremaScalar, 2},
        {Program::MUL, 17, 3, 16, 0, 0},
        {Program::ADD, 17, 17, 13, 0, 0},
    };
    p.out_regs = {17};
    p.ok = true;

    std::string refusal;
    auto generated = make_rhs_adjoint_program(p, &refusal);
    expect_true("data-only loop + active extrema RHS is eligible",
                (bool)generated && refusal.empty());
    if (generated) {
      check_generated_local("data-only loop + active extrema (below)", p,
                            *generated, 0.2, {0.3}, {0.5, 1.4},
                            {0.5, 1.5, 10.0, 20.0});
      check_generated_local("data-only loop + active extrema (above)", p,
                            *generated, 0.8, {1.2}, {0.5, 1.4},
                            {0.5, 1.5, 10.0, 20.0});
    }

    // Loop writing y0 must be refused for ODE (y_active=true) and accepted
    // when y_active=false (quadrature xc).
    RhsProgram y_loop;
    y_loop.t_reg = 0;
    y_loop.y0 = 1;
    y_loop.n_y = 1;
    y_loop.th0 = 2;
    y_loop.n_th = 1;
    y_loop.xr0 = 3;
    y_loop.n_xr = 0;
    y_loop.pool = {1.0, 0.0};
    y_loop.n_regs = 7;
    y_loop.code = {
        {Program::CONST, 3, 0, 0, 0, 1},  // 1.0
        {Program::CONST, 4, 1, 0, 0, 1},  // 0.0
        {Program::GT, 5, 1, 4, 0, 0},     // 2: y0 > 0
        {Program::JZ, 6, 5, 0, 0, 0},     // 3: if !(y0 > 0) -> 6
        {Program::SUB, 1, 1, 3, 0, 0},    // 4: y0 -= 1
        {Program::JMP, 2, 0, 0, 0, 0},    // 5: back-edge
        {Program::MUL, 6, 1, 2, 0, 0},    // 6: y0 * theta
    };
    y_loop.out_regs = {6};
    y_loop.ok = true;
    refusal.clear();
    expect_true("loop writing y0 refuses when y_active=true",
                !make_rhs_adjoint_program(y_loop, &refusal, /*y_active=*/true));
    refusal.clear();
    auto q_gen = make_rhs_adjoint_program(y_loop, &refusal, /*y_active=*/false);
    expect_true("loop writing y0 admitted when y_active=false",
                (bool)q_gen && refusal.empty());
  }

  test_register_array_boundary();

  return finish("test_ode_prog");
}
