// MIR -> StanLIR (stanlir_lower_mir.hpp) and the runner seam
// (stanlir_runner.hpp). Each MIR island is built from hand-written MIR, run
// through StanLirRunner on the interpreter, and checked against a closed
// form and against central finite differences of the values-only function.
// The callback cases compare their values bit for bit with Stan Math's
// double overloads and their Jacobians with the analytic ones.
#include "env_helpers.hpp"
#include "expect.hpp"

#include <stanli/block_math.hpp>
#include <stanli/density_registry.hpp>
#include <stanli/message_sink.hpp>
#include <stanli/ode_adjoint.hpp>
#include <stanli/optable.hpp>
#include <stanli/stanlir.hpp>
#include <stanli/stanlir_core.hpp>
#include <stanli/stanlir_jit_runner.hpp>
#include <stanli/stanlir_verify.hpp>
#include <stanli/stanlir_lower_mir.hpp>
#include "../runtime/src/stanlir_vm_vec.hpp"
#include <stanli/stanlir_runner.hpp>

#include <stan/math/prim.hpp>
#if defined(STANLI_EMBED_STANC) || defined(STANLI_HAS_TEST_STANC)
#include <stanli/compile.hpp>
#include <stanli/data.hpp>
#include <stanli/stanc_result.hpp>
#include <stanli/stanlir_model_runner.hpp>
#endif

#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <atomic>
#include <string>
#include <thread>
#include <vector>

namespace stanli {
void ensure_kernels_registered();  // kernel_registry.cpp
}  // namespace stanli

using namespace stanli;
using namespace stanli::ir;
using mir::Expr;
using mir::FunDef;
using mir::SizedType;
using mir::Stmt;
using mir::UnsizedLeaf;
using mir::UnsizedView;

namespace {

const UnsizedView kInt{0, UnsizedLeaf::Int};
const UnsizedView kReal{0, UnsizedLeaf::Real};
const UnsizedView kVec{0, UnsizedLeaf::Vector};
const UnsizedView kRowVec{0, UnsizedLeaf::RowVector};
const UnsizedView kMat{0, UnsizedLeaf::Matrix};
const UnsizedView kRealArr{1, UnsizedLeaf::Real};
const UnsizedView kVecArr{1, UnsizedLeaf::Vector};

// --- MIR construction

Expr lit_int(long v) {
  Expr e;
  e.kind = Expr::LitInt;
  e.lit_i = v;
  e.unsized = kInt;
  e.data_only = true;
  return e;
}
Expr lit_real(double v) {
  Expr e;
  e.kind = Expr::LitReal;
  e.lit = v;
  e.unsized = kReal;
  e.data_only = true;
  return e;
}
Expr lit_str(std::string s) {
  Expr e;
  e.kind = Expr::LitStr;
  e.lit_s = std::move(s);
  e.data_only = true;
  return e;
}
Expr var(std::string name, UnsizedView type = kReal, bool data = false) {
  Expr e;
  e.kind = Expr::Var;
  e.name = std::move(name);
  e.unsized = type;
  e.data_only = data || type.leaf == UnsizedLeaf::Int;
  return e;
}
bool all_data(const std::vector<Expr>& args) {
  for (const Expr& a : args)
    if (!a.data_only) return false;
  return true;
}
Expr fun(std::string name, std::vector<Expr> args, UnsizedView type = kReal,
         Expr::Lib lib = Expr::Lib::StanLib) {
  Expr e;
  e.kind = Expr::FunApp;
  e.name = std::move(name);
  e.data_only = all_data(args);
  e.args = std::move(args);
  e.unsized = type;
  e.fn_lib = lib;
  return e;
}
Expr add(Expr a, Expr b, UnsizedView t = kReal) {
  return fun("Plus__", {std::move(a), std::move(b)}, t);
}
Expr sub(Expr a, Expr b, UnsizedView t = kReal) {
  return fun("Minus__", {std::move(a), std::move(b)}, t);
}
Expr mul(Expr a, Expr b, UnsizedView t = kReal) {
  return fun("Times__", {std::move(a), std::move(b)}, t);
}
Expr cmp(const char* op, Expr a, Expr b) {
  return fun(op, {std::move(a), std::move(b)}, kInt);
}
Expr single(Expr i) {
  Expr ix;
  ix.kind = Expr::IndexSingle;
  ix.args.push_back(std::move(i));
  return ix;
}
Expr between(long lo, long hi) {
  Expr ix;
  ix.kind = Expr::IndexBetween;
  ix.args = {lit_int(lo), lit_int(hi)};
  return ix;
}
Expr index(Expr base, std::vector<Expr> idx, UnsizedView type = kReal) {
  Expr e;
  e.kind = Expr::Indexed;
  e.data_only = base.data_only;
  e.args.push_back(std::move(base));
  for (Expr& i : idx) e.args.push_back(std::move(i));
  e.unsized = type;
  return e;
}

Stmt decl(std::string name, std::string base, std::vector<Expr> dims = {},
          std::string elem = "") {
  Stmt s;
  s.kind = Stmt::Decl;
  s.decl_id = std::move(name);
  s.decl_type =
      SizedType{std::move(base), std::move(dims), std::move(elem), ""};
  return s;
}
Stmt assign(std::string name, Expr rhs, std::vector<Expr> idx = {}) {
  Stmt s;
  s.kind = Stmt::Assignment;
  s.lhs = std::move(name);
  s.rhs = std::move(rhs);
  s.lhs_idx = std::move(idx);
  return s;
}
Stmt block(std::vector<Stmt> body) {
  Stmt s;
  s.kind = Stmt::Block;
  s.body = std::move(body);
  return s;
}
Stmt for_(std::string v, Expr lo, Expr hi, std::vector<Stmt> body) {
  Stmt s;
  s.kind = Stmt::For;
  s.loopvar = std::move(v);
  s.lower = std::move(lo);
  s.upper = std::move(hi);
  s.body = {block(std::move(body))};
  return s;
}
Stmt while_(Expr c, std::vector<Stmt> body) {
  Stmt s;
  s.kind = Stmt::While;
  s.cond = std::move(c);
  s.body = {block(std::move(body))};
  return s;
}
Stmt if_(Expr c, std::vector<Stmt> then_body,
         std::vector<Stmt> else_body = {}) {
  Stmt s;
  s.kind = Stmt::IfElse;
  s.cond = std::move(c);
  s.body.push_back(block(std::move(then_body)));
  if (!else_body.empty()) s.body.push_back(block(std::move(else_body)));
  return s;
}
Stmt target(Expr e) {
  Stmt s;
  s.kind = Stmt::TargetPE;
  s.target = std::move(e);
  return s;
}
Stmt internal(const char* name, std::vector<Expr> args) {
  Stmt s;
  s.kind = Stmt::NRFunApp;
  s.fn_lib = Expr::Lib::Internal;
  s.fn_name = name;
  s.fn_args = std::move(args);
  return s;
}
Stmt ret(Expr e) {
  Stmt s;
  s.kind = Stmt::Return;
  s.has_init = true;
  s.rhs = std::move(e);
  return s;
}
Stmt jump(Stmt::Kind k) {
  Stmt s;
  s.kind = k;
  return s;
}

// --- running

OuterValue scalar_in(bool active = true) {
  OuterValue v;
  v.active = active;
  v.static_var = active;
  return v;
}
OuterValue int_in() {
  OuterValue v;
  v.is_int = true;
  v.active = false;
  v.static_var = false;
  return v;
}
OuterValue vector_in(int64_t n, ViewKind kind = ViewKind::Vector) {
  OuterValue v;
  v.kind = kind;
  v.len = n;
  return v;
}
OuterValue matrix_in(int64_t r, int64_t c) {
  OuterValue v;
  v.kind = ViewKind::Matrix;
  v.rows = r;
  v.cols = c;
  v.len = r * c;
  return v;
}

struct Island {
  LowerResult res;
  LowerResult wa_res;
  std::map<std::string, std::vector<double>> values;
  std::map<std::string, std::pair<int64_t, int64_t>> param_spans;
  std::vector<std::string> param_order;
  std::vector<bool> param_active;
  std::vector<std::string> outs;
  std::vector<int64_t> out_lens;
  std::vector<bool> out_is_int;
  int64_t seed_len = 0;

  // The flat input vector, in parameter declaration order.
  std::vector<double> inputs() const {
    std::vector<double> in;
    for (const std::string& name : param_order) {
      const auto& v = values.at(name);
      in.insert(in.end(), v.begin(), v.end());
    }
    return in;
  }
};

inline mir::Stmt make_param_read(const std::string& name,
                                 const OuterValue& ov) {
  const std::string base = ov.kind == ViewKind::Matrix      ? "SMatrix"
                           : ov.kind == ViewKind::Vector    ? "SVector"
                           : ov.kind == ViewKind::RowVector ? "SRowVector"
                                                            : "SReal";
  mir::Stmt st = decl(name, base);
  mir::Transform rt;
  rt.kind = mir::Transform::Identity;
  st.read_transform = rt;
  return st;
}

inline mir::Expr var_for_outer(const std::string& name, const OuterValue& ov) {
  UnsizedView uv;
  uv.leaf = ov.is_int                        ? mir::UnsizedLeaf::Int
            : ov.kind == ViewKind::Matrix    ? mir::UnsizedLeaf::Matrix
            : ov.kind == ViewKind::Vector    ? mir::UnsizedLeaf::Vector
            : ov.kind == ViewKind::RowVector ? mir::UnsizedLeaf::RowVector
                                             : mir::UnsizedLeaf::Real;
  uv.depth = ov.kind == ViewKind::Array ? ov.dims.size() : 0;
  return var(name, uv, !ov.static_var);
}

inline mir::Stmt make_write_param(const std::string& name,
                                  const OuterValue& ov) {
  mir::Stmt st = internal("FnWriteParam", {var_for_outer(name, ov)});
  st.raw = name;
  return st;
}

inline void append_seed_target(std::vector<mir::Stmt>& body,
                               const std::string& out_name,
                               const std::string& seed_name,
                               const OuterValue& ov) {
  if (ov.is_int || ov.len == 0) return;
  mir::Expr a = var_for_outer(out_name, ov);
  mir::Expr b = var_for_outer(seed_name, ov);
  mir::Expr term =
      ov.kind == ViewKind::Flat
          ? mul(a, b, kReal)
          : fun("dot_product",
                {fun("to_vector", {a}, kVec), fun("to_vector", {b}, kVec)},
                kReal);
  if (ov.kind == ViewKind::Flat) {
    body.push_back(
        if_(cmp("NEquals__", b, lit_int(0)), {target(std::move(term))}));
  } else {
    body.push_back(target(std::move(term)));
  }
}

inline std::set<std::string> stmt_assigned_names(
    const std::vector<mir::Stmt>& body) {
  std::set<std::string> out;
  std::function<void(const mir::Stmt&)> walk = [&](const mir::Stmt& st) {
    if (st.kind == mir::Stmt::Assignment) out.insert(st.lhs);
    for (const auto& ch : st.body) walk(ch);
  };
  for (const auto& st : body) walk(st);
  return out;
}

inline Island lower_model_body(
    const std::vector<mir::Stmt>& body,
    const std::map<std::string, OuterValue>& ext,
    const std::map<std::string, std::vector<double>>& values,
    const std::vector<std::string>& outs, const FunMap* funs,
    const ModelPasses& passes,
    const std::map<std::string, std::vector<long>>& ints = {},
    std::function<bool(const mir::Expr&, std::vector<long>*,
                       std::vector<int64_t>*)>
        extra_extern_ints = nullptr,
    std::function<bool(const mir::Expr&, long*)> extra_extern_int = nullptr) {
  Island is;
  is.values = values;
  is.outs = outs;
  const std::set<std::string> written = stmt_assigned_names(body);
  const std::set<std::string> out_set(outs.begin(), outs.end());

  std::vector<mir::Stmt> full_body, wa_body;
  std::map<std::string, ParamRead> param_reads, wa_reads;
  int64_t off = 0, wa_off = 0;
  std::map<std::string, std::vector<double>> data_vals;
  std::map<std::string, OuterValue> data_views;
  std::map<std::string, std::vector<long>> int_vals = ints;

  for (const auto& [name, ov] : ext) {
    const bool mutated = written.count(name) != 0 || out_set.count(name) != 0;
    if (ov.is_int && !mutated) {
      // Explicit compile-time ints stay on extern_int(s); dynamic int_in()
      // values pass through kParamsIn via to_int() so tests can vary them.
      if (ints.count(name)) continue;
      const std::string rname = "__pwc_int_" + name;
      OuterValue rv;
      rv.active = false;
      rv.static_var = false;
      ParamRead pr;
      pr.offset = off;
      pr.raw_len = 1;
      pr.con = rv;
      param_reads[rname] = pr;
      is.param_spans[name] = {off, 1};
      is.param_order.push_back(name);
      is.param_active.push_back(false);
      full_body.push_back(make_param_read(rname, rv));
      full_body.push_back(decl(name, "SInt"));
      full_body.push_back(assign(name, fun("to_int", {var(rname)}, kInt)));
      off += 1;

      ParamRead wpr = pr;
      wpr.offset = wa_off;
      wa_reads[rname] = wpr;
      wa_body.push_back(make_param_read(rname, rv));
      wa_body.push_back(decl(name, "SInt"));
      wa_body.push_back(assign(name, fun("to_int", {var(rname)}, kInt)));
      wa_off += 1;
      continue;
    }
    if (!ov.active && !ov.is_int && !mutated && values.count(name)) {
      data_views[name] = ov;
      data_vals[name] = values.at(name);
      continue;
    }
    if (ov.is_int) {
      mir::Stmt d = decl(name, "SInt");
      full_body.push_back(d);
      wa_body.push_back(d);
      if (values.count(name) && !values.at(name).empty()) {
        mir::Stmt as = assign(name, lit_int((long)values.at(name)[0]));
        full_body.push_back(as);
        wa_body.push_back(as);
      }
      continue;
    }
    const int64_t len = ov.kind == ViewKind::Flat ? 1 : ov.len;
    ParamRead pr;
    pr.offset = off;
    pr.raw_len = len;
    pr.con = ov;
    param_reads[name] = pr;
    is.param_spans[name] = {off, len};
    is.param_order.push_back(name);
    for (int64_t k = 0; k < len; ++k) is.param_active.push_back(ov.active);
    full_body.push_back(make_param_read(name, ov));
    off += len;

    ParamRead wpr = pr;
    wpr.offset = wa_off;
    wa_reads[name] = wpr;
    wa_body.push_back(make_param_read(name, ov));
    wa_off += len;
  }

  for (const mir::Stmt& st : body) {
    full_body.push_back(st);
    wa_body.push_back(st);
  }

  for (size_t k = 0; k < outs.size(); ++k) {
    const std::string& name = outs[k];
    const auto it = ext.find(name);
    if (it == ext.end()) continue;
    const OuterValue& ov = it->second;
    const int64_t len = ov.kind == ViewKind::Flat ? 1 : ov.len;
    is.out_lens.push_back(len);
    is.out_is_int.push_back(ov.is_int);
    wa_body.push_back(make_write_param(name, ov));
    if (!ov.is_int && len > 0) {
      const std::string sname = "__pwc_seed_" + std::to_string(k);
      ParamRead spr;
      spr.offset = off;
      spr.raw_len = len;
      spr.con = ov;
      spr.con.active = true;
      spr.con.static_var = true;
      param_reads[sname] = spr;
      full_body.insert(full_body.begin(), make_param_read(sname, ov));
      append_seed_target(full_body, name, sname, ov);
      off += len;
      is.seed_len += len;
    }
  }

  ModelLowerOptions o;
  o.funs = funs;
  o.params_len = off;
  o.read_param = [&param_reads](const mir::Stmt& st, ParamRead* pr) {
    auto it = param_reads.find(st.decl_id);
    if (it == param_reads.end()) return false;
    *pr = it->second;
    return true;
  };
  o.bind_data = [&data_views, &data_vals](const std::string& name,
                                          OuterValue* ov,
                                          std::vector<double>* vals) {
    auto it = data_views.find(name);
    if (it == data_views.end()) return false;
    *ov = it->second;
    *vals = data_vals.at(name);
    return true;
  };
  o.extern_int = [&int_vals, &extra_extern_int](const mir::Expr& e, long* out) {
    if (extra_extern_int && extra_extern_int(e, out)) return true;
    if (e.kind == mir::Expr::Var) {
      auto it = int_vals.find(e.name);
      if (it != int_vals.end() && it->second.size() == 1) {
        *out = it->second[0];
        return true;
      }
    }
    return false;
  };
  o.extern_ints = [&int_vals, &extra_extern_ints](const mir::Expr& e,
                                                  std::vector<long>* vals,
                                                  std::vector<int64_t>* dims) {
    if (extra_extern_ints && extra_extern_ints(e, vals, dims)) return true;
    if (e.kind == mir::Expr::Var) {
      auto it = int_vals.find(e.name);
      if (it != int_vals.end()) {
        *vals = it->second;
        *dims = {(int64_t)it->second.size()};
        return true;
      }
    }
    return false;
  };
  is.res = lower_mir_model(full_body, o, passes);

  if (!outs.empty()) {
    ModelLowerOptions wo = o;
    wo.in_write_array = true;
    wo.write_columns = true;
    wo.params_len = wa_off;
    wo.read_param = [&wa_reads](const mir::Stmt& st, ParamRead* pr) {
      auto it = wa_reads.find(st.decl_id);
      if (it == wa_reads.end()) return false;
      *pr = it->second;
      return true;
    };
    ModelPasses wp;
    wp.enabled = false;
    is.wa_res = lower_mir_model(wa_body, wo, wp);
  }
  return is;
}

Island lower(const Stmt& s, const std::map<std::string, OuterValue>& ext,
             const std::map<std::string, std::vector<double>>& values,
             std::vector<std::string> outs, const FunMap* funs = nullptr) {
  ModelPasses passes;
  passes.enabled = false;
  return lower_model_body({s}, ext, values, outs, funs, passes);
}

bool lowered(const std::string& what, const Island& is) {
  if (is.res.ok) return true;
  ++failures;
  std::printf("FAIL %s: refused: %s\n", what.c_str(), is.res.why.c_str());
  return false;
}

void close(const std::string& what, double got, double want,
           double rtol = 1e-12) {
  if (!(std::fabs(got - want) <= rtol * std::max(1.0, std::fabs(want))))
    report_mismatch(what, got, want, "not within tolerance");
}

// Runs forward and one reverse sweep with seeds `w` on the outputs and 1 on
// the target; returns the outputs, target and gradient.
struct Run {
  std::vector<double> out;
  double lp = 0;
  std::vector<double> grad;
};
Run run(const Island& is, const std::vector<double>& in,
        const std::vector<double>& w, bool native = false,
        Engine* eng_out = nullptr) {
  Run res;
  if (!is.outs.empty() && is.wa_res.ok) {
    StanLirRunner wr(is.wa_res.program, native);
    res.out.assign((size_t)is.wa_res.program->n_outputs(), 0.0);
    wr.forward_values(in.data(), res.out.data());
  } else if (!is.outs.empty() && is.seed_len == (int64_t)is.outs.size()) {
    StanLirRunner wr(is.res.program, native);
    std::vector<double> tmp_out((size_t)is.res.program->n_outputs(), 0.0);
    res.out.assign(is.outs.size(), 0.0);
    for (size_t k = 0; k < is.outs.size(); ++k) {
      std::vector<double> unit_in = in;
      unit_in.resize(in.size() + (size_t)is.seed_len, 0.0);
      unit_in[in.size() + k] = 1.0;
      res.out[k] = wr.forward_values(unit_in.data(), tmp_out.data());
    }
  }
  StanLirRunner r(is.res.program, native);
  std::vector<double> full_in = in;
  if (is.seed_len > 0) {
    full_in.insert(full_in.end(), w.begin(), w.end());
    if ((int64_t)w.size() < is.seed_len)
      full_in.resize(in.size() + (size_t)is.seed_len, 0.0);
  }
  std::vector<double> out((size_t)is.res.program->n_outputs(), 0.0);
  const double seeded_lp = r.forward(full_in.data(), out.data());
  if (eng_out) *eng_out = r.engine();
  std::vector<double> full_grad(full_in.size(), 0.0);
  r.reverse(nullptr, 1.0, full_grad.data());
  res.grad.assign(full_grad.begin(), full_grad.begin() + (ptrdiff_t)in.size());
  if (is.seed_len > 0) {
    bool any_nonzero = false;
    for (double wk : w) any_nonzero = any_nonzero || wk != 0.0;
    if (any_nonzero) {
      std::vector<double> zero_in = in;
      zero_in.resize(in.size() + (size_t)is.seed_len, 0.0);
      res.lp = r.forward_values(zero_in.data(), out.data());
    } else {
      res.lp = seeded_lp;
    }
  } else {
    res.lp = seeded_lp;
  }
  return res;
}

// The gradient entry of the input `name` (its first element).
double grad_of(const Island& is, const Run& r, const std::string& name) {
  auto it = is.param_spans.find(name);
  if (it != is.param_spans.end()) return r.grad[(size_t)it->second.first];
  size_t at = 0;
  for (const LiveIn& li : is.res.program->ins) {
    if (li.name == name) return r.grad[at];
    at += (size_t)li.len;
  }
  ++failures;
  std::printf("FAIL no input %s\n", name.c_str());
  return 0;
}

// The scalar Σ w·out + lp, values only.
double objective(const Island& is, const std::vector<double>& in,
                 const std::vector<double>& w) {
  StanLirRunner r(is.res.program, false);
  std::vector<double> full_in = in;
  if (is.seed_len > 0) {
    full_in.insert(full_in.end(), w.begin(), w.end());
    if ((int64_t)w.size() < is.seed_len)
      full_in.resize(in.size() + (size_t)is.seed_len, 0.0);
  }
  std::vector<double> out((size_t)is.res.program->n_outputs());
  return r.forward_values(full_in.data(), out.data());
}

void check_fd(const std::string& what, const Island& is,
              const std::vector<double>& in, const std::vector<double>& w,
              double rtol = 1e-6) {
  const Run r = run(is, in, w);
  for (size_t k = 0; k < in.size(); ++k) {
    if (k < is.param_active.size() && !is.param_active[k]) {
      expect_eq(what + " inactive grad[" + std::to_string(k) + "]",
                r.grad[k] + 0.0, 0.0);
      continue;
    }
    const double h = 1e-6 * std::max(1.0, std::fabs(in[k]));
    std::vector<double> hi = in, lo = in;
    hi[k] += h;
    lo[k] -= h;
    const double fd = (objective(is, hi, w) - objective(is, lo, w)) / (2 * h);
    close(what + " fd[" + std::to_string(k) + "]", r.grad[k], fd, rtol);
  }
}

template <typename E>
bool throws(const std::function<void()>& f, const char* contains = nullptr) {
  try {
    f();
  } catch (const E& e) {
    return !contains ||
           std::string(e.what()).find(contains) != std::string::npos;
  } catch (...) {
    return false;
  }
  return false;
}

// --- islands

void test_if_else() {
  // if (x > 0) y = x * x; else y = -x;
  Stmt s = block({if_(cmp("Greater__", var("x"), lit_int(0)),
                      {assign("y", mul(var("x"), var("x")))},
                      {assign("y", fun("PMinus__", {var("x")}))})});
  for (double x : {2.0, -3.0}) {
    Island is = lower(s, {{"x", scalar_in()}, {"y", scalar_in()}},
                      {{"x", {x}}, {"y", {0.0}}}, {"y"});
    if (!lowered("if_else", is)) return;
    const Run r = run(is, is.inputs(), {1.0});
    close("if_else value", r.out[0], x > 0 ? x * x : -x);
    close("if_else grad", grad_of(is, r, "x"), x > 0 ? 2 * x : -1.0);
    check_fd("if_else", is, is.inputs(), {1.0});
  }
}

void test_loops() {
  // s = 0; for (i in 1:5) s = s + x * i;   (known bounds: unrolled)
  {
    Stmt s = block(
        {assign("s", lit_real(0)),
         for_("i", lit_int(1), lit_int(5),
              {assign("s", add(var("s"), mul(var("x"), var("i", kInt))))})});
    Island is = lower(s, {{"x", scalar_in()}, {"s", scalar_in()}},
                      {{"x", {1.5}}, {"s", {0.0}}}, {"s"});
    if (lowered("for_known", is)) {
      const Run r = run(is, is.inputs(), {1.0});
      close("for_known value", r.out[0], 22.5);
      close("for_known grad", grad_of(is, r, "x"), 15.0);
    }
  }
  // Nested loops with known bounds stay rolled in lower_mir_model.
  for (long n : {20L, 200L}) {
    Stmt s = block(
        {assign("s", lit_real(0)),
         for_(
             "i", lit_int(1), lit_int(n),
             {for_("j", lit_int(1), lit_int(n),
                   {assign("s", add(var("s"), mul(mul(var("x"), var("i", kInt)),
                                                  var("j", kInt))))})})});
    Island is = lower(s, {{"x", scalar_in()}, {"s", scalar_in()}},
                      {{"x", {1.5}}, {"s", {0.0}}}, {"s"});
    const std::string what = "for_budget n=" + std::to_string(n);
    if (!lowered(what, is)) return;
    const Module& m = *is.res.program->module;
    size_t fors = 0;
    for (uint32_t oi = 0; oi < m.num_ops(); ++oi)
      fors += m.op(OpId{oi}).kind == OpKind::For;
    expect_true(what + ": " + std::to_string(m.num_ops()) + " ops, " +
                    std::to_string(fors) + " For",
                fors > 0 && m.num_ops() < 1000);
    const double tri = n * (n + 1) / 2.0;
    const Run r = run(is, is.inputs(), {1.0});
    close(what + " value", r.out[0], 1.5 * tri * tri);
    close(what + " grad", grad_of(is, r, "x"), tri * tri);
  }
  // for (i in 1:N) s = s + x * i;  (runtime bound: one For) for N = 0, 1, 4
  {
    Stmt s = block(
        {assign("s", lit_real(0)),
         for_("i", lit_int(1), var("N", kInt),
              {assign("s", add(var("s"), mul(var("x"), var("i", kInt))))})});
    for (int n : {0, 1, 4}) {
      Island is =
          lower(s, {{"x", scalar_in()}, {"s", scalar_in()}, {"N", int_in()}},
                {{"x", {1.5}}, {"s", {0.0}}, {"N", {(double)n}}}, {"s"});
      if (!lowered("for_runtime", is)) return;
      const Run r = run(is, is.inputs(), {1.0});
      const double tri = n * (n + 1) / 2.0;
      close("for_runtime value N=" + std::to_string(n), r.out[0], 1.5 * tri);
      close("for_runtime grad N=" + std::to_string(n), grad_of(is, r, "x"),
            tri);
      check_fd("for_runtime N=" + std::to_string(n), is, is.inputs(), {1.0});
    }
  }
  // while (y < 10) y = y * x;  (an active condition; 0, 1 and 4 trips)
  {
    Stmt s = block({while_(cmp("Less__", var("y"), lit_int(10)),
                           {assign("y", mul(var("y"), var("x")))})});
    struct Case {
      double y0, x, y, dy0, dx;
    } cases[] = {{20, 2, 20, 1, 0}, {5, 3, 15, 3, 5}, {1, 2, 16, 16, 32}};
    for (const Case& c : cases) {
      Island is = lower(s, {{"x", scalar_in()}, {"y", scalar_in()}},
                        {{"x", {c.x}}, {"y", {c.y0}}}, {"y"});
      if (!lowered("while", is)) return;
      const Run r = run(is, is.inputs(), {1.0});
      close("while value", r.out[0], c.y);
      close("while grad x", grad_of(is, r, "x"), c.dx);
      close("while grad y", grad_of(is, r, "y"), c.dy0);
      check_fd("while", is, is.inputs(), {1.0});
    }
  }
  // Nested: for (i in 1:3) for (j in 1:N) s += x * i * j
  {
    Stmt s = block(
        {assign("s", lit_real(0)),
         for_(
             "i", lit_int(1), lit_int(3),
             {for_("j", lit_int(1), var("N", kInt),
                   {assign("s", add(var("s"), mul(mul(var("x"), var("i", kInt)),
                                                  var("j", kInt))))})})});
    Island is =
        lower(s, {{"x", scalar_in()}, {"s", scalar_in()}, {"N", int_in()}},
              {{"x", {0.5}}, {"s", {0.0}}, {"N", {3.0}}}, {"s"});
    if (lowered("nested", is)) {
      const Run r = run(is, is.inputs(), {1.0});
      close("nested value", r.out[0], 0.5 * 6 * 6);
      check_fd("nested", is, is.inputs(), {1.0});
    }
  }
}

// Covers refusal handling after removing all thread_local state:
// 1. Nested rolled-loop with an inner int-loop whose mutated integer is used
//    as a declaration extent: inner int-loop unrolls locally while outer loop
//    stays rolled.
// 2. Statement versioning (TernaryIf extent choice) inside a rolled loop:
//    statement versions locally while outer loop stays rolled.
// 3. Outer int-loop unrolling outside every rolled loop.
// 4. Concurrent multi-threaded lowering mixing all three cases plus a genuine
//    refusal, verifying zero cross-thread state leakage.
void test_model_loop_refusal_no_tls() {
  auto make_ternary = [](Expr c, Expr t, Expr f) {
    Expr e;
    e.kind = Expr::TernaryIf;
    e.args = {std::move(c), std::move(t), std::move(f)};
    e.unsized = kInt;
    e.data_only = true;
    return e;
  };
  auto make_x_opts = []() {
    ModelLowerOptions o;
    o.params_len = 1;
    o.read_param = [](const mir::Stmt& st, ParamRead* pr) {
      if (st.decl_id != "x") return false;
      pr->offset = 0;
      pr->raw_len = 1;
      pr->con = scalar_in();
      return true;
    };
    return o;
  };
  auto with_x = [](std::vector<Stmt> body) {
    body.insert(body.begin(), make_param_read("x", scalar_in()));
    return body;
  };
  auto lower_x = [&](const std::vector<Stmt>& body, const ModelPasses& passes,
                     const FunMap* funs = nullptr, double xval = 0.0) {
    return lower_model_body(body, {{"x", scalar_in()}}, {{"x", {xval}}}, {},
                            funs, passes);
  };
  auto count_fors = [](const Module& m) {
    size_t fors = 0;
    for (uint32_t oi = 0; oi < m.num_ops(); ++oi)
      fors += m.op(OpId{oi}).kind == OpKind::For;
    return fors;
  };

  // Case 1: nested rolled loop + inner int-loop unrolling.
  auto make_nested_int_loop = []() {
    return std::vector<Stmt>{
        decl("s", "SReal"), assign("s", lit_real(0)),
        for_("n", lit_int(1), lit_int(3),
             {decl("c", "SInt"), assign("c", lit_int(0)),
              for_("i", lit_int(1), lit_int(4),
                   {assign("c",
                           fun("Plus__", {var("c", kInt), lit_int(1)}, kInt))}),
              decl("v", "SVector", {var("c", kInt)}),
              assign("v", fun("rep_vector", {var("x"), var("c", kInt)}, kVec)),
              assign("s", add(var("s"), fun("sum", {var("v", kVec)})))}),
        target(var("s"))};
  };
  {
    ModelPasses passes;
    passes.enabled = false;
    Island is = lower_x(make_nested_int_loop(), passes, nullptr, 0.7);
    if (lowered("nested int-loop refusal", is)) {
      const size_t fors = count_fors(*is.res.program->module);
      expect_true("nested int-loop keeps outer For rolled", fors >= 1);
      expect_true("nested int-loop avoids whole-model restart",
                  is.res.restarts == 0);
      const Run r = run(is, is.inputs(), {});
      close("nested int-loop lp", r.lp, 12.0 * 0.7);
      close("nested int-loop grad", grad_of(is, r, "x"), 12.0);
    }
  }

  // Case 2: version_stmt refusal (TernaryIf extent) inside a rolled loop.
  auto make_version_stmt = [&]() {
    Expr cond = cmp("Greater__", var("i", kInt, true), lit_int(1));
    cond.unsized = kInt;
    cond.data_only = true;
    Expr choice = make_ternary(cond, lit_int(2), lit_int(3));
    return std::vector<Stmt>{for_(
        "i", lit_int(1), lit_int(3),
        {target(fun("sum", {fun("rep_vector", {var("x"), choice}, kVec)}))})};
  };
  {
    ModelPasses passes;
    passes.enabled = false;
    Island is = lower_x(make_version_stmt(), passes, nullptr, 0.5);
    if (lowered("version_stmt in rolled loop", is)) {
      const size_t fors = count_fors(*is.res.program->module);
      expect_true("version_stmt keeps outer For rolled", fors >= 1);
      expect_true("version_stmt avoids whole-model restart",
                  is.res.restarts == 0);
      const Run r = run(is, is.inputs(), {});
      // i=1 -> 3*x, i=2 -> 2*x, i=3 -> 2*x => 7*x
      close("version_stmt lp", r.lp, 7.0 * 0.5);
      close("version_stmt grad", grad_of(is, r, "x"), 7.0);
    }
  }

  // Case 3: outer int-loop unrolling outside any rolled loop.
  auto make_outer_int_loop = []() {
    return std::vector<Stmt>{
        decl("c", "SInt"),
        assign("c", lit_int(0)),
        for_("i", lit_int(1), lit_int(4),
             {assign("c",
                     fun("Plus__", {var("c", kInt), var("i", kInt)}, kInt))}),
        decl("v", "SVector", {var("c", kInt)}),
        assign("v", fun("rep_vector", {var("x"), var("c", kInt)}, kVec)),
        target(fun("sum", {var("v", kVec)}))};
  };
  {
    ModelPasses passes;
    passes.enabled = false;
    Island is = lower_x(make_outer_int_loop(), passes, nullptr, 0.4);
    if (lowered("outer int-loop refusal", is)) {
      const size_t fors = count_fors(*is.res.program->module);
      expect_true("outer int-loop handled with dynamic container", fors >= 1);
      expect_true("outer int-loop avoids whole-model restart",
                  is.res.restarts == 0);
      const Run r = run(is, is.inputs(), {});
      close("outer int-loop lp", r.lp, 10.0 * 0.4);
      close("outer int-loop grad", grad_of(is, r, "x"), 10.0);
    }
  }

  // Case 4: two successive local retries from one LoopSnapshot (inner int-loop
  // unroll + version_stmt inside the same outer rolled loop).
  auto make_multi_local_retry = [&]() {
    Expr cond = cmp("Greater__", var("n", kInt, true), lit_int(1));
    cond.unsized = kInt;
    cond.data_only = true;
    Expr choice = make_ternary(cond, lit_int(2), lit_int(3));
    return std::vector<Stmt>{
        decl("s", "SReal"), assign("s", lit_real(0)),
        for_("n", lit_int(1), lit_int(3),
             {decl("c", "SInt"), assign("c", lit_int(0)),
              for_("i", lit_int(1), lit_int(3),
                   {assign("c",
                           fun("Plus__", {var("c", kInt), lit_int(1)}, kInt))}),
              decl("v", "SVector", {var("c", kInt)}),
              assign("v", fun("rep_vector", {var("x"), var("c", kInt)}, kVec)),
              assign("s", add(var("s"), fun("sum", {var("v", kVec)}))),
              target(
                  fun("sum", {fun("rep_vector", {var("x"), choice}, kVec)}))}),
        target(var("s"))};
  };
  {
    ModelPasses passes;
    passes.enabled = false;
    Island is = lower_x(make_multi_local_retry(), passes, nullptr, 0.5);
    if (lowered("multi local retry from one snapshot", is)) {
      const size_t fors = count_fors(*is.res.program->module);
      expect_true("multi local retry keeps outer For rolled", fors >= 1);
      expect_true("multi local retry avoids whole-model restart",
                  is.res.restarts == 0);
      const Run r = run(is, is.inputs(), {});
      // s: 3 * 3 * x = 9x; version_stmt: (3 + 2 + 2) * x = 7x => 16x
      close("multi local retry lp", r.lp, 16.0 * 0.5);
      close("multi local retry grad", grad_of(is, r, "x"), 16.0);
    }
  }

  // Case 5: repeated callee across snapshot boundary (loop stays rolled in
  // first call before outer loop, then refuses inside outer loop -> must fall
  // back cleanly to whole-model restart).
  FunDef helper_fn;
  helper_fn.name = "count_and_scale";
  helper_fn.arg_names = {"x", "use_extent"};
  helper_fn.arg_views = {kReal, kInt};
  helper_fn.arg_data_only = {false, true};
  helper_fn.results = {kReal};
  helper_fn.body = {
      decl("c", "SInt"), assign("c", lit_int(0)),
      for_("i", lit_int(1), lit_int(3),
           {assign("c", fun("Plus__", {var("c", kInt), lit_int(1)}, kInt))}),
      if_(cmp("Greater__", var("use_extent", kInt, true), lit_int(0)),
          {decl("v", "SVector", {var("c", kInt)}),
           assign("v", fun("rep_vector", {var("x"), var("c", kInt)}, kVec)),
           ret(fun("sum", {var("v", kVec)}))}),
      ret(mul(var("x"), var("c", kInt)))};
  FunMap helper_funs{{"count_and_scale", &helper_fn}};
  auto make_repeated_callee = []() {
    return std::vector<Stmt>{
        target(fun("count_and_scale", {var("x"), lit_int(0)}, kReal,
                   Expr::Lib::UserDefined)),
        for_("n", lit_int(1), lit_int(2),
             {target(fun("count_and_scale", {var("x"), lit_int(1)}, kReal,
                         Expr::Lib::UserDefined))})};
  };
  {
    ModelPasses passes;
    passes.enabled = false;
    Island is = lower_x(make_repeated_callee(), passes, &helper_funs, 0.6);
    if (lowered("repeated callee across snapshot boundary", is)) {
      const Module& m = *is.res.program->module;
      std::vector<OpId> fn_fors;
      std::map<uint32_t, double> const_vals;
      std::function<void(RegionId)> collect_fors = [&](RegionId rid) {
        for (OpId oi : m.region(rid).ops) {
          const ir::Op op = m.op(oi);
          if (op.kind == OpKind::Const && op.n_out == 1)
            const_vals[m.out(op).v] = m.pool[op.aux];
          if (op.kind == OpKind::For) fn_fors.push_back(oi);
          for (uint16_t r = 0; r < op.n_regions; ++r)
            collect_fors(op.region_id(r));
        }
      };
      collect_fors(m.functions[is.res.program->plain_fn].body);
      expect_true("repeated callee keeps only outer For", fn_fors.size() == 1);
      if (fn_fors.size() == 1) {
        const ir::Op fop = m.op(fn_fors[0]);
        const ValueId lo_v = m.in(fop, 0);
        const ValueId hi_v = m.in(fop, 1);
        expect_true("repeated callee outer For is 1..2",
                    const_vals.count(lo_v.v) && const_vals[lo_v.v] == 1.0 &&
                        const_vals.count(hi_v.v) && const_vals[hi_v.v] == 2.0);
      }
      expect_true("repeated callee falls back to whole-model restart",
                  is.res.restarts >= 1);
      const Run r = run(is, is.inputs(), {});
      // First call: 3*x; outer loop (2 trips): 2 * 3*x = 6*x => 9*x
      close("repeated callee lp", r.lp, 9.0 * 0.6);
      close("repeated callee grad", grad_of(is, r, "x"), 9.0);
    }
  }

  // Case 6: while_loop inside a rolled for_loop with a TernaryIf extent choice
  // (exercises stable source_body pointers on version_stmt retry).
  auto make_while_in_for = [&]() {
    Expr cond = cmp("Greater__", var("n", kInt, true), lit_int(1));
    cond.unsized = kInt;
    cond.data_only = true;
    Expr choice = make_ternary(cond, lit_int(2), lit_int(3));
    return std::vector<Stmt>{for_(
        "n", lit_int(1), lit_int(3),
        {decl("k", "SInt"), assign("k", lit_int(0)),
         while_(
             cmp("Less__", var("k", kInt), var("n", kInt)),
             {target(fun("sum", {fun("rep_vector", {var("x"), choice}, kVec)})),
              assign("k",
                     fun("Plus__", {var("k", kInt), lit_int(1)}, kInt))})})};
  };
  {
    ModelPasses passes;
    passes.enabled = false;
    Island is = lower_x(make_while_in_for(), passes, nullptr, 0.3);
    if (lowered("while_loop version_stmt inside rolled for", is)) {
      expect_true("while_loop version_stmt avoids whole-model restart",
                  is.res.restarts == 0);
      const Run r = run(is, is.inputs(), {});
      // n=1: 1*3x = 3x; n=2: 2*2x = 4x; n=3: 3*2x = 6x => 13x
      close("while_loop version_stmt lp", r.lp, 13.0 * 0.3);
      close("while_loop version_stmt grad", grad_of(is, r, "x"), 13.0);
    }
  }

  // Case 7: recursive callee whose active loop `self` refuses in the base
  // case: local retry must decline because an earlier occurrence of `self` is
  // active on stmt_stack_, falling back to whole-model restart.
  FunDef rec_fn;
  rec_fn.name = "rec_loop";
  rec_fn.arg_names = {"x", "d"};
  rec_fn.arg_views = {kReal, kInt};
  rec_fn.arg_data_only = {false, true};
  rec_fn.results = {kReal};
  rec_fn.body = {
      decl("s", "SReal"), assign("s", lit_real(0)),
      for_("i", lit_int(1), lit_int(2),
           {if_(cmp("Greater__", var("d", kInt, true), lit_int(0)),
                {assign("s", add(var("s"),
                                 fun("rec_loop",
                                     {var("x"),
                                      fun("Minus__",
                                          {var("d", kInt), lit_int(1)}, kInt)},
                                     kReal, Expr::Lib::UserDefined)))},
                {decl("v", "SVector",
                      {fun("Plus__", {var("i", kInt), lit_int(0)}, kInt)}),
                 assign("v",
                        fun("rep_vector",
                            {var("x"),
                             fun("Plus__", {var("i", kInt), lit_int(0)}, kInt)},
                            kVec)),
                 assign("s", add(var("s"), fun("sum", {var("v", kVec)})))})}),
      ret(var("s"))};
  FunMap rec_funs{{"rec_loop", &rec_fn}};
  {
    ModelPasses passes;
    passes.enabled = false;
    std::vector<Stmt> body = {target(fun("rec_loop", {var("x"), lit_int(1)},
                                         kReal, Expr::Lib::UserDefined))};
    Island is = lower_x(body, passes, &rec_funs, 0.4);
    if (lowered("recursive active self loop refusal", is)) {
      // Inner recursive occurrence of `self` declines local retry because an
      // earlier occurrence is active on stmt_stack_; the outermost `self`
      // catches it and unrolls `self` across all recursion levels (0 Fors).
      expect_true("recursive self loop unrolled across all levels",
                  count_fors(*is.res.program->module) == 0);
      expect_true("recursive self loop handled at outermost snapshot",
                  is.res.restarts == 0);
      const Run r = run(is, is.inputs(), {});
      // d=1 calls d=0 twice; each d=0 sums rep_vector(x, 1) + rep_vector(x, 2)
      // = 3*x => 6*x total.
      close("recursive self loop lp", r.lp, 6.0 * 0.4);
      close("recursive self loop grad", grad_of(is, r, "x"), 6.0);
    }
  }

  // Case 8: concurrent multi-threaded lowering exercising active-loop refusals,
  // local retries, whole-model restarts, and unwinding with zero leakage.
  ensure_kernels_registered();
  std::atomic<int> thread_errors{0};
  std::vector<std::thread> workers;
  for (int tid = 0; tid < 8; ++tid) {
    workers.emplace_back([&, tid]() {
      ModelPasses passes;
      passes.enabled = false;
      ModelLowerOptions o = make_x_opts();
      o.funs = &helper_funs;
      for (int iter = 0; iter < 24; ++iter) {
        const int mode = (tid + iter) % 6;
        if (mode == 0) {
          auto res = lower_mir_model(with_x(make_nested_int_loop()), o, passes);
          if (!res.ok || count_fors(*res.program->module) < 1) ++thread_errors;
        } else if (mode == 1) {
          auto res =
              lower_mir_model(with_x(make_multi_local_retry()), o, passes);
          if (!res.ok || count_fors(*res.program->module) < 1) ++thread_errors;
        } else if (mode == 2) {
          auto res = lower_mir_model(with_x(make_repeated_callee()), o, passes);
          if (!res.ok) ++thread_errors;
        } else if (mode == 3) {
          auto res = lower_mir_model(with_x(make_while_in_for()), o, passes);
          if (!res.ok) ++thread_errors;
        } else if (mode == 4) {
          auto res = lower_mir_model(with_x(make_outer_int_loop()), o, passes);
          if (!res.ok || count_fors(*res.program->module) < 1) ++thread_errors;
        } else {
          // Genuine refusal unwinding through an active rolled loop.
          std::vector<Stmt> bad = with_x({for_(
              "i", lit_int(1), lit_int(3), {assign("no_such_var", var("x"))})});
          auto res = lower_mir_model(bad, o, passes);
          if (res.ok) ++thread_errors;
        }
      }
    });
  }
  for (std::thread& t : workers) t.join();
  expect_true("concurrent multi-threaded lowering zero errors",
              thread_errors.load() == 0);
}

void test_break_continue() {
  // for (i in 1:10) { if (s > 5) break; s = s + x; }
  const auto body = [] {
    return std::vector<Stmt>{
        if_(cmp("Greater__", var("s"), lit_int(5)), {jump(Stmt::Break)}),
        assign("s", add(var("s"), var("x")))};
  };
  for (bool runtime_bound : {false, true}) {
    Stmt s =
        block({assign("s", lit_real(0)),
               for_("i", lit_int(1),
                    runtime_bound ? var("N", kInt) : lit_int(10), body())});
    Island is =
        lower(s, {{"x", scalar_in()}, {"s", scalar_in()}, {"N", int_in()}},
              {{"x", {2.0}}, {"s", {0.0}}, {"N", {10.0}}}, {"s"});
    const std::string what = runtime_bound ? "break_runtime" : "break_known";
    if (!lowered(what, is)) return;
    const Run r = run(is, is.inputs(), {1.0});
    close(what + " value", r.out[0], 6.0);
    close(what + " grad", grad_of(is, r, "x"), 3.0);
    check_fd(what, is, is.inputs(), {1.0});
  }
  // for (i in 1:N) { if (x * i > 5) continue; s = s + x * i; }
  Stmt s = block(
      {assign("s", lit_real(0)),
       for_("i", lit_int(1), var("N", kInt),
            {if_(cmp("Greater__", mul(var("x"), var("i", kInt)), lit_int(5)),
                 {jump(Stmt::Continue)}),
             assign("s", add(var("s"), mul(var("x"), var("i", kInt))))})});
  Island is =
      lower(s, {{"x", scalar_in()}, {"s", scalar_in()}, {"N", int_in()}},
            {{"x", {2.0}}, {"s", {0.0}}, {"N", {6.0}}}, {"s"});
  if (!lowered("continue", is)) return;
  const Run r = run(is, is.inputs(), {1.0});
  close("continue value", r.out[0], 6.0);
  check_fd("continue", is, is.inputs(), {1.0});
}

void test_function_return() {
  // real f(real x) { if (x > 1) return x * x; return 3 * x; }
  FunDef f;
  f.name = "f";
  f.arg_names = {"x"};
  f.arg_views = {kReal};
  f.arg_data_only = {false};
  f.results = {kReal};
  f.body = {if_(cmp("Greater__", var("x"), lit_int(1)),
                {ret(mul(var("x"), var("x")))}),
            ret(mul(lit_int(3), var("x")))};
  // real g(real x, int n) { real s = 0; for (i in 1:n) { s = s + x;
  //   if (s > 3) return s; } return -s; }
  FunDef g;
  g.name = "g";
  g.arg_names = {"x", "n"};
  g.arg_views = {kReal, kInt};
  g.arg_data_only = {false, true};
  g.results = {kReal};
  g.body = {
      decl("s", "SReal"), assign("s", lit_real(0)),
      for_("i", lit_int(1), var("n", kInt),
           {assign("s", add(var("s"), var("x"))),
            if_(cmp("Greater__", var("s"), lit_int(3)), {ret(var("s"))})}),
      ret(fun("PMinus__", {var("s")}))};
  FunMap funs{{"f", &f}, {"g", &g}};
  Stmt s =
      block({assign("y", fun("f", {var("x")}, kReal, Expr::Lib::UserDefined)),
             assign("z", fun("g", {var("x"), var("N", kInt)}, kReal,
                             Expr::Lib::UserDefined))});
  for (double x : {2.0, 0.5}) {
    Island is = lower(s,
                      {{"x", scalar_in()},
                       {"y", scalar_in()},
                       {"z", scalar_in()},
                       {"N", int_in()}},
                      {{"x", {x}}, {"y", {0}}, {"z", {0}}, {"N", {4.0}}},
                      {"y", "z"}, &funs);
    if (!lowered("function_return", is)) return;
    const Run r = run(is, is.inputs(), {1.0, 0.0});
    close("early return value", r.out[0], x > 1 ? x * x : 3 * x);
    close("early return grad", grad_of(is, r, "x"), x > 1 ? 2 * x : 3.0);
    // g: x = 2 returns 4 after two trips; x = 0.5 never exceeds 3, -2.
    close("loop return value", r.out[1], x == 2.0 ? 4.0 : -2.0);
    check_fd("function_return", is, is.inputs(), {1.0, 1.0});
  }
}

void test_target_messages() {
  // target += -0.5 * square(x); print("x=", x); if (x < 0) reject("neg ", x);
  Stmt s = block(
      {target(mul(lit_real(-0.5), fun("square", {var("x")}))),
       internal("FnPrint", {lit_str("x="), var("x")}),
       if_(cmp("Less__", var("x"), lit_int(0)),
           {internal("FnReject", {lit_str("x is negative: "), var("x")})})});
  Island is = lower(s, {{"x", scalar_in()}}, {{"x", {2.0}}}, {});
  if (!lowered("target", is)) return;
  expect_true("target has_target", is.res.program->has_target);
  expect_true("target has_effect", is.res.program->has_effect);
  StanLirRunner r(is.res.program, false);
  std::string sink;
  r.set_print_sink(&sink);
  double x = 2.0;
  const double lp = r.forward(&x, nullptr);
  close("target lp", lp, -2.0);
  double g = 0;
  r.reverse(nullptr, 1.0, &g);
  close("target grad", g, -2.0);
  expect_true("print text '" + sink + "'",
              sink.find("x=2") != std::string::npos);
  x = -1.0;
  expect_true("reject throws domain_error",
              throws<std::domain_error>([&] { r.forward(&x, nullptr); },
                                        "x is negative: -1"));
  // The runner is usable after the exception.
  x = 3.0;
  close("after reject", r.forward(&x, nullptr), -4.5);
}

void test_indexing() {
  // a = v[2] + M[1, 2] + v[k] + A[2, 3];  w = v; w[2:3] = v[1:2];
  // b = w[1] + 2 * w[2] + 3 * w[3]
  OuterValue arr;
  arr.kind = ViewKind::Array;
  arr.leaf = ViewKind::Vector;
  arr.dims = {2, 3};
  arr.len = 6;
  Stmt s = block(
      {assign("a", add(add(add(index(var("v", kVec), {single(lit_int(2))}),
                               index(var("M", kMat),
                                     {single(lit_int(1)), single(lit_int(2))})),
                           index(var("v", kVec), {single(var("k", kInt))})),
                       index(var("A", kVecArr),
                             {single(lit_int(2)), single(lit_int(3))}))),
       decl("w", "SVector", {lit_int(3)}), assign("w", var("v", kVec)),
       assign("w", index(var("v", kVec), {between(1, 2)}, kVec),
              {between(2, 3)}),
       assign("b", add(add(index(var("w", kVec), {single(lit_int(1))}),
                           mul(lit_int(2),
                               index(var("w", kVec), {single(lit_int(2))}))),
                       mul(lit_int(3),
                           index(var("w", kVec), {single(lit_int(3))}))))});
  std::map<std::string, OuterValue> ext{
      {"v", vector_in(3)}, {"M", matrix_in(2, 2)}, {"A", arr},
      {"k", int_in()},     {"a", scalar_in()},     {"b", scalar_in()}};
  // M column-major: M[1,2] is storage cell 2.
  std::map<std::string, std::vector<double>> vals{{"v", {1, 2, 3}},
                                                  {"M", {10, 20, 30, 40}},
                                                  {"A", {1, 2, 3, 4, 5, 6}},
                                                  {"k", {3}},
                                                  {"a", {0}},
                                                  {"b", {0}}};
  Island is = lower(s, ext, vals, {"a", "b"});
  if (!lowered("indexing", is)) return;
  const Run r = run(is, is.inputs(), {1.0, 1.0});
  close("indexing a", r.out[0], 2 + 30 + 3 + 6);
  close("indexing b", r.out[1], 1 + 2 * 1 + 3 * 2);
  check_fd("indexing", is, is.inputs(), {1.0, 1.0});
  // A runtime index out of range throws Stan's out_of_range.
  auto bad_vals = vals;
  bad_vals["k"] = {5};
  Island bad = lower(s, ext, bad_vals, {"a", "b"});
  expect_true("index out of range", throws<std::out_of_range>([&] {
                run(bad, bad.inputs(), {1.0, 1.0});
              }));
}

// A[k][j] reads the one element that A[k, j] reads: no copy of the row A[k]
// (a Gather that the backward scatters back, zeros and all), the same value,
// gradient and index errors.
void test_chained_single_index() {
  OuterValue arr;
  arr.kind = ViewKind::Array;
  arr.leaf = ViewKind::Vector;
  arr.dims = {2, 3};
  arr.len = 6;
  const std::map<std::string, OuterValue> ext{
      {"A", arr}, {"k", int_in()}, {"j", int_in()}, {"a", scalar_in()}};
  const std::map<std::string, std::vector<double>> vals{
      {"A", {1, 2, 3, 4, 5, 6}}, {"k", {2}}, {"j", {3}}, {"a", {0}}};
  const auto read = [](bool chained) {
    Expr e =
        chained
            ? index(index(var("A", kVecArr), {single(var("k", kInt))}, kVec),
                    {single(var("j", kInt))})
            : index(var("A", kVecArr),
                    {single(var("k", kInt)), single(var("j", kInt))});
    return block({assign("a", mul(e, e))});
  };
  Island chained = lower(read(true), ext, vals, {"a"});
  Island flat = lower(read(false), ext, vals, {"a"});
  if (!lowered("chained index", chained) || !lowered("flat index", flat))
    return;
  int gathers = 0;
  for (uint32_t oi = 0; oi < chained.res.program->module->num_ops(); ++oi) {
    const ir::Op op = chained.res.program->module->op(OpId{oi});
    if (op.kind == OpKind::Gather && !(op.law & ir::kGatherRun)) ++gathers;
  }
  expect_eq("chained index: no row gather", gathers, 0);
  const Run r = run(chained, chained.inputs(), {1.0});
  close("chained index value", r.out[0], 36);
  check_fd("chained index", chained, chained.inputs(), {1.0});
  const auto message = [&](bool ch, const char* name, double v) {
    auto bv = vals;
    bv[name] = {v};
    Island is = lower(read(ch), ext, bv, {"a"});
    try {
      run(is, is.inputs(), {1.0});
    } catch (const std::out_of_range& e) {
      return std::string(e.what());
    } catch (...) {
      return std::string("other exception");
    }
    return std::string("no exception");
  };
  for (const auto& [name, v] : std::vector<std::pair<const char*, double>>{
           {"k", 3}, {"k", 0}, {"j", 4}, {"j", 0}}) {
    const std::string got = message(true, name, v);
    expect_true(std::string("chained index error: ") + got,
                got == message(false, name, v) && got != "no exception");
  }
}

void test_kernels() {
  // target += normal_lpdf(y | mu, sigma); d = dot_product(v, v);
  // u = M * v2;  t = sum(u)
  Expr density =
      fun("normal_lpdf", {var("y", kReal, true), var("mu"), var("sigma")});
  density.fn_suffix = mir::FnSuffix::Lpdf;
  Stmt s = block(
      {target(density),
       assign("d", fun("dot_product", {var("v", kVec), var("v", kVec)})),
       assign("t", fun("sum", {mul(var("M", kMat), var("u", kVec), kVec)}))});
  Island is = lower(s,
                    {{"y", scalar_in(false)},
                     {"mu", scalar_in()},
                     {"sigma", scalar_in()},
                     {"v", vector_in(3)},
                     {"M", matrix_in(2, 3)},
                     {"u", vector_in(3)},
                     {"d", scalar_in()},
                     {"t", scalar_in()}},
                    {{"y", {0.3}},
                     {"mu", {-0.2}},
                     {"sigma", {1.7}},
                     {"v", {1, -2, 0.5}},
                     {"M", {1, 2, 3, 4, 5, 6}},
                     {"u", {0.5, -1, 2}},
                     {"d", {0}},
                     {"t", {0}}},
                    {"d", "t"});
  if (!lowered("kernels", is)) return;
  const Run r = run(is, is.inputs(), {1.0, 1.0});
  const double z = (0.3 + 0.2) / 1.7;
  close("normal_lpdf", r.lp,
        -0.5 * z * z - std::log(1.7) - 0.5 * std::log(2 * M_PI), 1e-14);
  close("dot_product", r.out[0], 1 + 4 + 0.25);
  // M = [1 3 5; 2 4 6] column-major; M * u = [0.5-3+10, 1-4+12].
  close("matrix product sum", r.out[1], 7.5 + 9.0);
  check_fd("kernels", is, is.inputs(), {1.0, 1.0});
}

void test_checks_and_matrix_functions() {
  // FnCheck(x >= 0) in a region rejects a negative x where it runs, and
  // tcrossprod and quad_form_diag use their registered kernels.
  Stmt check = internal("FnCheck", {var("x"), lit_real(0.0)});
  check.check_transform = mir::Transform{};
  check.check_transform->kind = mir::Transform::Lower;
  check.check_transform->args = {lit_real(0.0)};
  check.check_var_name = "x";
  Stmt s = block(
      {check,
       assign("t", fun("sum", {fun("tcrossprod", {var("M", kMat)}, kMat)})),
       assign("q", fun("sum", {fun("quad_form_diag",
                                   {var("S", kMat), var("v", kVec)}, kMat)})),
       target(mul(var("x"), var("t")))});
  Island is = lower(s,
                    {{"x", scalar_in()},
                     {"M", matrix_in(2, 3)},
                     {"S", matrix_in(2, 2)},
                     {"v", vector_in(2)},
                     {"t", scalar_in()},
                     {"q", scalar_in()}},
                    {{"x", {2.0}},
                     {"M", {1, 2, 3, 4, 5, 6}},
                     {"S", {1, 2, 3, 4}},
                     {"v", {0.5, -2}},
                     {"t", {0}},
                     {"q", {0}}},
                    {"t", "q"});
  if (!lowered("checks and matrix functions", is)) return;
  const Run r = run(is, is.inputs(), {1.0, 1.0});
  // M = [1 3 5; 2 4 6]: M M' = [35 44; 44 56], whose sum is 179.
  close("tcrossprod", r.out[0], 179.0);
  // diag(v) S diag(v) with S = [1 3; 2 4]: [0.25 -3; -2 16], sum 11.25.
  close("quad_form_diag", r.out[1], 11.25);
  close("target", r.lp, 2.0 * 179.0);
  check_fd("checks and matrix functions", is, is.inputs(), {1.0, 1.0});
  std::vector<double> in = is.inputs();
  in[(size_t)is.param_spans.at("x").first] = -1.0;
  expect_true("FnCheck rejects a negative x",
              throws<std::domain_error>([&] { run(is, in, {1.0, 1.0}); }, "x"));
}

Stmt fn_check(mir::Transform::Kind kind, std::vector<Expr> args,
              std::vector<Expr> bounds, const char* name) {
  Stmt check = internal("FnCheck", std::move(args));
  check.check_transform = mir::Transform{};
  check.check_transform->kind = kind;
  check.check_transform->args = std::move(bounds);
  check.check_var_name = name;
  return check;
}

Expr int_array(const std::vector<long>& values) {
  std::vector<Expr> items;
  for (long v : values) items.push_back(lit_int(v));
  return fun("FnMakeArray", std::move(items), UnsizedView{1, UnsizedLeaf::Int},
             Expr::Lib::Internal);
}

void test_more_checks_and_kernels() {
  // An upper bound, a simplex and matching dimensions, each rejecting only
  // where its condition fails; a GP covariance and a CSR product through
  // their registered kernels; a scalar times a long vector through OP_MUL.
  Stmt dims = internal("check_matching_dims",
                       {lit_str("x"), lit_str("v"), var("v", kVec),
                        lit_str("w"), var("w", kVec)});
  dims.fn_lib = Expr::Lib::StanLib;
  dims.fn_name = "check_matching_dims";
  Expr gp =
      fun("gp_exp_quad_cov", {var("xs", kRealArr), var("a"), var("r")}, kMat);
  Expr csr = fun("csr_matrix_times_vector",
                 {lit_int(2), lit_int(3), var("cw", kVec), int_array({1, 3, 2}),
                  int_array({1, 3, 4}), var("cb", kVec)},
                 kVec);
  Stmt s = block(
      {fn_check(mir::Transform::Upper, {var("x"), lit_real(1.0)},
                {lit_real(1.0)}, "x"),
       dims, assign("g", fun("sum", {gp})), assign("c", fun("sum", {csr})),
       assign("m", fun("sum", {mul(var("x"), var("big", kVec), kVec)}))});
  std::vector<double> big(20);
  for (size_t k = 0; k < big.size(); ++k) big[k] = 0.1 * (double)k - 0.7;
  Island is = lower(s,
                    {{"x", scalar_in()},
                     {"p", vector_in(2)},
                     {"v", vector_in(2)},
                     {"w", vector_in(2)},
                     {"xs", vector_in(3, ViewKind::Array)},
                     {"a", scalar_in()},
                     {"r", scalar_in()},
                     {"cw", vector_in(3)},
                     {"cb", vector_in(3)},
                     {"big", vector_in(20)},
                     {"g", scalar_in()},
                     {"c", scalar_in()},
                     {"m", scalar_in()}},
                    {{"x", {0.5}},
                     {"p", {0.25, 0.75}},
                     {"v", {1, 2}},
                     {"w", {3, 4}},
                     {"xs", {0.0, 1.0, 3.0}},
                     {"a", {1.5}},
                     {"r", {2.0}},
                     {"cw", {1, 2, 3}},
                     {"cb", {10, 20, 30}},
                     {"big", big},
                     {"g", {0}},
                     {"c", {0}},
                     {"m", {0}}},
                    {"g", "c", "m"});
  if (!lowered("more checks and kernels", is)) return;
  const Run r = run(is, is.inputs(), {1.0, 1.0, 1.0});
  double want_g = 0;
  const double xs[3] = {0.0, 1.0, 3.0};
  for (double xi : xs)
    for (double xj : xs)
      want_g += 1.5 * 1.5 * std::exp(-(xi - xj) * (xi - xj) / (2 * 2.0 * 2.0));
  close("gp_exp_quad_cov", r.out[0], want_g, 1e-14);
  // Rows {w1 b1 + w2 b3, w3 b2} = {1*10 + 2*30, 3*20}.
  close("csr_matrix_times_vector", r.out[1], 70.0 + 60.0);
  double sum_big = 0;
  for (double b : big) sum_big += b;
  close("scalar times vector", r.out[2], 0.5 * sum_big, 1e-14);
  check_fd("more checks and kernels", is, is.inputs(), {1.0, 1.0, 1.0});
  {
    std::vector<double> in = is.inputs();
    in[(size_t)is.param_spans.at("x").first] = 2.0;
    expect_true("upper bound rejects x > 1", throws<std::domain_error>([&] {
                  run(is, in, {1.0, 1.0, 1.0});
                }));
  }
  {
    Expr bad_csr = fun("csr_matrix_times_vector",
                       {lit_int(2), lit_int(1), var("cw", kVec), int_array({}),
                        int_array({1, 2, 1}), var("cb", kVec)},
                       kVec);
    Island bad =
        lower(assign("c", fun("sum", {bad_csr})),
              {{"cw", vector_in(0)}, {"cb", vector_in(1)}, {"c", scalar_in()}},
              {{"cw", {}}, {"cb", {1.0}}, {"c", {0.0}}}, {"c"});
    if (lowered("empty non-monotone csr", bad))
      expect_true(
          "empty non-monotone csr rejects u",
          throws<std::out_of_range>([&] { run(bad, bad.inputs(), {1.0}); }));
  }
  Island simplex =
      lower(fn_check(mir::Transform::Simplex, {var("p", kVec)}, {}, "p"),
            {{"p", vector_in(2)}}, {{"p", {0.25, 0.75}}}, {});
  if (!lowered("simplex check", simplex)) return;
  StanLirRunner sr(simplex.res.program, false);
  std::vector<double> p = {0.25, 0.75};
  sr.forward_values(p.data(), nullptr);
  p[0] = 0.5;
  expect_true("simplex rejects a vector that does not sum to one",
              throws<std::domain_error>(
                  [&] { sr.forward_values(p.data(), nullptr); }, "simplex"));
  Island mismatch = lower(s,
                          {{"x", scalar_in()},
                           {"p", vector_in(2)},
                           {"v", vector_in(2)},
                           {"w", vector_in(3)},
                           {"xs", vector_in(3, ViewKind::Array)},
                           {"a", scalar_in()},
                           {"r", scalar_in()},
                           {"cw", vector_in(3)},
                           {"cb", vector_in(3)},
                           {"big", vector_in(20)},
                           {"g", scalar_in()},
                           {"c", scalar_in()},
                           {"m", scalar_in()}},
                          {}, {"g", "c", "m"});
  if (!lowered("check_matching_dims of different sizes", mismatch)) return;
  StanLirRunner bad(mismatch.res.program, false);
  std::vector<double> in((size_t)mismatch.res.program->n_inputs(), 0.25);
  std::vector<double> out((size_t)mismatch.res.program->n_outputs(), 0.0);
  expect_true("check_matching_dims rejects different sizes",
              throws<std::invalid_argument>(
                  [&] { bad.forward(in.data(), out.data()); }) ||
                  throws<std::domain_error>(
                      [&] { bad.forward(in.data(), out.data()); }));
}

void test_dot_self_variant() {
  // An active dot_self of a vector takes OP_DOT variant 1
  // (the Matrix<var> overload: squares summed in source
  // order, adjoint (2 * seed) * x); a dot_product keeps variant 0.
  Stmt s = block(
      {assign("d", fun("dot_self", {var("v", kVec)})),
       assign("e", fun("dot_product", {var("v", kVec), var("w", kVec)}))});
  Island is = lower(s,
                    {{"v", vector_in(3)},
                     {"w", vector_in(3)},
                     {"d", scalar_in()},
                     {"e", scalar_in()}},
                    {{"v", {0.5, -1.25, 2.0}},
                     {"w", {1.0, 2.0, 3.0}},
                     {"d", {0.0}},
                     {"e", {0.0}}},
                    {"d", "e"});
  if (!lowered("dot_self", is)) return;
  int self = 0, pair = 0;
  for (const KernelSite& site : is.res.program->module->sites) {
    if (site.opcode != OP_DOT) continue;
    if (site.variant == 1) ++self;
    if (site.variant == 0) ++pair;
  }
  expect_true("dot_self takes OP_DOT variant 1", self == 1);
  expect_true("dot_product takes OP_DOT variant 0", pair == 1);
  const Run r = run(is, is.inputs(), {1.0, 1.0});
  close("dot_self", r.out[0], 0.25 + 1.5625 + 4.0);
  close("dot_product", r.out[1], 0.5 - 2.5 + 6.0);
  close("dot_self + dot_product grad v[1]", grad_of(is, r, "v"), 2 * 0.5 + 1.0);
  check_fd("dot_self", is, is.inputs(), {1.0, 1.0});
}

void test_static_var() {
  // A data-only local feeds fmax and pow: their laws come from MIR, not
  // from dataflow, and an inactive live-in keeps its kStaticVar.
  Stmt d = decl("c", "SReal");
  d.decl_data_only = true;
  Expr fm = fun("fmax", {var("x"), var("c", kReal, true)});
  Stmt s = block({d, assign("c", lit_real(1.0)), assign("y", fm),
                  assign("z", mul(var("q"), var("x")))});
  OuterValue q = scalar_in(false);
  q.static_var = true;  // a var in CmdStan that no parameter reaches yet
  Island is = lower(
      s, {{"x", scalar_in()}, {"q", q}, {"y", scalar_in()}, {"z", scalar_in()}},
      {{"x", {1.0}}, {"q", {4.0}}, {"y", {0}}, {"z", {0}}}, {"y", "z"});
  if (!lowered("static_var", is)) return;
  const Module& m = *is.res.program->module;
  bool found = false;
  for (uint32_t oi = 0; oi < m.num_ops(); ++oi) {
    const ir::Op op = m.op(OpId{oi});
    if (op.kind == OpKind::Binary && op.sub == (uint16_t)BinaryOp::Fmax) {
      found = true;
      expect_true("fmax law from MIR", op.law == 1);
    }
  }
  expect_true("fmax lowered", found);
  const Run r = run(is, is.inputs(), {1.0, 1.0});
  // fmax(1, 1) with x the only var: the tie sends the adjoint to x.
  close("fmax tie grad + q", grad_of(is, r, "x"), 1.0 + 4.0);
  const Function& plain = m.functions[is.res.program->plain_fn];
  expect_true("params keep kStaticVar",
              m.type(plain.params[0]).has(kStaticVar));
  // An inactive parameter with kStaticVar keeps kStaticVar across activity
  // analysis without receiving kNeedsAdjoint.
  {
    Module m2;
    Builder b2(m2);
    const uint32_t f2 = b2.begin_function(FunctionRole::LogProb);
    const ValueId x2 = b2.param(Type::scalar(), true, true);
    const ValueId q2 = b2.param(Type::scalar(), true, false);
    b2.set_results({b2.binary(BinaryOp::Mul, q2, x2)});
    compute_activity(m2, f2);
    const Type& qt = m2.type(m2.functions[f2].params[1]);
    expect_true("inactive param keeps kStaticVar", qt.has(kStaticVar));
    expect_true("inactive param has no adjoint", !qt.has(kNeedsAdjoint));
  }
}

void test_refusals() {
  // target() works in whole-model scope; rng inside log_prob is refused.
  Stmt s = block({assign("y", fun("target", {}))});
  Island is = lower(s, {{"y", scalar_in()}}, {{"y", {0}}}, {"y"});
  expect_true("target() compiles in model", is.res.ok);
  Stmt r = block({assign("y", fun("normal_rng", {lit_real(0), lit_real(1)}))});
  r.body[0].rhs.fn_suffix = mir::FnSuffix::Rng;
  Island rng = lower(r, {{"y", scalar_in()}}, {{"y", {0}}}, {"y"});
  expect_true("rng refused", !rng.res.ok);
}

void test_reads_before_write() {
  // s = s + x reads the caller's s; so does an unrolled loop that updates it.
  Stmt a = block({assign("s", add(var("s"), var("x")))});
  Stmt b = block({for_("i", lit_int(1), lit_int(3),
                       {assign("s", add(var("s"), var("x")))})});
  for (const Stmt* st : {&a, &b}) {
    const double n = st == &a ? 1 : 3;
    Island is = lower(*st, {{"x", scalar_in()}, {"s", scalar_in()}},
                      {{"x", {0.25}}, {"s", {4.0}}}, {"s"});
    if (!lowered("reads_before_write", is)) return;
    expect_true("s is a live-in", is.param_spans.count("s") == 1 &&
                                      is.param_spans.count("x") == 1);
    const Run r = run(is, is.inputs(), {1.0});
    close("s + x value", r.out[0], 4.0 + n * 0.25);
    close("s + x grad s", grad_of(is, r, "s"), 1.0);
    close("s + x grad x", grad_of(is, r, "x"), n);
  }
}

int count_ops(const Module& m, OpKind kind, int sub = -1) {
  int n = 0;
  for (uint32_t oi = 0; oi < m.num_ops(); ++oi) {
    const ir::Op op = m.op(OpId{oi});
    if (op.kind == kind && (sub < 0 || op.sub == sub)) ++n;
  }
  return n;
}

void test_special_functions() {
  // lgamma, log1m, log_sum_exp(a, b), log_diff_exp, lmultiply, log_mix.
  Stmt s =
      block({assign("r1", fun("lgamma", {var("x")})),
             assign("r2", fun("log1m", {var("u")})),
             assign("r3", fun("log_sum_exp", {var("x"), var("y")})),
             assign("r4", fun("log_diff_exp", {var("x"), var("y")})),
             assign("r5", fun("lmultiply", {var("x"), var("y")})),
             assign("r6", fun("log_mix", {var("u"), var("x"), var("y")}))});
  std::map<std::string, OuterValue> ext{
      {"x", scalar_in()}, {"y", scalar_in()}, {"u", scalar_in()}};
  std::map<std::string, std::vector<double>> vals{
      {"x", {2.5}}, {"y", {0.75}}, {"u", {0.3}}};
  std::vector<std::string> outs;
  for (int k = 1; k <= 6; ++k) {
    const std::string n = "r" + std::to_string(k);
    ext[n] = scalar_in();
    vals[n] = {0};
    outs.push_back(n);
  }
  Island is = lower(s, ext, vals, outs);
  if (!lowered("special_functions", is)) return;
  const Module& m = *is.res.program->module;
  // Its table row's value and pullback are the native op's, bit for bit.
  expect_true("lgamma is native",
              count_ops(m, OpKind::Unary, (int)UnaryOp::Lgamma) > 0);
  expect_true("log1m is native",
              count_ops(m, OpKind::Unary, (int)UnaryOp::Log1m) > 0);
  expect_true("log_sum_exp",
              count_ops(m, OpKind::Binary, (int)BinaryOp::LogSumExp) > 0);
  expect_true("log_diff_exp",
              count_ops(m, OpKind::Binary, (int)BinaryOp::LogDiffExp) > 0);
  expect_true("lmultiply",
              count_ops(m, OpKind::Binary, (int)BinaryOp::MultiplyLog) > 0);
  expect_true("log_mix",
              count_ops(m, OpKind::Ternary, (int)TernaryOp::LogMix) > 0);
  const Run r = run(is, is.inputs(), {1, 1, 1, 1, 1, 1});
  close("lgamma", r.out[0], std::lgamma(2.5));
  close("log1m", r.out[1], std::log1p(-0.3));
  close("log_sum_exp", r.out[2], std::log(std::exp(2.5) + std::exp(0.75)));
  close("log_diff_exp", r.out[3], std::log(std::exp(2.5) - std::exp(0.75)));
  close("lmultiply", r.out[4], 2.5 * std::log(0.75));
  close("log_mix", r.out[5],
        std::log(0.3 * std::exp(2.5) + 0.7 * std::exp(0.75)));
  check_fd("special_functions", is, is.inputs(), {1, -0.5, 1, 0.25, 1, 2});
}

// x's bits, or any NaN where `want` is NaN.
bool same_value(double got, double want) {
  if (std::isnan(want)) return std::isnan(got);
  return std::memcmp(&got, &want, sizeof got) == 0;
}

void expect_values(const std::string& what, const std::vector<double>& xs,
                   const std::vector<double>& got,
                   const std::vector<double>& want) {
  if (got.size() != want.size()) {
    ++failures;
    std::printf("FAIL %s: %zu values, want %zu\n", what.c_str(), got.size(),
                want.size());
    return;
  }
  for (size_t k = 0; k < got.size(); ++k)
    if (!same_value(got[k], want[k])) {
      ++failures;
      std::printf("FAIL %s at x = %.17g: %.17g, want %.17g\n", what.c_str(),
                  xs[k], got[k], want[k]);
    }
}

// lgamma's native op gives block_math::lgamma_scalar's bits, and its pullback
// seed * block_math::digamma_scalar's, in the interpreter and in generated
// code, for scalars and for a vector. block_lgamma, the block loops' callout,
// gives the same bits for every element, in a block and alone: lgamma_lane
// (block_math_special.hpp, within 2 ULP of the true value,
// test_block_math_ulp) for positive normal x below 2^58, the integer table for
// integers below 512, and lgamma_fallback_scalar for the rest.
void test_lgamma_bits() {
  const double den = std::numeric_limits<double>::denorm_min();
  const double dmax = std::numeric_limits<double>::max();
  const double inf = std::numeric_limits<double>::infinity();
  const std::vector<double> xs{
      // Positive integers, in the table and past it.
      1, 2, 3, 4, 10, 100, 170, 171, 172, 510, 511, 512, 513, 1000,
      4503599627370496.0,
      // Positive non-integers.
      0.5, 1.5, 2.5, 510.5, 511.5, 1e-10,
      // Negative non-integers.
      -0.5, -1.5, -2.5, -100.25, -511.5, -1e-10,
      // Poles.
      -1, -2, -3, -511, -512, -1e6,
      // Signed zeros.
      0.0, -0.0,
      // Subnormals and the smallest normal.
      den, -den, 1e-310, -1e-310, std::numeric_limits<double>::min(),
      // Finite lgamma near overflow, and overflow.
      2.5e305, 1e306, dmax, -dmax,
      // NaN and infinities.
      std::numeric_limits<double>::quiet_NaN(), inf, -inf};
  const size_t n = xs.size();
  std::vector<double> want(n), dwant(n);
  for (size_t k = 0; k < n; ++k) {
    want[k] = block_math::lgamma_scalar(xs[k]);
    dwant[k] = 1.0 * block_math::digamma_scalar(xs[k]);
  }
  {
    std::vector<double> got(n), one(n), bwant(n);
    for (size_t k = 0; k < n; ++k) {
      const double x = xs[k];
      if (x >= 1.0 && x < 512.0 && x == std::floor(x)) {
        bwant[k] = stan::math::lgamma(x);
      } else if (x >= block_math::kLgammaLaneMin &&
                 x < block_math::kLgammaLaneMax) {
        bwant[k] = block_math::lgamma_lane(x);
      } else {
        bwant[k] = block_math::lgamma_fallback_scalar(x);
      }
    }
    block_math::block_lgamma(xs.data(), got.data(), (int)n);
    expect_values("block_lgamma", xs, got, bwant);
    for (size_t k = 0; k < n; ++k) block_math::block_lgamma(&xs[k], &one[k], 1);
    expect_values("block_lgamma alone", xs, one, bwant);
  }
  Stmt vs = block({assign("r", fun("lgamma", {var("v", kVec)}, kVec))});
  Island vec =
      lower(vs, {{"v", vector_in((int64_t)n)}, {"r", vector_in((int64_t)n)}},
            {{"v", xs}, {"r", std::vector<double>(n, 0.0)}}, {"r"});
  Stmt ss = block({assign("r", fun("lgamma", {var("x")}))});
  Island sca = lower(ss, {{"x", scalar_in()}, {"r", scalar_in()}},
                     {{"x", {0.0}}, {"r", {0.0}}}, {"r"});
  if (!lowered("lgamma vector", vec) || !lowered("lgamma scalar", sca)) return;
  expect_true("lgamma vector is native",
              count_ops(*vec.res.program->module, OpKind::Unary,
                        (int)UnaryOp::Lgamma) > 0);
  const char* force = std::getenv("STANLI_JIT_FORCE");
  const std::string saved = force ? force : "";
  for (int native = 0; native < 2; ++native) {
    if (native && !jit_available()) break;
    if (native) test_setenv("STANLI_JIT_FORCE", "1");
    const std::string tag = native ? " native" : " interp";
    const auto eval = [&](const Island& is, const std::vector<double>& xvals,
                          std::vector<double>* out, std::vector<double>* g) {
      std::vector<double> in = is.inputs();
      const auto sp = is.param_spans.count("v") ? is.param_spans.at("v")
                                                : is.param_spans.at("x");
      for (size_t k = 0; k < xvals.size(); ++k)
        in[(size_t)sp.first + k] = xvals[k];
      const std::vector<double> seed((size_t)is.seed_len, 1.0);
      Engine eng = Engine::Interp;
      const Run r = run(is, in, seed, native != 0, &eng);
      *out = r.out;
      g->assign(r.grad.begin() + sp.first,
                r.grad.begin() + sp.first + sp.second);
      if (native)
        expect_true("lgamma" + tag + " runs generated code",
                    eng == Engine::Native);
    };
    std::vector<double> out, g;
    eval(vec, xs, &out, &g);
    expect_values("lgamma vector" + tag, xs, out, want);
    expect_values("lgamma vector" + tag + " grad", xs, g, dwant);
    std::vector<double> so(n), sg(n);
    for (size_t k = 0; k < n; ++k) {
      eval(sca, {xs[k]}, &out, &g);
      so[k] = out.at(0);
      sg[k] = g.at(0);
    }
    expect_values("lgamma scalar" + tag, xs, so, want);
    expect_values("lgamma scalar" + tag + " grad", xs, sg, dwant);
  }
  if (force)
    test_setenv("STANLI_JIT_FORCE", saved.c_str());
  else
    test_unsetenv("STANLI_JIT_FORCE");
  // kLgammaSortedRec must reject duplicates where x + 1.0 == x (e.g. 2^53).
  {
    const double big = 9007199254740992.0;  // 2^53
    const std::vector<std::vector<double>> cases{
        {big, big, big, big},
        {big - 1.0, big, big, big, big + 2.0},
        {2.0, 3.0, 4.0, 5.0, 6.0},
    };
    for (size_t ci = 0; ci < cases.size(); ++ci) {
      const auto& cx = cases[ci];
      const uint32_t m = (uint32_t)cx.size();
      std::vector<double> got(m, 0.0), want_c(m, 0.0);
      vmvec::vm_vunary_disjoint(got.data(), cx.data(), m, UnaryOp::Lgamma,
                                kLgammaSortedRec);
      for (uint32_t k = 0; k < m; ++k)
        want_c[k] = block_math::lgamma_scalar(cx[k]);
      if (ci < 2) {
        expect_values("lgamma sorted rec dup case " + std::to_string(ci), cx,
                      got, want_c);
      } else {
        for (uint32_t k = 0; k < m; ++k) {
          const double rel =
              std::abs(got[k] - want_c[k]) / std::max(1.0, std::abs(want_c[k]));
          expect_true("lgamma sorted rec step " + std::to_string(k),
                      rel < 1e-13);
        }
      }
      // Pullback (digamma) must also reject duplicates at 2^53.
      std::vector<double> vals(3 * m, 1.0), adj(m, 0.0), dwant_c(m, 0.0);
      std::copy(cx.begin(), cx.end(), vals.begin());
      vmvec::VmUnaryVRule rec{};
      rec.vx = 0;
      rec.vy = m;
      rec.vseed = 2 * m;
      rec.len = m;
      rec.ow = 1;
      rec.op_aux =
          ((uint32_t)kLgammaSortedRec << 16) | (uint32_t)UnaryOp::Lgamma;
      vmvec::adj_unary_v<static_cast<int>(UnaryOp::Lgamma)>(rec, vals.data(),
                                                            adj.data());
      for (uint32_t k = 0; k < m; ++k)
        dwant_c[k] = (cx[k] > 0.0 && std::isfinite(cx[k]))
                         ? block_math::digamma_lane(cx[k])
                         : block_math::digamma_scalar(cx[k]);
      if (ci < 2) {
        expect_values("digamma sorted rec dup case " + std::to_string(ci), cx,
                      adj, dwant_c);
      } else {
        for (uint32_t k = 0; k < m; ++k) {
          const double rel = std::abs(adj[k] - dwant_c[k]) /
                             std::max(1.0, std::abs(dwant_c[k]));
          expect_true("digamma sorted rec step " + std::to_string(k),
                      rel < 1e-13);
        }
      }
    }
    // Run an explicitly kLgammaSortedRec-flagged vector program through both
    // the interpreter and forced JIT, asserting native execution and bitwise
    // forward + pullback parity across boundaries (NaN, +-Inf, negative,
    // < 2.0, 2^53 duplicates, and the 16-step re-anchor boundary).
    const double qnan = std::numeric_limits<double>::quiet_NaN();
    const double pinf = std::numeric_limits<double>::infinity();
    const std::vector<std::vector<double>> e2e_cases{
        {big, big, big, big, big + 2.0, qnan, pinf, -pinf},
        {-2.0, -1.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0},
        {2.0,  3.0,  4.0,  5.0,  6.0,  7.0,  8.0,  9.0,  10.0, 11.0, 12.0,
         13.0, 14.0, 15.0, 16.0, 17.0, 18.0, 19.0, 20.0, 21.0, 22.0},
    };
    const char* saved_jf = std::getenv("STANLI_JIT_FORCE");
    const std::string saved_jf_s = saved_jf ? saved_jf : "";
    for (size_t ci = 0; ci < e2e_cases.size(); ++ci) {
      const auto& cx = e2e_cases[ci];
      const int64_t m = (int64_t)cx.size();
      Stmt vs_rec = block({assign("r", fun("lgamma", {var("v", kVec)}, kVec))});
      Island rec_is =
          lower(vs_rec, {{"v", vector_in(m)}, {"r", vector_in(m)}},
                {{"v", cx}, {"r", std::vector<double>((size_t)m, 0.0)}}, {"r"});
      if (!lowered("lgamma sorted rec e2e", rec_is)) continue;
      Module& mod = const_cast<Module&>(*rec_is.res.program->module);
      int stamped_fwd = 0, stamped_bwd = 0;
      for (uint32_t oi = 0; oi < (uint32_t)mod.num_ops(); ++oi) {
        const OpId id{oi};
        const Op op = mod.op(id);
        if (op.kind == OpKind::Unary && (UnaryOp)op.sub == UnaryOp::Lgamma) {
          mod.set_op_aux(id, kLgammaSortedRec);
          ++stamped_fwd;
        } else if (op.kind == OpKind::AdjAccum &&
                   (AdjMode)op.sub == AdjMode::UnaryRule &&
                   (UnaryOp)(op.aux & 0xFFFFu) == UnaryOp::Lgamma) {
          mod.set_op_aux(id, ((uint32_t)kLgammaSortedRec << 16) |
                                 (uint32_t)UnaryOp::Lgamma);
          ++stamped_bwd;
        }
      }
      expect_true("lgamma sorted rec stamped fwd/bwd",
                  stamped_fwd > 0 && stamped_bwd > 0);
      const auto sp = rec_is.param_spans.at("v");
      std::vector<double> in = rec_is.inputs();
      for (int64_t k = 0; k < m; ++k)
        in[(size_t)(sp.first + k)] = cx[(size_t)k];
      const std::vector<double> seed((size_t)rec_is.seed_len, 1.0);
      Engine ei = Engine::Interp, ej = Engine::Interp;
      test_unsetenv("STANLI_JIT_FORCE");
      const Run ri = run(rec_is, in, seed, false, &ei);
      if (!jit_available()) continue;
      test_setenv("STANLI_JIT_FORCE", "1");
      const Run rj = run(rec_is, in, seed, true, &ej);
      expect_true("lgamma sorted rec runs native", ej == Engine::Native);
      auto same_bits = [](double a, double b) {
        if (std::isnan(a) && std::isnan(b)) return true;
        uint64_t ba = 0, bb = 0;
        std::memcpy(&ba, &a, sizeof(ba));
        std::memcpy(&bb, &b, sizeof(bb));
        return ba == bb;
      };
      bool fwd_ok = ri.out.size() == rj.out.size();
      for (size_t k = 0; fwd_ok && k < ri.out.size(); ++k)
        fwd_ok = same_bits(ri.out[k], rj.out[k]);
      bool bwd_ok = ri.grad.size() == rj.grad.size();
      for (size_t k = 0; bwd_ok && k < ri.grad.size(); ++k)
        bwd_ok = same_bits(ri.grad[k], rj.grad[k]);
      expect_true(
          "lgamma sorted rec JIT/interp fwd bits case " + std::to_string(ci),
          fwd_ok);
      expect_true(
          "lgamma sorted rec JIT/interp bwd bits case " + std::to_string(ci),
          bwd_ok);
    }
    if (saved_jf)
      test_setenv("STANLI_JIT_FORCE", saved_jf_s.c_str());
    else
      test_unsetenv("STANLI_JIT_FORCE");
  }
}

void test_densities() {
  // target += normal_lpdf(v | m, sigma) with vectors, then normal_lupdf.
  Expr full =
      fun("normal_lpdf", {var("v", kVec, true), var("m", kVec), var("sigma")});
  full.fn_suffix = mir::FnSuffix::Lpdf;
  Expr prop =
      fun("normal_lupdf", {var("v", kVec, true), var("m", kVec), var("sigma")});
  prop.fn_suffix = mir::FnSuffix::Lpdf;
  prop.fn_propto = true;
  prop.name = "normal_lpdf";
  OuterValue data_v = vector_in(3);
  data_v.active = false;
  data_v.static_var = false;
  const std::vector<double> v{0.5, -1, 2}, mu{0.25, 0.5, 1.5};
  const double sigma = 1.3;
  double ss = 0;
  for (int k = 0; k < 3; ++k) ss += (v[k] - mu[k]) * (v[k] - mu[k]);
  const double kernel = -0.5 * ss / (sigma * sigma) - 3 * std::log(sigma);
  for (const Expr* e : {&full, &prop}) {
    Stmt s = block({target(*e)});
    Island is =
        lower(s, {{"v", data_v}, {"m", vector_in(3)}, {"sigma", scalar_in()}},
              {{"v", v}, {"m", mu}, {"sigma", {sigma}}}, {});
    if (!lowered("densities", is)) return;
    const Run r = run(is, is.inputs(), {});
    const bool propto = e == &prop;
    close(propto ? "normal_lupdf" : "normal_lpdf vector", r.lp,
          kernel - (propto ? 0.0 : 1.5 * std::log(2 * M_PI)), 1e-14);
    check_fd(propto ? "normal_lupdf" : "normal_lpdf", is, is.inputs(), {});
  }
}

void test_transforms_extrema() {
  // y = lower_bound_jacobian(x, lb) adds x to the target; m = max(v).
  Stmt s =
      block({assign("y", fun("lower_bound_jacobian", {var("x"), var("lb")})),
             assign("m", fun("max", {var("v", kVec)}))});
  Island is = lower(s,
                    {{"x", scalar_in()},
                     {"lb", scalar_in()},
                     {"v", vector_in(4)},
                     {"y", scalar_in()},
                     {"m", scalar_in()}},
                    {{"x", {0.4}},
                     {"lb", {-1}},
                     {"v", {1, 3, 3, -2}},
                     {"y", {0}},
                     {"m", {0}}},
                    {"y", "m"});
  if (!lowered("transforms_extrema", is)) return;
  const Run r = run(is, is.inputs(), {1.0, 1.0});
  close("lower_bound value", r.out[0], -1 + std::exp(0.4));
  close("lower_bound jacobian", r.lp, 0.4);
  close("max value", r.out[1], 3);
  // The tie sends the adjoint to the first maximum.
  const size_t at = (size_t)is.param_spans.at("v").first;
  expect_eq("max grad v[1]", r.grad[at + 0] + 0.0, 0.0);
  expect_eq("max grad v[2]", r.grad[at + 1], 1.0);
  expect_eq("max grad v[3]", r.grad[at + 2] + 0.0, 0.0);
  close("lower_bound grad x", grad_of(is, r, "x"), std::exp(0.4) + 1.0);
}

void test_more_review() {
  // ordered_jacobian: y = (x1, x1 + e^x2, ...), and the target gains x2 + x3.
  {
    Stmt s =
        block({assign("y", fun("ordered_jacobian", {var("x", kVec)}, kVec))});
    Island is = lower(s, {{"x", vector_in(3)}, {"y", vector_in(3)}},
                      {{"x", {0.5, -1, 0.3}}, {"y", {0, 0, 0}}}, {"y"});
    if (lowered("ordered_jacobian", is)) {
      const Run r = run(is, is.inputs(), {1, 1, 1});
      close("ordered y1", r.out[0], 0.5);
      close("ordered y2", r.out[1], 0.5 + std::exp(-1.0));
      close("ordered y3", r.out[2], 0.5 + std::exp(-1.0) + std::exp(0.3));
      close("ordered jacobian", r.lp, -1 + 0.3);
      check_fd("ordered_jacobian", is, is.inputs(), {1, -2, 0.5});
    }
  }
  // A break in an inner runtime loop, then more statements in the outer
  // body: each outer trip adds x once, then 10 x.
  for (bool runtime_outer : {false, true}) {
    Stmt s = block(
        {assign("s", lit_real(0)),
         for_("i", lit_int(1), runtime_outer ? var("M", kInt) : lit_int(2),
              {for_("j", lit_int(1), var("N", kInt),
                    {if_(cmp("Greater__", var("j", kInt), lit_int(1)),
                         {jump(Stmt::Break)}),
                     assign("s", add(var("s"), var("x")))}),
               assign("s", add(var("s"), mul(lit_real(10), var("x"))))})});
    Island is =
        lower(s,
              {{"x", scalar_in()},
               {"s", scalar_in()},
               {"N", int_in()},
               {"M", int_in()}},
              {{"x", {0.5}}, {"s", {0}}, {"N", {5}}, {"M", {2}}}, {"s"});
    const std::string what =
        runtime_outer ? "inner_break_runtime" : "inner_break";
    if (!lowered(what, is)) continue;
    const Run r = run(is, is.inputs(), {1.0});
    close(what + " value", r.out[0], 22 * 0.5);
    close(what + " grad", grad_of(is, r, "x"), 22);
  }
  // log1m rejects x > 1 the way Stan does.
  {
    Stmt s = block({assign("r", fun("log1m", {var("u")}))});
    Island is = lower(s, {{"u", scalar_in()}, {"r", scalar_in()}},
                      {{"u", {1.5}}, {"r", {0}}}, {"r"});
    if (lowered("log1m_domain", is))
      expect_true("log1m(1.5) throws", throws<std::domain_error>([&] {
                    run(is, is.inputs(), {1.0});
                  }));
  }
}

// --- the fused callback Jacobian
//
// InterpRunner::callback_jacobian runs one forward, then one reverse sweep
// per result element, and writes the rows where a sink says. The oracle is
// the runner's public sweeps, which is how it computed the Jacobian before:
// callback_forward, then callback_backward seeded with one result element
// at a time from an all-zero adjoint array. The two agree bit for bit on the
// interpreter and on native code, and the two engines agree with each other.

bool same_bits(const std::vector<double>& a, const std::vector<double>& b) {
  return a.size() == b.size() &&
         (a.empty() ||
          std::memcmp(a.data(), b.data(), a.size() * sizeof(double)) == 0);
}

// The same bits, except that any NaN matches a NaN: generated code may
// give a NaN another sign or payload than the interpreter's.
bool same_values(const std::vector<double>& a, const std::vector<double>& b) {
  if (a.size() != b.size()) return false;
  for (size_t k = 0; k < a.size(); ++k)
    if (std::memcmp(&a[k], &b[k], sizeof(double)) != 0 &&
        !(std::isnan(a[k]) && std::isnan(b[k])))
      return false;
  return true;
}

struct Jac {
  std::vector<double> out, jac;
};

Jac oracle_jacobian(InterpRunner& r, const std::vector<double>& in) {
  const int64_t n_in = r.n_params(), n_out = r.n_results();
  Jac j;
  j.out.assign((size_t)n_out, 0.0);
  j.jac.assign((size_t)(n_out * n_in), 0.0);
  r.callback_forward(in.data(), j.out.data());
  std::vector<double> seed((size_t)n_out, 0.0);
  for (int64_t k = 0; k < n_out; ++k) {
    seed[(size_t)k] = 1.0;
    r.callback_backward(seed.data(), j.jac.data() + k * n_in);
    seed[(size_t)k] = 0.0;
  }
  return j;
}

// Each parameter's values in the packed input.
std::vector<const double*> split(const std::vector<int64_t>& lens,
                                 const std::vector<double>& in) {
  std::vector<const double*> ins;
  const double* at = in.data();
  for (int64_t len : lens) {
    ins.push_back(at);
    at += len;
  }
  return ins;
}

// Whole rows of an n_out x n_in matrix: each parameter's columns start at
// its offset in the row.
template <typename Runner>
Jac fused_full(Runner& r, const std::vector<int64_t>& lens,
               const std::vector<double>& in, int64_t n_out) {
  const int64_t n_in = (int64_t)in.size();
  Jac j;
  j.out.assign((size_t)n_out, 0.0);
  j.jac.assign((size_t)(n_out * n_in), 0.0);
  std::vector<double*> cols;
  std::vector<int64_t> stride;
  int64_t at = 0;
  for (int64_t len : lens) {
    cols.push_back(j.jac.data() + at);
    stride.push_back(n_in);
    at += len;
  }
  const std::vector<const double*> ins = split(lens, in);
  r.callback_jacobian(
      JacobianIo{ins.data(), j.out.data(), cols.data(), stride.data()});
  return j;
}

// Every other parameter, each in a block of its own whose rows have one
// padding element, and no results: the padding keeps its fill and each
// block holds the oracle's columns.
void check_partial(const std::string& what, InterpRunner& r,
                   const std::vector<int64_t>& lens,
                   const std::vector<double>& in, const Jac& want) {
  const int64_t n_in = (int64_t)in.size(), n_out = r.n_results();
  const double fill = 7.25;
  std::vector<std::vector<double>> blocks(lens.size());
  std::vector<double*> cols(lens.size(), nullptr);
  std::vector<int64_t> stride(lens.size(), 0);
  for (size_t p = 0; p < lens.size(); p += 2) {
    blocks[p].assign((size_t)(n_out * (lens[p] + 1)), fill);
    cols[p] = blocks[p].data();
    stride[p] = lens[p] + 1;
  }
  const std::vector<const double*> ins = split(lens, in);
  r.callback_jacobian(
      JacobianIo{ins.data(), nullptr, cols.data(), stride.data()});
  bool ok = true;
  int64_t at = 0;
  for (size_t p = 0; p < lens.size(); at += lens[p], ++p) {
    if (!cols[p]) continue;
    for (int64_t row = 0; row < n_out; ++row) {
      const double* b = blocks[p].data() + row * stride[p];
      ok &= std::memcmp(b, want.jac.data() + row * n_in + at,
                        (size_t)lens[p] * sizeof(double)) == 0;
      ok &= ::same_bits(b[lens[p]], fill);
    }
  }
  expect_true(what + " partial sink", ok);
}

// out and the whole n_out x n_in Jacobian, row-major.
void full_jacobian(StanLirRunner& r, const double* in, double* out,
                   double* jac) {
  const int64_t n_in = r.program().n_inputs();
  std::vector<double*> cols;
  std::vector<int64_t> stride;
  int64_t at = 0;
  for (const LiveIn& li : r.program().ins) {
    cols.push_back(jac + at);
    stride.push_back(n_in);
    at += li.len;
  }
  std::vector<const double*> ins;
  for (const LiveIn& li : r.program().ins) {
    ins.push_back(in);
    in += li.len;
  }
  r.callback_jacobian(JacobianIo{ins.data(), out, cols.data(), stride.data()});
}

void check_fused(const std::string& name,
                 const std::shared_ptr<const StanLirProgram>& program,
                 const std::vector<std::vector<double>>& inputs) {
  const Module& m = *program->module;
  const AdResult ad = program->ad;
  std::vector<int64_t> lens;
  for (ValueId p : m.functions[ad.fwd_fn].params)
    lens.push_back(m.type(p).size());
  // Engines: the interpreter (0) and the JIT (1).
  std::vector<Jac> by_engine[2];
  for (int native = 0; native < 2; ++native) {
    if (native && !jit_available()) break;
    const std::string tag = name + (native ? " native" : " interp");
    InterpRunner oracle(m, ad, program->plain_fn);
    InterpRunner fused(m, ad, program->plain_fn);
    if (native) {
      JitPolicy policy;
      policy.mode = JitMode::Force;
      JitEntries e;
      e.fwd = ad.fwd_fn;
      e.bwd = ad.bwd_fn;
      e.plain = program->plain_fn;
      e.jacobian = true;
      const auto code = JitRunner::compile(m, e, policy, tag);
      if (!code->compiled()) {
        ++failures;
        std::printf("FAIL %s compiles: %s\n", tag.c_str(),
                    code->fallback().c_str());
        break;
      }
      expect_true(tag + " has a Jacobian entry",
                  code->direct(ad.fwd_fn, ad.bwd_fn).jac != nullptr);
      oracle.set_jit(code);
      fused.set_jit(code);
    }
    for (size_t k = 0; k < inputs.size(); ++k) {
      const std::vector<double>& in = inputs[k];
      const std::string at = tag + " input " + std::to_string(k);
      const Jac want = oracle_jacobian(oracle, in);
      const Jac got = fused_full(fused, lens, in, fused.n_results());
      expect_true(at + " results", same_bits(got.out, want.out));
      expect_true(at + " rows", same_bits(got.jac, want.jac));
      check_partial(at, fused, lens, in, want);
      // Leave other adjoints, tape cursors and values behind: a sweep with
      // another seed, then a values-only forward.
      std::vector<double> seed((size_t)fused.n_results()), g(in.size());
      for (size_t s = 0; s < seed.size(); ++s)
        seed[s] = 0.375 * (double)(s + 1);
      fused.callback_backward(seed.data(), g.data());
      fused.forward_double(in.data());
      const Jac again = fused_full(fused, lens, in, fused.n_results());
      expect_true(at + " rows after other sweeps",
                  same_bits(again.jac, want.jac));
      by_engine[native].push_back(got);
    }
  }
  if (!by_engine[1].empty()) {
    for (size_t k = 0; k < inputs.size(); ++k) {
      const std::string at = name + " input " + std::to_string(k);
      expect_true(at + " native results match the interpreter",
                  same_values(by_engine[1][k].out, by_engine[0][k].out));
      expect_true(at + " native rows match the interpreter",
                  same_values(by_engine[1][k].jac, by_engine[0][k].jac));
    }
  }
  // The runner seam, with the program's own JIT slot.
  StanLirRunner r(program, true);
  const Jac want = by_engine[0].empty() ? Jac{} : by_engine[0][0];
  const Jac got = fused_full(r, lens, inputs[0], program->n_outputs());
  expect_true(name + " runner rows", same_bits(got.jac, want.jac));
  JitPolicy env;
  env.apply_env();
  if (jit_available() && env.mode != JitMode::Off)
    expect_true(name + " runner runs native code",
                r.engine() == Engine::Native);
}

// --- callbacks

FunDef oscillator() {
  // vector f(real t, vector y, real theta) { return [y[2], -theta * y[1]]'; }
  FunDef f;
  f.name = "osc";
  f.arg_names = {"t", "y", "theta"};
  f.arg_views = {kReal, kVec, kReal};
  f.arg_data_only = {true, false, false};
  f.results = {kVec};
  Expr row = fun("FnMakeRowVec",
                 {index(var("y", kVec), {single(lit_int(2))}),
                  mul(fun("PMinus__", {var("theta")}),
                      index(var("y", kVec), {single(lit_int(1))}))},
                 kRowVec, Expr::Lib::Internal);
  f.body = {ret(fun("transpose", {row}, kVec))};
  return f;
}

void test_ode_callback() {
  const FunDef f = oscillator();
  const FunMap funs{{"osc", &f}};
  std::vector<CallbackArg> args(1);
  args[0].is_param = true;
  args[0].len = 1;
  const LowerResult res = compile_ode_callback(f, funs, 2, args);
  if (!res.ok) {
    ++failures;
    std::printf("FAIL ode callback refused: %s\n", res.why.c_str());
    return;
  }
  expect_true("ode multi_sweep", res.program->multi_sweep);
  StanLirRunner r(res.program, false);
  // inputs: t, y[2], theta
  const std::vector<double> in{0.25, 0.7, -1.3, 2.5};
  std::vector<double> out(2), jac(2 * 4);
  full_jacobian(r, in.data(), out.data(), jac.data());
  close("ode f0", out[0], -1.3);
  close("ode f1", out[1], -2.5 * 0.7);
  const double want[2][4] = {{0, 0, 1, 0}, {0, -2.5, 0, -0.7}};
  for (int i = 0; i < 2; ++i)
    for (int j = 0; j < 4; ++j)
      close("ode jac[" + std::to_string(i) + "][" + std::to_string(j) + "]",
            jac[(size_t)(i * 4 + j)], want[i][j]);
  // Non-destructive: the same seed twice gives the same row.
  std::vector<double> g1(4), g2(4);
  const double seed[2] = {0.3, -0.9};
  r.callback_backward(seed, g1.data());
  r.callback_backward(seed, g2.data());
  for (int j = 0; j < 4; ++j) expect_eq("ode sweep repeat", g1[j], g2[j]);
  check_fused("ode", res.program, {in, {-3.5, 0.0, -0.0, 1e-300}});
}

// An ODE right-hand side with quotients, whose partials run as callback
// Div rules (the C++ JIT emits them inline):
//   f(t, y, theta) = [y[1] / theta, theta / y[2] + y[2] / y[2]]'
// at ordinary points, a zero denominator, a subnormal one and NaN.
void test_ode_callback_div() {
  FunDef f;
  f.name = "qf";
  f.arg_names = {"t", "y", "theta"};
  f.arg_views = {kReal, kVec, kReal};
  f.arg_data_only = {true, false, false};
  f.results = {kVec};
  const auto y = [](long k) {
    return index(var("y", kVec), {single(lit_int(k))});
  };
  Expr row = fun("FnMakeRowVec",
                 {fun("Divide__", {y(1), var("theta")}),
                  add(fun("Divide__", {var("theta"), y(2)}),
                      fun("Divide__", {y(2), y(2)}))},
                 kRowVec, Expr::Lib::Internal);
  f.body = {ret(fun("transpose", {row}, kVec))};
  const FunMap funs{{"qf", &f}};
  std::vector<CallbackArg> args(1);
  args[0].is_param = true;
  args[0].len = 1;
  const LowerResult res = compile_ode_callback(f, funs, 2, args);
  if (!res.ok) {
    ++failures;
    std::printf("FAIL ode div callback refused: %s\n", res.why.c_str());
    return;
  }
  const double nan = std::numeric_limits<double>::quiet_NaN();
  // inputs: t, y[2], theta
  check_fused("ode div", res.program,
              {{0.25, 0.7, -1.3, 2.5},
               {0.0, 0.0, 1e-310, 3.0},
               {0.0, 2.0, 0.0, 1e-300},
               {0.0, 1e300, -1e-308, 0.0},
               {0.0, 1.0, nan, 2.0}});
}

// erfc in a callback: its pullback, s * erfc_slope(x), with the |x| <= 2
// split (1.9 and 1.99 square with an error that the far form would use), the
// square-error correction past it and -0.0 where exp(-x x) underflows (x past
// about 27.3).
//   qf(t, y, theta) = [erfc(y[1] * theta), erfc(y[2])]'
void test_ode_callback_erfc() {
  FunDef f;
  f.name = "qf";
  f.arg_names = {"t", "y", "theta"};
  f.arg_views = {kReal, kVec, kReal};
  f.arg_data_only = {true, false, false};
  f.results = {kVec};
  const auto y = [](long k) {
    return index(var("y", kVec), {single(lit_int(k))});
  };
  Expr row = fun("FnMakeRowVec",
                 {fun("erfc", {mul(y(1), var("theta"))}), fun("erfc", {y(2)})},
                 kRowVec, Expr::Lib::Internal);
  f.body = {ret(fun("transpose", {row}, kVec))};
  const FunMap funs{{"qf", &f}};
  std::vector<CallbackArg> args(1);
  args[0].is_param = true;
  args[0].len = 1;
  const LowerResult res = compile_ode_callback(f, funs, 2, args);
  if (!res.ok) {
    ++failures;
    std::printf("FAIL ode erfc callback refused: %s\n", res.why.c_str());
    return;
  }
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double inf = std::numeric_limits<double>::infinity();
  // inputs: t, y[2], theta
  check_fused("ode erfc", res.program,
              {{0.25, 0.7, -1.3, 2.5},
               {0.0, 2.0, 2.0, 1.0},
               {0.0, 1.9, 1.99, 1.0},
               {0.0, 1.0, -2.0000000000000004, 2.0000000000000004},
               {0.0, 3.0, 5.5, -1.0},
               {0.0, 27.0, -27.5, 1.0},
               {0.0, 0.0, 30.0, 4.0},
               {0.0, 1.0, inf, -inf},
               {0.0, 1.0, nan, 2.0}});
}

void test_dae_algebra_quadrature() {
  // DAE residual r(t, y, yp, k) = yp + k * y.
  FunDef dae;
  dae.name = "res";
  dae.arg_names = {"t", "y", "yp", "k"};
  dae.arg_views = {kReal, kVec, kVec, kReal};
  dae.results = {kVec};
  dae.body = {
      ret(add(var("yp", kVec), mul(var("k"), var("y", kVec), kVec), kVec))};
  // Algebra f(x, theta) = x - theta (theta a vector); solver ABI keeps dummy t.
  FunDef alg;
  alg.name = "alg";
  alg.arg_names = {"x", "theta"};
  alg.arg_views = {kVec, kVec};
  alg.results = {kVec};
  alg.body = {ret(sub(var("x", kVec), var("theta", kVec), kVec))};
  // Integrand g(x, xc, theta) = x * exp(-theta * x).
  FunDef quad;
  quad.name = "g";
  quad.arg_names = {"x", "xc", "theta"};
  quad.arg_views = {kReal, kReal, kReal};
  quad.results = {kReal};
  quad.body = {ret(mul(
      var("x"), fun("exp", {mul(fun("PMinus__", {var("theta")}), var("x"))})))};
  const FunMap funs{{"res", &dae}, {"alg", &alg}, {"g", &quad}};
  {
    std::vector<CallbackArg> args(1);
    args[0].is_param = true;
    args[0].len = 1;
    const LowerResult res = compile_dae_callback(dae, funs, 2, args);
    if (!res.ok) {
      ++failures;
      std::printf("FAIL dae refused: %s\n", res.why.c_str());
    } else {
      StanLirRunner r(res.program, false);
      // t, y[2], yp[2], k
      const std::vector<double> in{0, 1.5, -2, 0.25, 0.5, 3};
      std::vector<double> out(2), jac(12);
      full_jacobian(r, in.data(), out.data(), jac.data());
      close("dae r0", out[0], 0.25 + 4.5);
      close("dae r1", out[1], 0.5 - 6);
      const double want[2][6] = {{0, 3, 0, 1, 0, 1.5}, {0, 0, 3, 0, 1, -2}};
      for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 6; ++j)
          close("dae jac", jac[(size_t)(i * 6 + j)], want[i][j]);
      check_fused("dae", res.program, {in});
    }
  }
  {
    std::vector<CallbackArg> args(1);
    args[0].is_param = true;
    args[0].len = 2;
    const LowerResult res = compile_algebra_callback(alg, funs, 2, args);
    if (!res.ok) {
      ++failures;
      std::printf("FAIL algebra refused: %s\n", res.why.c_str());
    } else {
      StanLirRunner r(res.program, false);
      const std::vector<double> in{0, 1, 2, 0.5, 0.25};
      std::vector<double> out(2), jac(10);
      full_jacobian(r, in.data(), out.data(), jac.data());
      close("algebra f0", out[0], 0.5);
      const double want[2][5] = {{0, 1, 0, -1, 0}, {0, 0, 1, 0, -1}};
      for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 5; ++j)
          close("algebra jac", jac[(size_t)(i * 5 + j)], want[i][j]);
      check_fused("algebra", res.program, {in});
    }
  }
  {
    std::vector<CallbackArg> args(1);
    args[0].is_param = true;
    args[0].len = 1;
    const LowerResult res = compile_quadrature_callback(quad, funs, args);
    if (!res.ok) {
      ++failures;
      std::printf("FAIL quadrature refused: %s\n", res.why.c_str());
    } else {
      StanLirRunner r(res.program, false);
      const double x = 0.8, th = 1.25;
      const std::vector<double> in{x, 0.0, th};
      std::vector<double> out(1), jac(3);
      full_jacobian(r, in.data(), out.data(), jac.data());
      close("integrand", out[0], x * std::exp(-th * x));
      close("integrand d/dtheta", jac[2], -x * x * std::exp(-th * x));
      expect_eq("integrand d/dx unused", jac[0] + 0.0, 0.0);
      check_fused("integrand", res.program, {in, {0.0, 1.0, -2.0}});
    }
  }
}

// A kernel of an outer program runs an inner callback through its own
// StanLirRunner: the activations share nothing, and the inner reject
// surfaces as the outer forward's error.
struct Inner {
  std::unique_ptr<StanLirRunner> run;
};
Inner* inner_of(const KernelCtx& c) {
  return const_cast<Inner*>(static_cast<const Inner*>(c.udata));
}
void inner_forward(KernelCtx& c) {
  const double in[4] = {0.0, c.in[0].data[0], c.in[0].data[1], c.in[0].data[2]};
  inner_of(c)->run->callback_forward(in, c.out.data);
}
void inner_backward(KernelCtx& c) {
  Inner* n = inner_of(c);
  const double in[4] = {0.0, c.in[0].data[0], c.in[0].data[1], c.in[0].data[2]};
  double f[2], g[4];
  n->run->callback_forward(in, f);
  n->run->callback_backward(c.out_adj_vec.data, g);
  if (c.in_adj[0].data)
    for (int k = 0; k < 3; ++k) c.in_adj[0].data[k] += g[k + 1];
}

void test_nested_runner() {
  FunDef f = oscillator();
  f.body.insert(
      f.body.begin(),
      if_(cmp("Less__", var("theta"), lit_int(0)),
          {internal("FnReject", {lit_str("theta must be nonnegative")})}));
  const FunMap funs{{"osc", &f}};
  std::vector<CallbackArg> args(1);
  args[0].is_param = true;
  args[0].len = 1;
  const LowerResult inner = compile_ode_callback(f, funs, 2, args);
  if (!inner.ok) {
    ++failures;
    std::printf("FAIL nested inner refused: %s\n", inner.why.c_str());
    return;
  }
  auto state = std::make_shared<Inner>();
  state->run = std::make_unique<StanLirRunner>(inner.program, false);
  // outer: p = (y1, y2, theta); target += f[1] + 2 f[2], f = osc(0, y, theta)
  auto m = std::make_shared<Module>();
  Builder b(*m);
  const uint32_t fn = b.begin_function(FunctionRole::LogProb);
  const ValueId p = b.param(Type::vec(3));
  KernelSite site;
  site.forward = inner_forward;
  site.backward = inner_backward;
  site.n_in = 1;
  site.udata = std::shared_ptr<const void>(state, state.get());
  const ValueId fv = b.call_kernel(b.add_site(site), {p}, {Type::vec(2)})[0];
  b.target_add(b.binary(BinaryOp::Mul, fv, b.constant_vec({1.0, 2.0})));
  b.set_results({});
  auto prog = std::make_shared<StanLirProgram>();
  prog->plain_fn = fn;
  prog->ad = build_reverse_ad(*m, fn);
  lower_to_core(*m);
  prog->ins = {LiveIn{"p", 3, true, true}};
  prog->module = m;
  StanLirRunner outer(prog, false);
  const double good[3] = {0.7, -1.3, 2.5};
  double g[3];
  const double lp = outer.forward(good, nullptr);
  outer.reverse(nullptr, 1.0, g);
  close("nested lp", lp, -1.3 + 2 * (-2.5 * 0.7));
  close("nested d/dy1", g[0], -5.0);
  close("nested d/dy2", g[1], 1.0);
  close("nested d/dtheta", g[2], -1.4);
  const double bad[3] = {0.7, -1.3, -1.0};
  expect_true("inner reject propagates",
              throws<std::domain_error>([&] { outer.forward(bad, nullptr); },
                                        "theta must be nonnegative"));
  // Both activations work afterwards.
  close("nested lp after reject", outer.forward(good, nullptr), lp);
  outer.reverse(nullptr, 1.0, g);
  close("nested grad after reject", g[2], -1.4);
  const double in[4] = {0, 1, 2, 3};
  double fo[2];
  state->run->callback_forward(in, fo);
  close("inner alone", fo[1], -3.0);
  check_fused("inner", inner.program, {{0, 1, 2, 3}, {0.5, -1, 0.25, 0}});
  // A rejected forward throws and writes no row; the next call works.
  StanLirRunner fused(inner.program, true);
  std::vector<double> jo(2, 0.0), jj(8, 0.0);
  double* cols[3] = {jj.data(), jj.data() + 1, jj.data() + 3};
  const int64_t stride[3] = {4, 4, 4};
  const double t0 = 0, y[2] = {1, 2}, bad_theta = -1;
  const double* bad_in[3] = {&t0, y, &bad_theta};
  const JacobianIo rejected{bad_in, jo.data(), cols, stride};
  expect_true("fused reject", throws<std::domain_error>(
                                  [&] { fused.callback_jacobian(rejected); },
                                  "theta must be nonnegative"));
  const double* good_in[3] = {&in[0], &in[1], &in[3]};
  fused.callback_jacobian(JacobianIo{good_in, jo.data(), cols, stride});
  close("fused after reject", jj[7], -1.0);
}

void test_callback_parity() {
  // Each body returns [a, b]'; the register program computes the same
  // values, bit for bit.
  const auto y1 = [] { return index(var("y", kVec), {single(lit_int(1))}); };
  const auto y2 = [] { return index(var("y", kVec), {single(lit_int(2))}); };
  const auto pair = [](Expr a, Expr b) {
    return fun("transpose",
               {fun("FnMakeRowVec", {std::move(a), std::move(b)}, kRowVec,
                    Expr::Lib::Internal)},
               kVec);
  };
  struct Body {
    const char* name;
    Expr value;
    // Stan Math's double overloads of the same body.
    std::function<std::vector<double>(double, double, double)> want;
  };
  std::vector<Body> bodies;
  namespace sm = stan::math;
  const auto vec2 = [](double a, double b) {
    Eigen::VectorXd v(2);
    v << a, b;
    return v;
  };
  bodies.push_back({"sum_dot",
                    pair(mul(fun("sum", {var("y", kVec)}), var("theta")),
                         fun("dot_product", {var("y", kVec), var("y", kVec)})),
                    [&](double a, double b, double th) {
                      const Eigen::VectorXd y = vec2(a, b);
                      return std::vector<double>{sm::sum(y) * th,
                                                 sm::dot_product(y, y)};
                    }});
  bodies.push_back(
      {"max_lse",
       pair(fun("max", {var("y", kVec)}), fun("log_sum_exp", {var("y", kVec)})),
       // A log_sum_exp of up to 8 elements is the short form
       // (short_lse.hpp), which every engine computes; at (1.25, -0.375) it
       // is the correctly rounded value, where Stan Math's is 1 ULP off.
       [&](double a, double b, double) {
         const Eigen::VectorXd y = vec2(a, b);
         return std::vector<double>{
             sm::max(y),
             stanli::ir::reduce_row_value(stanli::ir::ReduceOp::LogSumExp, 0, 0,
                                          y.data(), 2)};
       }});
  bodies.push_back({"fma_pow",
                    pair(fun("fma", {y1(), var("theta"), y2()}),
                         fun("pow", {y1(), lit_real(2.5)})),
                    [](double a, double b, double th) {
                      return std::vector<double>{sm::fma(a, th, b),
                                                 sm::pow(a, 2.5)};
                    }});
  bodies.push_back({"lgamma_exp",
                    pair(fun("lgamma", {add(var("theta"), y1())}),
                         fun("exp", {fun("PMinus__", {y2()})})),
                    [](double a, double b, double th) {
                      return std::vector<double>{sm::lgamma(th + a),
                                                 sm::exp(-b)};
                    }});
  bodies.push_back({"mix_log1m",
                    pair(fun("log_mix", {lit_real(0.3), y1(), y2()}),
                         fun("log1m", {fun("inv_logit", {y1()})})),
                    [](double a, double b, double) {
                      // Read theta at run time, as the program does. With a
                      // constant theta the compiler folds log(0.3) and
                      // log1m(0.3) correctly rounded, and the libm that the
                      // program calls can differ in the last bit (Windows).
                      volatile double theta_in = 0.3;
                      const double theta = theta_in;
                      return std::vector<double>{sm::log_mix(theta, a, b),
                                                 sm::log1m(sm::inv_logit(a))};
                    }});
  for (const Body& body : bodies) {
    FunDef f;
    f.name = "rhs";
    f.arg_names = {"t", "y", "theta"};
    f.arg_views = {kReal, kVec, kReal};
    f.arg_data_only = {true, false, false};
    f.results = {kVec};
    f.body = {ret(body.value)};
    const FunMap funs{{"rhs", &f}};
    std::vector<CallbackArg> args(1);
    args[0].is_param = true;
    args[0].len = 1;
    const LowerResult res = compile_ode_callback(f, funs, 2, args);
    if (!res.ok) {
      ++failures;
      std::printf("FAIL parity %s refused: %s\n", body.name, res.why.c_str());
      continue;
    }
    StanLirRunner r(res.program, false);
    for (const double th : {0.75, 2.0}) {
      const std::vector<double> in{0.5, 1.25, -0.375, th};
      std::vector<double> out(2), jac(8);
      full_jacobian(r, in.data(), out.data(), jac.data());
      const std::vector<double> lout = body.want(in[1], in[2], th);
      for (int k = 0; k < 2; ++k)
        expect_eq(
            std::string("parity ") + body.name + "[" + std::to_string(k) + "]",
            out[(size_t)k], lout[(size_t)k]);
      // The forward-only path agrees with the forward of the AD pair.
      std::vector<double> vals(2);
      r.forward_values(in.data(), vals.data());
      for (int k = 0; k < 2; ++k)
        expect_eq(std::string("values ") + body.name, vals[(size_t)k],
                  out[(size_t)k]);
    }
    check_fused(std::string("parity ") + body.name, res.program,
                {{0.5, 1.25, -0.375, 0.75}, {0.5, 1.25, -0.375, 2.0}});
  }
}

// A right-hand side with a data while loop, a loop over the states with a
// branch, an in-place container update and a reduction, as ODE models
// write them (an interpolation table in x_r).
void test_fused_jacobian_loops() {
  const auto at = [](const char* v, Expr i, UnsizedView t = kVec,
                     bool data = false) {
    return index(var(v, t, data), {single(std::move(i))});
  };
  const Expr k = var("k", kInt), i = var("i", kInt);
  FunDef f;
  f.name = "rhs";
  f.arg_names = {"t", "y", "theta", "xr"};
  f.arg_views = {kReal, kVec, kVec, kVec};
  f.arg_data_only = {true, false, false, true};
  f.results = {kVec};
  f.body = {
      decl("i", "SInt"),
      assign("i", lit_int(1)),
      while_(cmp("Less__", at("xr", i, kVec, true), var("t", kReal, true)),
             {assign("i", add(i, lit_int(1), kInt))}),
      decl("d", "SVector", {lit_int(3)}),
      for_("k", lit_int(1), lit_int(3),
           {if_(cmp("Greater__", at("y", k), lit_real(0)),
                {assign("d",
                        mul(mul(at("theta", k), at("y", k)),
                            at("xr", i, kVec, true)),
                        {single(k)})},
                {assign("d",
                        mul(fun("PMinus__", {at("theta", k)}),
                            fun("exp", {at("y", k)})),
                        {single(k)})})}),
      assign("d",
             add(at("d", lit_int(1)),
                 mul(fun("sum", {var("y", kVec)}), at("theta", lit_int(2)))),
             {single(lit_int(1))}),
      ret(var("d", kVec))};
  const FunMap funs{{"rhs", &f}};
  std::vector<CallbackArg> args(2);
  args[0].is_param = true;
  args[0].len = 3;
  args[1].len = 4;
  const LowerResult res = compile_ode_callback(f, funs, 3, args);
  if (!res.ok) {
    ++failures;
    std::printf("FAIL loops callback refused: %s\n", res.why.c_str());
    return;
  }
  // t, y[3], theta[3], xr[4]
  check_fused("loops", res.program,
              {{0.2, 0.5, -1.0, 2.0, 1.5, 0.25, -0.75, 0.1, 0.4, 0.9, 5.0},
               {1.0, -0.5, 1.0, 0.0, 0.5, 2.0, 3.0, 0.1, 0.4, 0.9, 5.0},
               {4.0, 1e-3, -1e-3, 7.0, 1.0, 1.0, 1.0, 0.1, 0.4, 0.9, 5.0}});
}

// A single-sweep pair pops its tape: one result element works, a second
// one has no forward left, as before.
void test_fused_jacobian_single_sweep() {
  for (int n_out : {1, 2}) {
    auto m = std::make_shared<Module>();
    Builder b(*m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId x = b.param(Type::vec(2));
    const ValueId x0 = b.extract(x, {b.constant_i32(0)});
    const ValueId x1 = b.extract(x, {b.constant_i32(1)});
    std::vector<ValueId> results{b.binary(BinaryOp::Mul, x0, x1)};
    if (n_out == 2) results.push_back(b.unary(UnaryOp::Exp, x0));
    b.set_results(results);
    auto p = make_program(m, fn, true, false);
    p->ins = {LiveIn{"x", 2, true, true}};
    InterpRunner r(*m, p->ad, p->plain_fn);
    std::vector<double> out((size_t)n_out), jac((size_t)(2 * n_out));
    double* cols[1] = {jac.data()};
    const int64_t stride[1] = {2};
    const double x_in[2] = {1.5, -2.0};
    const double* in[1] = {x_in};
    const JacobianIo io{in, out.data(), cols, stride};
    const std::string tag = "single sweep " + std::to_string(n_out);
    if (n_out == 1) {
      r.callback_jacobian(io);
      expect_eq(tag + " value", out[0], -3.0);
      expect_eq(tag + " d/dx0", jac[0], -2.0);
      expect_eq(tag + " d/dx1", jac[1], 1.5);
    } else {
      expect_true(tag + " refuses the second row",
                  throws<std::logic_error>(
                      [&] { r.callback_jacobian(io); },
                      "a reverse sweep needs a successful forward first"));
    }
  }
}

// A program that calls the OP_DOT kernel once on 3-vectors, bound the way
// compile_model binds a kernel call. With `same_input` the program has one
// input v and computes dot(v, v); otherwise it has inputs a and b and
// computes dot(a, b). `mask` selects the kernel inputs that get an adjoint.
std::shared_ptr<StanLirProgram> dot_program(bool same_input, uint8_t mask) {
  stanli::ensure_kernels_registered();
  auto m = std::make_shared<Module>();
  Builder b(*m);
  const uint32_t fn = b.begin_function(FunctionRole::LogProb);
  const ValueId x = b.param(Type::vec(3), true, true);
  const ValueId y = same_input ? x : b.param(Type::vec(3), true, true);
  KernelSite site;
  if (!bind_kernel_site(OP_DOT, 0, {3, 3}, 1, {}, nullptr, &site))
    throw std::logic_error("no OP_DOT kernel");
  site.adjoint_mask = mask;
  const std::vector<ValueId> d =
      b.call_kernel(b.add_site(std::move(site)), {x, y}, {Type::scalar()});
  b.set_results({d[0]});
  auto p = make_program(m, fn, true, false);
  p->kind = ProgramKind::Function;
  p->ins = {LiveIn{"a", 3, true, true}};
  if (!same_input) p->ins.push_back(LiveIn{"b", 3, true, true});
  p->outs = {LiveOut{"d", 1, false}};
  p->has_target = false;
  return p;
}

void test_direct_and_mask() {
  // The oscillator and fmax qualify as exact direct callbacks; lgamma does not.
  {
    const FunDef f = oscillator();
    const FunMap funs{{"osc", &f}};
    std::vector<CallbackArg> args(1);
    args[0].is_param = true;
    args[0].len = 1;
    const LowerResult res = compile_ode_callback(f, funs, 2, args);
    std::string why;
    expect_true("oscillator is exact",
                res.ok && exact_direct_callback(*res.program, &why));
    FunDef g = oscillator();
    g.body = {
        ret(fun("transpose",
                {fun("FnMakeRowVec",
                     {fun("fmax", {index(var("y", kVec), {single(lit_int(1))}),
                                   var("theta")}),
                      index(var("y", kVec), {single(lit_int(2))})},
                     kRowVec, Expr::Lib::Internal)},
                kVec))};
    const FunMap gfuns{{"osc", &g}};
    const LowerResult rg = compile_ode_callback(g, gfuns, 2, args);
    expect_true("fmax lowers", rg.ok);
    if (rg.ok) {
      expect_true("fmax is exact", exact_direct_callback(*rg.program, &why));
    }
    FunDef h = oscillator();
    h.body = {ret(
        fun("transpose",
            {fun("FnMakeRowVec",
                 {fun("lgamma", {index(var("y", kVec), {single(lit_int(1))})}),
                  index(var("y", kVec), {single(lit_int(2))})},
                 kRowVec, Expr::Lib::Internal)},
            kVec))};
    const FunMap hfuns{{"osc", &h}};
    const LowerResult rh = compile_ode_callback(h, hfuns, 2, args);
    expect_true("lgamma lowers", rh.ok);
    if (rh.ok) {
      expect_true("lgamma is not exact",
                  !exact_direct_callback(*rh.program, &why));
      expect_true("the reason is named", !why.empty());
    }
  }
  // d = dot(a, b) with the second input's adjoint masked off.
  {
    const auto prog = dot_program(false, 0x1);
    StanLirRunner r(prog, false);
    const double in[6] = {1, 2, 3, 4, 5, 6};
    double d = 0, g[6];
    const double seed = 1;
    r.forward(in, &d);
    r.reverse(&seed, 0.0, g);
    close("masked dot", d, 32);
    for (int k = 0; k < 3; ++k) close("masked grad a", g[k], in[3 + k]);
    for (int k = 3; k < 6; ++k) expect_eq("masked grad b", g[k] + 0.0, 0.0);
  }
}

// --- the runner seam

// A gradient compiles the AD pair alone: the values-only function compiles
// at its own first run, so a sampler that never calls it never pays for it.
// Both give the interpreter's bits.
void test_values_compile_lazily() {
  if (!jit_available()) return;
  test_setenv("STANLI_JIT_FORCE", "1");
  test_setenv("STANLI_JIT_STATS", "1");
  std::vector<std::string> compiles;
  set_diagnostic_sink([&](const char* text, std::size_t len) {
    const std::string line(text, len);
    if (line.find(" compiled ops=") != std::string::npos)
      compiles.push_back(line);
  });
  const auto prog = dot_program(true, 0x1);
  const auto plain = dot_program(true, 0x1);
  StanLirRunner jit(prog, true), interp(plain, false);
  const double in[3] = {0.5, -1.25, 2.0};
  const double seed = 1;
  double d_jit = 0, d_interp = 0, g_jit[3], g_interp[3];
  jit.forward(in, &d_jit);
  jit.reverse(&seed, 0.0, g_jit);
  interp.forward(in, &d_interp);
  interp.reverse(&seed, 0.0, g_interp);
  expect_eq("the gradient compiles once", (double)compiles.size(), 1.0);
  expect_true("the gradient runs generated code",
              jit.engine() == Engine::Native);
  expect_true("gradient same bits",
              d_jit == d_interp && g_jit[0] == g_interp[0] &&
                  g_jit[1] == g_interp[1] && g_jit[2] == g_interp[2]);
  double v_jit = 0, v_interp = 0;
  jit.forward_values(in, &v_jit);
  interp.forward_values(in, &v_interp);
  expect_eq("the values function compiles at its first run",
            (double)compiles.size(), 2.0);
  expect_true("values same bits", v_jit == v_interp);
  jit.forward_values(in, &v_jit);
  jit.forward(in, &d_jit);
  expect_eq("each compiles once", (double)compiles.size(), 2.0);
  // A solver calls a callback's values and its Jacobian alike: one compile.
  {
    compiles.clear();
    const FunDef f = oscillator();
    const FunMap funs{{"osc", &f}};
    std::vector<CallbackArg> args(1);
    args[0].is_param = true;
    args[0].len = 1;
    const LowerResult cb = compile_ode_callback(f, funs, 2, args);
    expect_true("oscillator lowers", cb.ok);
    if (cb.ok) {
      StanLirRunner r(cb.program, true);
      const double in[4] = {0.25, -0.5, 1.5, 2.0};
      double out[2], jac[8];
      r.forward_values(in, out);
      full_jacobian(r, in, out, jac);
      expect_eq("a callback compiles one group", (double)compiles.size(), 1.0);
    }
  }
  test_unsetenv("STANLI_JIT_FORCE");
  // Under the default policy, a program with enough work per run compiles
  // its main group at the first gradient. Its values group compiles at the
  // program's JitPolicy::min_runs-th values run: chains that each evaluate
  // log_prob<double> once never compile it, while a caller of log_density
  // or of a standalone function interprets min_runs - 1 evaluations once.
  // Inline, so that the run count alone decides (test_stanlir_background_jit
  // covers the worker).
  set_jit_compile_default(JitCompile::Inline);
  compiles.clear();
  const auto heavy_program = [](bool gradient) {
    auto m = std::make_shared<Module>();
    Builder b(*m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    ValueId y = b.param(Type::scalar());
    const ValueId c = b.constant(0.999);
    for (int k = 0; k < 2 * (int)kJitEagerWork; ++k)
      y = b.binary(BinaryOp::Mul, y, c);
    b.target_add(y);
    b.set_results({});
    auto p = make_program(m, fn, gradient, false);
    p->ins = {LiveIn{"x", 1, true, true}};
    return p;
  };
  const double x = 1.5;
  double gx = 0;
  const auto values_compiles = [&](const std::function<void()>& run) {
    compiles.clear();
    run();
    return (double)compiles.size();
  };
  const uint32_t min_runs = JitPolicy{}.min_runs;
  // A log_density caller: one runner, called again and again.
  {
    auto p = heavy_program(true);
    StanLirRunner h(p, true);
    expect_eq("a heavy gradient compiles at once",
              values_compiles([&] { h.gradient(nullptr, &x, nullptr, &gx); }),
              1.0);
    expect_eq("values runs before min_runs interpret", values_compiles([&] {
                for (uint32_t k = 1; k < min_runs; ++k)
                  h.forward_values(&x, nullptr);
              }),
              0.0);
    expect_eq("the min_runs-th values run compiles",
              values_compiles([&] { h.forward_values(&x, nullptr); }), 1.0);
  }
  // Compiled values code alone leaves the gradient interpreted, which
  // gradient_engine() tells apart from engine().
  {
    auto p = heavy_program(true);
    StanLirRunner v(p, true);
    for (uint32_t k = 0; k < min_runs; ++k) v.forward_values(&x, nullptr);
    expect_true("values code alone: engine() is Native",
                v.engine() == Engine::Native);
    expect_true("values code alone: the gradient interprets",
                v.gradient_engine() == Engine::Interp);
    v.gradient(nullptr, &x, nullptr, &gx);
    expect_true("after a gradient: the gradient runs the code",
                v.gradient_engine() == Engine::Native);
  }
  // Four chains that each evaluate the values once.
  {
    auto p = heavy_program(true);
    StanLirRunner c1(p, true), c2(p, true), c3(p, true), c4(p, true);
    expect_eq("four chains' values runs compile nothing", values_compiles([&] {
                for (StanLirRunner* c : {&c1, &c2, &c3, &c4})
                  c->forward_values(&x, nullptr);
              }),
              0.0);
  }
  // Runners made for one call each (standalone function calls).
  {
    auto p = heavy_program(true);
    expect_eq("single-call runners before min_runs interpret",
              values_compiles([&] {
                for (uint32_t k = 1; k < min_runs; ++k)
                  StanLirRunner(p, true).forward_values(&x, nullptr);
              }),
              0.0);
    expect_eq("the min_runs-th single-call runner compiles",
              values_compiles(
                  [&] { StanLirRunner(p, true).forward_values(&x, nullptr); }),
              1.0);
  }
  // A program without a gradient runs its plain function alone, and
  // compiles it as before: at the first run when the work is heavy.
  compiles.clear();
  StanLirRunner v(heavy_program(false), true);
  v.forward_values(&x, nullptr);
  expect_eq("a heavy values-only program compiles at once",
            (double)compiles.size(), 1.0);
  set_jit_compile_default(JitCompile::Background);
  set_diagnostic_sink(nullptr);
  test_unsetenv("STANLI_JIT_STATS");
}

void test_reentrant_runners() {
  // Two activations of one program interleave without sharing a frame, and
  // an exception in one leaves the other's tape intact.
  Stmt s = block({if_(cmp("Less__", var("x"), lit_int(0)),
                      {internal("FnReject", {lit_str("negative")})}),
                  assign("y", mul(var("x"), fun("exp", {var("x")})))});
  Island is = lower(s, {{"x", scalar_in()}, {"y", scalar_in()}},
                    {{"x", {0}}, {"y", {0}}}, {"y"});
  if (!lowered("reentrant", is)) return;
  StanLirRunner a(is.res.program, false), b(is.res.program, false);
  StanLirRunner wa(is.wa_res.program, false), wb(is.wa_res.program, false);
  const std::vector<double> xa{0.5, 0.0, 1.0}, xb{1.5, 0.0, 1.0};
  const std::vector<double> bad{-1.0, 0.0, 1.0}, xc{2.0, 0.0, 1.0};
  std::vector<double> oa((size_t)is.res.program->n_outputs()),
      ob((size_t)is.res.program->n_outputs()), ga(xa.size()), gb(xb.size());
  double ya = 0, yb = 0, ybad = 0, yc = 0;
  a.forward(xa.data(), oa.data());
  wa.forward_values(xa.data(), &ya);
  b.forward(xb.data(), ob.data());
  wb.forward_values(xb.data(), &yb);
  StanLirRunner c(is.res.program, false);
  std::vector<double> oc((size_t)is.res.program->n_outputs()), gc(xc.size());
  expect_true("nested activation throws",
              throws<std::domain_error>(
                  [&] { c.forward(bad.data(), oc.data()); }, "negative"));
  b.reverse(nullptr, 1.0, gb.data());
  a.reverse(nullptr, 1.0, ga.data());
  close("runner a value", ya, 0.5 * std::exp(0.5));
  close("runner b value", yb, 1.5 * std::exp(1.5));
  close("runner a grad", ga[0], (1 + 0.5) * std::exp(0.5));
  close("runner b grad", gb[0], (1 + 1.5) * std::exp(1.5));
  // The runner that threw runs again normally.
  c.forward(xc.data(), oc.data());
  c.reverse(nullptr, 1.0, gc.data());
  (void)ybad;
  (void)yc;
  close("runner c after throw", gc[0], 3 * std::exp(2.0));
}

void test_kernel_call() {
  // d = dot(v, v) through one bound kernel call; d is the program's output.
  const auto prog = dot_program(true, 0x3);
  StanLirRunner r(prog, false);
  const double v[3] = {1, 2, 3};
  double d = 0, g[3];
  const double seed = 1;
  r.forward(v, &d);
  r.reverse(&seed, 0.0, g);
  close("kernel call value", d, 14);
  for (int k = 0; k < 3; ++k) close("kernel call grad", g[k], 2 * v[k]);
}

// Runs `is` on the interpreter and then, forced, on the JIT: both must give
// the same bits or throw the same exception.
void same_on_engines(const std::string& what, const Island& is) {
  struct Eval {
    std::vector<double> out, grad;
    std::string error;
  };
  const auto eval = [&](bool native) {
    Eval e;
    const std::vector<double> in = is.inputs();
    // A program keeps the JIT slot (and policy) of its first native runner,
    // so each engine runs its own copy.
    Island copy = is;
    auto program = std::make_shared<StanLirProgram>(*is.res.program);
    program->native_code = nullptr;
    copy.res.program = program;
    if (copy.wa_res.program) {
      auto wa_program = std::make_shared<StanLirProgram>(*is.wa_res.program);
      wa_program->native_code = nullptr;
      copy.wa_res.program = wa_program;
    }
    try {
      const std::vector<double> seed((size_t)copy.seed_len, 0.75);
      Engine eng = Engine::Interp;
      const Run r = run(copy, in, seed, native, &eng);
      e.out = r.out;
      e.grad = r.grad;
      if (native)
        expect_true(what + " runs generated code", eng == Engine::Native);
    } catch (const std::exception& x) {
      e.error = x.what();
    }
    return e;
  };
  const auto bits = [](double a, double b) {
    return std::memcmp(&a, &b, sizeof a) == 0;
  };
  const Eval want = eval(false);
  if (!jit_available()) return;
  const char* force = std::getenv("STANLI_JIT_FORCE");
  const std::string saved_force = force ? force : "";
  test_setenv("STANLI_JIT_FORCE", "1");
  {
    const std::string who = what + " jit";
    const Eval got = eval(true);
    expect_true(
        who + " same error: '" + want.error + "' vs '" + got.error + "'",
        want.error == got.error);
    bool same = want.out.size() == got.out.size() &&
                want.grad.size() == got.grad.size();
    for (size_t k = 0; same && k < want.out.size(); ++k)
      same = bits(want.out[k], got.out[k]);
    for (size_t k = 0; same && k < want.grad.size(); ++k)
      same = bits(want.grad[k], got.grad[k]);
    expect_true(who + " same bits", same);
  }
  if (force)
    test_setenv("STANLI_JIT_FORCE", saved_force.c_str());
  else
    test_unsetenv("STANLI_JIT_FORCE");
}

// prod(v[k:j]) and log_sum_exp(v[k:4]) with a runtime k: one kernel call over
// the range (ranged 3-input call), no masked full-length copy.
//   for (j in 1:4) p = p + prod(v[k:j]);   l = log_sum_exp(v[k:4])
// A range with j < k is empty: prod 1. k = 0 fails Stan's min check.
void test_runtime_range_kernels() {
  auto range = [](Expr lo, Expr hi) {
    Expr ix;
    ix.kind = Expr::IndexBetween;
    ix.args = {std::move(lo), std::move(hi)};
    return ix;
  };
  Stmt s = block(
      {assign("p", lit_real(0)),
       for_("j", lit_int(1), lit_int(4),
            {assign("p", add(var("p"),
                             fun("prod",
                                 {index(var("v", kVec),
                                        {range(var("k", kInt), var("j", kInt))},
                                        kVec)})))}),
       assign("l", fun("log_sum_exp",
                       {index(var("v", kVec),
                              {range(var("k", kInt), lit_int(4))}, kVec)}))});
  std::map<std::string, OuterValue> ext{{"v", vector_in(4)},
                                        {"k", int_in()},
                                        {"p", scalar_in()},
                                        {"l", scalar_in()}};
  std::map<std::string, std::vector<double>> vals{
      {"v", {0.5, 2.0, -1.5, 3.0}}, {"k", {2}}, {"p", {0}}, {"l", {0}}};
  Island is = lower(s, ext, vals, {"p", "l"});
  if (!lowered("runtime_range_kernels", is)) return;
  const Module& m = *is.res.program->module;
  int ranged_prod = 0, ranged_lse = 0;
  for (const KernelSite& site : m.sites)
    if (site.n_in == 3 &&
        (site.opcode == OP_PROD_VEC || site.opcode == OP_LOG_SUM_EXP)) {
      ranged_prod += site.opcode == OP_PROD_VEC;
      ranged_lse += site.opcode == OP_LOG_SUM_EXP;
      expect_true("ranged site reads its bounds",
                  (site.primal_read_mask & 0x6u) == 0x6u);
    }
  // The j loop stays rolled in lower_mir_model: one ranged prod site.
  expect_eq("ranged prod sites", ranged_prod, 1);
  expect_eq("ranged log_sum_exp sites", ranged_lse, 1);
  int selects = 0;
  for (uint32_t oi = 0; oi < m.num_ops(); ++oi)
    selects += m.op(OpId{oi}).kind == OpKind::Select;
  expect_true("no masked copy of the vector", selects == 0);
  const Run r = run(is, is.inputs(), {1.0, 1.0});
  // j = 1: empty (1); j = 2: 2; j = 3: 2 * -1.5; j = 4: 2 * -1.5 * 3.
  close("ranged prod", r.out[0], 1 + 2 - 3 - 9);
  close("ranged log_sum_exp", r.out[1],
        std::log(std::exp(2.0) + std::exp(-1.5) + std::exp(3.0)));
  check_fd("runtime_range_kernels", is, is.inputs(), {1.0, 1.0});
  Island bad = is;
  bad.values["k"] = {0};
  expect_true("range min out of range",
              throws<std::out_of_range>(
                  [&] { run(bad, bad.inputs(), {1.0, 1.0}); }, "min"));
  Island empty = is;
  empty.values["k"] = {5};
  const Run e = run(empty, empty.inputs(), {1.0, 1.0});
  close("all prods empty", e.out[0], 4.0);
  expect_true("empty log_sum_exp is -inf",
              std::isinf(e.out[1]) && e.out[1] < 0);
  // Generated code narrows the views inline; a bad range raises the
  // interpreter's error, and an empty one calls the kernel with none.
  same_on_engines("ranged kernels k=2", is);
  same_on_engines("ranged kernels k=0", bad);
  same_on_engines("ranged kernels empty", empty);
  Island last = is;
  last.values["k"] = {4};
  same_on_engines("ranged kernels k=4", last);
}

// A search loop over data with an int counter, as an interpolation callback
// writes it, then a quotient of two parameters:
//   i = 1; while (t >= xt[i + 1]) i = i + 1;  r = a / t + t * xt[i]
// The C++ JIT carries i as an int through the loop header, the index check
// keeps its int, and the quotient's pullback is inline. t = 7.5 runs off
// the end of xt, so xt[9] raises the index error.
void test_int_loop_search() {
  Stmt s =
      block({assign("i", lit_int(1)),
             while_(cmp("Geq__", var("t"),
                        index(var("xt", kVec, true),
                              {single(add(var("i", kInt), lit_int(1), kInt))})),
                    {assign("i", add(var("i", kInt), lit_int(1), kInt))}),
             assign("r", add(fun("Divide__", {var("a"), var("t")}),
                             mul(var("t"), index(var("xt", kVec, true),
                                                 {single(var("i", kInt))}))))});
  OuterValue xt = vector_in(8);
  xt.active = false;
  xt.static_var = false;
  for (const double t : {0.5, 1.0, 3.5, 6.99, 7.5, -0.0}) {
    Island is = lower(s,
                      {{"t", scalar_in()},
                       {"a", scalar_in()},
                       {"xt", xt},
                       {"i", int_in()},
                       {"r", scalar_in()}},
                      {{"t", {t}},
                       {"i", {1}},
                       {"a", {1.25}},
                       {"xt", {0, 1, 2, 3, 4, 5, 6, 7}},
                       {"r", {0}}},
                      {"r"});
    if (!lowered("int loop search", is)) return;
    same_on_engines("int loop search t=" + std::to_string(t), is);
  }
}

// Stan Math's log1p and log1m, inline: NaN comes back as is (log1m: negated),
// x = -1 (log1m: 1) gives -inf, and past it each throws with the
// interpreter's message.
//   r = log1p(t) + log1m(a)
void test_checked_log1p_log1m() {
  Stmt s = block(
      {assign("r", add(fun("log1p", {var("t")}), fun("log1m", {var("a")})))});
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const std::vector<std::pair<double, double>> cases = {
      {0.5, 0.25}, {-1.0, 1.0}, {-1.5, 0.0},  {0.0, 1.5},
      {nan, 0.5},  {0.5, nan},  {-0.0, -0.0}, {1e300, -1e300}};
  for (const auto& [t, a] : cases) {
    Island is =
        lower(s, {{"t", scalar_in()}, {"a", scalar_in()}, {"r", scalar_in()}},
              {{"t", {t}}, {"a", {a}}, {"r", {0}}}, {"r"});
    if (!lowered("checked log1p log1m", is)) return;
    same_on_engines(
        "log1p(" + std::to_string(t) + ") + log1m(" + std::to_string(a) + ")",
        is);
  }
}

// dot_product of ranges with runtime bounds: one OP_DOT over both ranges in
// place (ranged 6-input OP_DOT), so a convolution's loop
// stays rolled:
//   for (s in 1:5)
//     p = p + s * dot_product(x[max(1, s - 2):s], y[max(1, 4 - s):3])
// Then r = dot_product(x[a:b], y[c:e]) with bounds as inputs: valid, empty,
// mismatched and out-of-range bounds, for each activity of x and y, and
// r = dot_product(x[a:b], w) of a range and a whole vector. Every case runs
// on both engines with the same bits and the same exception.
void test_runtime_range_dot() {
  auto range = [](Expr lo, Expr hi) {
    Expr ix;
    ix.kind = Expr::IndexBetween;
    ix.args = {std::move(lo), std::move(hi)};
    return ix;
  };
  auto vec = [](int64_t n, bool active) {
    OuterValue ov = vector_in(n);
    ov.active = active;
    ov.static_var = active;
    return ov;
  };
  auto rolled = [](const Stmt& s, std::map<std::string, OuterValue> ext,
                   std::map<std::string, std::vector<double>> values,
                   std::vector<std::string> outs) {
    ModelPasses passes;
    passes.enabled = false;
    return lower_model_body({s}, ext, values, outs, nullptr, passes);
  };
  auto ranged_dots = [](const Module& m) {
    int n = 0;
    for (const KernelSite& site : m.sites)
      if (site.opcode == OP_DOT && site.n_in == 6) {
        ++n;
        expect_true("ranged dot reads its bounds",
                    (site.primal_read_mask & 0x3Cu) == 0x3Cu);
      }
    for (uint32_t oi = 0; oi < m.num_ops(); ++oi) {
      const Op op = m.op(OpId{oi});
      if (op.kind != OpKind::CallKernel) continue;
      if (op.aux >= m.sites.size()) continue;
      const KernelSite& site = m.sites[op.aux];
      const KernelCall call = (KernelCall)op.sub;
      const bool bwd =
          call == KernelCall::BackwardPop || call == KernelCall::BackwardRead;
      if (bwd && site.opcode == OP_DOT && site.n_in == 6)
        expect_true("ranged dot backward never carries kAdjOverwrite",
                    (op.flags & kAdjOverwrite) == 0);
    }
    return n;
  };
  const auto bits = [](double a, double b) {
    return std::memcmp(&a, &b, sizeof a) == 0;
  };
  struct Eval {
    std::vector<double> out, grad;
    std::string error;
  };
  const char* force = std::getenv("STANLI_JIT_FORCE");
  const std::string saved = force ? force : "";
  // Runs `is` on the interpreter and then on generated code, which must
  // agree to the bit (or throw the same exception); returns the
  // interpreter's run.
  const auto both = [&](const std::string& what, const Island& is) {
    Eval by_engine[2];
    for (int native = 0; native < 2; ++native) {
      if (native && !jit_available()) return by_engine[0];
      if (native) test_setenv("STANLI_JIT_FORCE", "1");
      Eval& e = by_engine[native];
      const std::vector<double> in = is.inputs();
      try {
        const std::vector<double> seed((size_t)is.seed_len, 0.75);
        Engine eng = Engine::Interp;
        const Run r = run(is, in, seed, native != 0, &eng);
        e.out = r.out;
        e.grad = r.grad;
        if (native)
          expect_true(what + " runs generated code", eng == Engine::Native);
      } catch (const std::out_of_range& x) {
        e.error = std::string("out_of_range: ") + x.what();
      } catch (const std::invalid_argument& x) {
        e.error = std::string("invalid_argument: ") + x.what();
      } catch (const std::exception& x) {
        e.error = std::string("other: ") + x.what();
      }
      if (force)
        test_setenv("STANLI_JIT_FORCE", saved.c_str());
      else
        test_unsetenv("STANLI_JIT_FORCE");
    }
    const Eval &a = by_engine[0], &b = by_engine[1];
    expect_true(what + " same error on both engines: '" + a.error + "' vs '" +
                    b.error + "'",
                a.error == b.error);
    bool same = a.out.size() == b.out.size() && a.grad.size() == b.grad.size();
    for (size_t k = 0; same && k < a.out.size(); ++k)
      same = bits(a.out[k], b.out[k]);
    for (size_t k = 0; same && k < a.grad.size(); ++k)
      same = bits(a.grad[k], b.grad[k]);
    expect_true(what + " same bits on both engines", same);
    return by_engine[0];
  };

  const std::vector<double> x = {0.5, -1.2, 2.0, 0.7, 1.5};
  const std::vector<double> y = {0.3, -0.4, 1.1, 0.9};
  // The rolled convolution over 5 trips, and over nt = 300 trips that only
  // the data knows, whose backward then folds its adjoints (kCompensated).
  // `aliased` takes both ranges of x:
  //   p = p + s * dot_product(x[max(1, s - 2):s], x[max(1, s - 2) + 1:s + 1])
  struct Conv {
    int trips;
    bool aliased, runtime_trips;
  };
  for (const Conv& cv : {Conv{5, false, false}, Conv{300, false, true},
                         Conv{6, true, false}, Conv{300, true, true}}) {
    const Expr s = var("s", kInt);
    const Expr lo_x = fun("max", {lit_int(1), sub(s, lit_int(2), kInt)}, kInt);
    const Expr lo_y = fun("max", {lit_int(1), sub(lit_int(4), s, kInt)}, kInt);
    const Expr second =
        cv.aliased ? index(var("x", kVec),
                           {range(add(lo_x, lit_int(1), kInt),
                                  add(s, lit_int(1), kInt))},
                           kVec)
                   : index(var("y", kVec), {range(lo_y, lit_int(3))}, kVec);
    const Stmt conv =
        block({assign("p", lit_real(0)),
               for_("s", lit_int(1),
                    cv.runtime_trips ? var("nt", kInt) : lit_int(cv.trips),
                    {assign("p", add(var("p"),
                                     mul(s, fun("dot_product",
                                                {index(var("x", kVec),
                                                       {range(lo_x, s)}, kVec),
                                                 second})),
                                     kReal))})});
    const int nx = cv.trips + (cv.aliased ? 1 : 0);
    std::vector<double> xs((size_t)nx);
    for (int k = 0; k < nx; ++k)
      xs[(size_t)k] = std::sin(0.7 * k + 0.3) * (1.0 + 0.01 * k);
    for (int y_active = 0; y_active < 2; ++y_active) {
      if (cv.aliased && !y_active) continue;
      const std::string what = "rolled convolution of " +
                               std::to_string(cv.trips) +
                               (cv.aliased ? ", aliased"
                                : y_active ? ""
                                           : ", y data");
      Island is = rolled(
          conv,
          {{"x", vec(nx, true)},
           {"y", vec(4, y_active != 0)},
           {"nt", int_in()},
           {"p", scalar_in()}},
          {{"x", xs}, {"y", y}, {"nt", {(double)cv.trips}}, {"p", {0}}}, {"p"});
      if (!lowered(what, is)) continue;
      const Module& m = *is.res.program->module;
      expect_eq(what + ": one ranged dot", ranged_dots(m), 1);
      expect_true(what + ": the loop stays rolled",
                  count_ops(m, OpKind::For) >= 1);
      int slice_gathers = 0;
      for (uint32_t oi = 0; oi < m.num_ops(); ++oi) {
        const ir::Op op = m.op(OpId{oi});
        if (op.kind == OpKind::Gather && !(op.law & ir::kGatherRun))
          ++slice_gathers;
      }
      expect_eq(what + ": no slice copies", slice_gathers, 0);
      bool folded = false;
      for (uint32_t oi = 0; oi < m.num_ops(); ++oi) {
        const ir::Op op = m.op(OpId{oi});
        folded |= op.kind == OpKind::CallKernel &&
                  ir::is_backward_kernel_call(op.sub) &&
                  m.sites[op.aux].opcode == OP_DOT &&
                  (op.flags & ir::kCompensated) != 0;
      }
      expect_eq(what + ": the backward folds", folded, cv.runtime_trips);
      // The value and Σ s * the other side's element, per element.
      double want = 0;
      std::vector<double> dx((size_t)nx, 0.0), dy(4, 0.0);
      for (int si = 1; si <= cv.trips; ++si) {
        const int lx = std::max(1, si - 2);
        const int ly = cv.aliased ? lx + 1 : std::max(1, 4 - si);
        const std::vector<double>& other = cv.aliased ? xs : y;
        std::vector<double>& d_other = cv.aliased ? dx : dy;
        double d = 0;
        for (int k = 0; k <= si - lx; ++k) {
          const size_t i = (size_t)(lx - 1 + k), j = (size_t)(ly - 1 + k);
          d += xs[i] * other[j];
          dx[i] += si * other[j];
          d_other[j] += si * xs[i];
        }
        want += si * d;
      }
      const Eval e = both(what, is);
      expect_true(what + " runs: " + e.error, e.error.empty());
      if (!e.error.empty()) continue;
      close(what + " value", e.out[0], want, 1e-11);
      for (const auto& [name, sp] : is.param_spans) {
        const std::vector<double>* d = name == "x"   ? &dx
                                       : name == "y" ? &dy
                                                     : nullptr;
        for (int64_t k = 0; d && k < sp.second; ++k)
          close(what + " d" + name + "[" + std::to_string(k) + "]",
                e.grad[(size_t)(sp.first + k)],
                is.param_active[(size_t)(sp.first + k)] ? 0.75 * (*d)[(size_t)k]
                                                        : 0.0,
                1e-12);
      }
    }
  }

  // One dot with its bounds as inputs.
  const Stmt one = assign(
      "r",
      fun("dot_product",
          {index(var("x", kVec), {range(var("a", kInt), var("b", kInt))}, kVec),
           index(var("y", kVec), {range(var("c", kInt), var("e", kInt))},
                 kVec)}));
  struct Case {
    const char* name;
    double a, b, c, e;
    const char* error;  // nullptr: runs
  };
  const Case cases[] = {
      {"valid", 2, 4, 1, 3, nullptr},
      {"whole", 1, 4, 1, 4, nullptr},
      {"one element", 5, 5, 4, 4, nullptr},
      {"both empty", 3, 2, 2, 1, nullptr},
      // An empty range checks neither bound.
      {"empty out of range", 9, 3, 0, -5, nullptr},
      {"mismatch", 2, 4, 1, 2,
       "invalid_argument: dot_product: size of v1 (3) and size of v2 (2) "
       "must match in size"},
      {"empty against one", 3, 2, 1, 1,
       "invalid_argument: dot_product: size of v1 (0) and size of v2 (1) "
       "must match in size"},
      {"x min", 0, 2, 1, 3, "out_of_range"},
      {"x max", 4, 6, 1, 3, "out_of_range"},
      {"y max", 1, 3, 2, 5, "out_of_range"},
      // x's range is checked before the sizes are compared.
      {"x min before mismatch", 0, 2, 1, 1, "out_of_range"},
      {"y before mismatch", 1, 1, 3, 5, "out_of_range"},
  };
  for (int act = 0; act < 4; ++act) {
    const bool xa = act & 1, ya = act & 2;
    const std::string tag = std::string(" (x ") + (xa ? "var" : "data") +
                            ", y " + (ya ? "var" : "data") + ")";
    Island is = lower(one,
                      {{"x", vec(5, xa)},
                       {"y", vec(4, ya)},
                       {"a", int_in()},
                       {"b", int_in()},
                       {"c", int_in()},
                       {"e", int_in()},
                       {"r", scalar_in(xa || ya)}},
                      {{"x", x}, {"y", y}, {"r", {0}}}, {"r"});
    if (!lowered("ranged dot" + tag, is)) continue;
    expect_eq("ranged dot" + tag + ": one ranged dot",
              ranged_dots(*is.res.program->module), 1);
    for (const Case& c : cases) {
      const std::string what = std::string("ranged dot ") + c.name + tag;
      Island at = is;
      at.values["a"] = {c.a};
      at.values["b"] = {c.b};
      at.values["c"] = {c.c};
      at.values["e"] = {c.e};
      const Eval e = both(what, at);
      if (c.error) {
        expect_true(what + " throws '" + c.error + "', got '" + e.error + "'",
                    e.error.rfind(c.error, 0) == 0);
        continue;
      }
      expect_true(what + " runs: " + e.error, e.error.empty());
      if (!e.error.empty()) continue;
      double want = 0;
      for (int k = 0; k <= (int)c.b - (int)c.a; ++k)
        want += x[(size_t)(c.a - 1 + k)] * y[(size_t)(c.c - 1 + k)];
      close(what + " value", e.out[0], want);
      if (xa || ya) check_fd(what, at, at.inputs(), {0.75});
    }
  }

  // A range against a whole vector, in either order.
  for (int whole_first = 0; whole_first < 2; ++whole_first) {
    const Expr ranged =
        index(var("x", kVec), {range(var("a", kInt), var("b", kInt))}, kVec);
    const Stmt mixed = assign(
        "r", fun("dot_product",
                 whole_first ? std::vector<Expr>{var("w", kVec), ranged}
                             : std::vector<Expr>{ranged, var("w", kVec)}));
    const std::string tag = whole_first ? " (whole first)" : "";
    Island is = lower(mixed,
                      {{"x", vec(5, true)},
                       {"w", vec(3, true)},
                       {"a", int_in()},
                       {"b", int_in()},
                       {"r", scalar_in()}},
                      {{"x", x}, {"w", {0.2, -0.6, 1.3}}, {"r", {0}}}, {"r"});
    if (!lowered("range and whole" + tag, is)) continue;
    expect_eq("range and whole" + tag + ": one ranged dot",
              ranged_dots(*is.res.program->module), 1);
    Island ok = is;
    ok.values["a"] = {3};
    ok.values["b"] = {5};
    const Eval e = both("range and whole" + tag, ok);
    expect_true("range and whole" + tag + " runs: " + e.error, e.error.empty());
    if (e.error.empty()) {
      close("range and whole" + tag, e.out[0],
            2.0 * 0.2 + 0.7 * -0.6 + 1.5 * 1.3);
      check_fd("range and whole" + tag, ok, ok.inputs(), {0.75});
    }
    Island bad = is;
    bad.values["a"] = {1};
    bad.values["b"] = {2};
    const Eval f = both("range and whole mismatch" + tag, bad);
    const std::string want =
        whole_first ? "invalid_argument: dot_product: size of v1 (3) and size "
                      "of v2 (2) must match in size"
                    : "invalid_argument: dot_product: size of v1 (2) and size "
                      "of v2 (3) must match in size";
    expect_true("range and whole mismatch" + tag + ": '" + f.error + "'",
                f.error == want);
  }
}

// l = log_sum_exp(v) for short and long v holding NaN or infinities, on both
// engines. A NaN anywhere gives a NaN value and NaN partials. Stan Math's
// own answer depends on where the NaN sits (Eigen's maxCoeff does not
// propagate NaN past a packet), so the classification is written out here.
// Without a NaN, the value is Stan Math's and the partials are Stan Math's
// exp(v[k] - l), NaN for an infinite element of an infinite result.
// A whole v of up to kShortLogSumExp elements takes the short form that
// stanlir.hpp states, on both engines with the bits of reduce_row_value and
// reduce_row_pullback.
#if defined(STANLI_EMBED_STANC) || defined(STANLI_HAS_TEST_STANC)
// One gradient of a Stan model that the embedded stanc3 and the full
// pipeline compile, at the unconstrained point q: on the interpreter, or
// with the program on generated code. The JIT policy is read when a
// program's first runner is built, so each run compiles its own model.
struct SourceRun {
  double lp = 0;
  std::vector<double> grad;
  std::string error;
  bool native = false;
  int ranged_dots = 0, loops = 0;
};

SourceRun run_source(const std::string& name, const std::string& code,
                     const std::string& data, const std::vector<double>& q,
                     bool native) {
  const char* keys[] = {"STANLI_DISABLE_JIT", "STANLI_JIT_FORCE",
                        "STANLI_JIT_SYNC"};
  std::optional<std::string> saved[3];
  for (int k = 0; k < 3; ++k)
    if (const char* v = std::getenv(keys[k])) saved[k] = v;
  if (native) {
    test_unsetenv("STANLI_DISABLE_JIT");
    test_setenv("STANLI_JIT_FORCE", "1");
    test_setenv("STANLI_JIT_SYNC", "1");
  } else {
    test_setenv("STANLI_DISABLE_JIT", "1");
  }
  SourceRun r;
  try {
    const StancResult sr = embedded_stanc_compile(
        code.c_str(), (name + ".stan").c_str(), nullptr, 0, 0);
    if (!sr.mir) throw std::runtime_error(name + ": stanc3: " + sr.error);
    CompiledModel cm = compile_model(*sr.mir, DataMap::from_json(data), 1);
    const Module& m = *cm.program.program->module;
    for (const KernelSite& site : m.sites)
      r.ranged_dots += site.opcode == OP_DOT && site.n_in == 6;
    for (uint32_t oi = 0; oi < m.num_ops(); ++oi)
      r.loops += m.op(OpId{oi}).kind == OpKind::For;
    Executor ex(std::move(cm.program));
    if (ex.n_params() != (int64_t)q.size())
      throw std::runtime_error(name + ": parameter count");
    for (size_t k = 0; k < q.size(); ++k) ex.params_data()[k] = q[k];
    r.grad.assign(q.size(), 0.0);
    try {
      r.lp = ex.gradient(r.grad.data());
    } catch (const std::out_of_range& x) {
      r.error = std::string("out_of_range: ") + x.what();
    } catch (const std::invalid_argument& x) {
      r.error = std::string("invalid_argument: ") + x.what();
    } catch (const std::domain_error& x) {
      r.error = std::string("domain_error: ") + x.what();
    }
    r.native = ex.runs_native();
  } catch (...) {
    for (int k = 0; k < 3; ++k)
      if (saved[k])
        test_setenv(keys[k], saved[k]->c_str());
      else
        test_unsetenv(keys[k]);
    throw;
  }
  for (int k = 0; k < 3; ++k)
    if (saved[k])
      test_setenv(keys[k], saved[k]->c_str());
    else
      test_unsetenv(keys[k]);
  return r;
}

// dot_product of ranges compiled from Stan source. Each argument and each
// range bound is evaluated once, in source order: a bound that is an _lp
// function adds to target once per call, and x's range is checked before
// y's bound runs. Zero-length vectors and whole vectors take part as
// ranges. Every case runs on the interpreter and on generated code, which
// give the same bits or the same error.
void test_runtime_range_dot_source() {
  const auto bits = [](double a, double b) {
    return std::memcmp(&a, &b, sizeof a) == 0;
  };
  struct Case {
    const char* name;
    std::string code, data;
    std::vector<double> q;
    // The error that the run throws (a prefix), or empty.
    std::string error;
    double lp = 0;  // when it runs
    // The gradient when it runs (empty: not checked).
    std::vector<double> grad;
    // Whether the program must keep a ranged dot (a loop that stays rolled).
    bool ranged = false;
  };
  const std::string bound_lp = R"(
functions {
  int bound_lp(int i, real step) {
    target += step;
    return i;
  }
}
)";
  const std::string reject_fn = R"(
functions {
  int rejected(int i) {
    reject("right bound rejected");
    return i;
  }
}
)";
  // Indices of a 40-element data vector, so the loop below stays rolled.
  std::string w40 = "[";
  for (int k = 0; k < 40; ++k)
    w40 += (k ? ", " : "") + std::to_string(0.25 * (k % 7) - 0.5);
  w40 += "]";
  std::vector<double> x40(40), w40v(40);
  for (int k = 0; k < 40; ++k) {
    x40[(size_t)k] = 0.01 * (k + 1);
    w40v[(size_t)k] = 0.25 * (k % 7) - 0.5;
  }
  // target += dot_product(x[max(1, i - 2):i], w[max(1, i - 2):i]) over 40
  // trips, and the gradient: each x[j] meets w[j] once per window that holds j.
  double conv_lp = 0;
  std::vector<double> conv_grad(40, 0.0);
  for (int i = 1; i <= 40; ++i)
    for (int j = std::max(1, i - 2); j <= i; ++j) {
      conv_lp += x40[(size_t)j - 1] * w40v[(size_t)j - 1];
      conv_grad[(size_t)j - 1] += w40v[(size_t)j - 1];
    }
  const std::string data40 = "{\"T\": 40, \"w\": " + w40 + "}";
  std::vector<Case> cases = {
      // Two trips, which unroll: each bound_lp adds 10 once.
      {"effectful bound, two trips",
       bound_lp + R"(
data { int T; }
parameters { vector[T] x; }
model {
  for (i in 1:T)
    target += dot_product(x[bound_lp(i, 10):i], x[i:i]);
}
)",
       "{\"T\": 2}",
       {0.0, 0.0},
       "",
       20.0,
       {0.0, 0.0},
       false},
      // Forty trips of a rolled loop, the bound a runtime integer: each
      // bound_lp adds 0.5 once, 20 in all.
      {"effectful bound, rolled", bound_lp + R"(
data { int T; vector[T] w; }
parameters { vector[T] x; }
model {
  for (i in 1:T)
    target += dot_product(x[bound_lp(max(1, i - 2), 0.5):i],
                          w[max(1, i - 2):i]);
}
)",
       data40, std::vector<double>(40, 0.0), "", 20.0, conv_grad, true},
      {"rolled convolution",
       R"(
data { int T; vector[T] w; }
parameters { vector[T] x; }
model {
  for (i in 1:T)
    target += dot_product(x[max(1, i - 2):i], w[max(1, i - 2):i]);
}
)",
       data40, x40, "", conv_lp, conv_grad, true},
      // x[0:1] is out of range, and Stan checks it before it evaluates
      // y's bound, which rejects.
      {"left index before right reject",
       reject_fn + R"(
data { int T; }
parameters { vector[T] x; vector[T] y; }
model {
  for (i in 1:T)
    target += dot_product(x[i - 1:i], y[rejected(i):i]);
}
)",
       "{\"T\": 40}",
       std::vector<double>(80, 0.1),
       "out_of_range: vector[min_max] min indexing",
       0,
       {},
       true},
      // The right bound rejects when the left range is valid.
      {"right reject after valid left",
       reject_fn + R"(
data { int T; }
parameters { vector[T] x; vector[T] y; }
model {
  for (i in 1:T)
    target += dot_product(x[i:i], y[rejected(i):i]);
}
)",
       "{\"T\": 40}",
       std::vector<double>(80, 0.1),
       "domain_error: right bound rejected",
       0,
       {},
       true},
      // ... and a right bound that divides by zero.
      {"left index before right division by zero",
       R"(
data { int T; }
parameters { vector[T] x; vector[T] y; }
model {
  for (i in 1:T)
    target += dot_product(x[i - 1:i], y[i %/% (i - i):i]);
}
)",
       "{\"T\": 40}",
       std::vector<double>(80, 0.1),
       "out_of_range: vector[min_max] min indexing",
       0,
       {},
       true},
      // A zero-length data vector: its empty range and the whole vector
      // against an empty range of x give 0.
      {"zero-length vector, empty ranges",
       R"(
data { int N; int T; vector[N] w; }
parameters { vector[T] x; }
model {
  for (i in 1:T)
    target += dot_product(w[i:i - 1], x[i:i - 1])
              + dot_product(x[i + 1:i], w)
              - 0.5 * x[i] ^ 2;
}
)",
       "{\"N\": 0, \"T\": 40, \"w\": []}",
       x40,
       "",
       0.0,
       {},
       false},
      // A non-empty range of the zero-length vector is out of range.
      {"zero-length vector, non-empty range",
       R"(
data { int N; int T; vector[N] w; }
parameters { vector[T] x; }
model {
  for (i in 1:T)
    target += dot_product(w[i:i], x[i:i]);
}
)",
       "{\"N\": 0, \"T\": 40, \"w\": []}",
       x40,
       "out_of_range: vector[min_max] min indexing",
       0,
       {},
       false},
      // The whole zero-length vector against a range of one element.
      {"zero-length whole vector, mismatch",
       R"(
data { int N; int T; vector[N] w; }
parameters { vector[T] x; }
model {
  for (i in 1:T)
    target += dot_product(w, x[i:i]);
}
)",
       "{\"N\": 0, \"T\": 40, \"w\": []}",
       x40,
       "invalid_argument: dot_product: size of v1 (0) and size of v2 (1) "
       "must match in size",
       0,
       {},
       false},
  };
  // A range of an expression, which is evaluated once: 2 * x.
  {
    std::vector<double> grad(40);
    for (int k = 0; k < 40; ++k) grad[(size_t)k] = 2 * conv_grad[(size_t)k];
    cases.push_back({"range of an expression", R"(
data { int T; vector[T] w; }
parameters { vector[T] x; }
model {
  for (i in 1:T)
    target += dot_product((2 * x)[max(1, i - 2):i], w[max(1, i - 2):i]);
}
)",
                     data40, x40, "", 2 * conv_lp, grad, true});
  }
  // log_sum_exp of a range with an effectful bound: 0.5 per trip, once.
  {
    double lp = 20.0;
    std::vector<double> grad(40, 0.0);
    for (int i = 1; i <= 40; ++i) {
      const int lo = std::max(1, i - 2);
      double m = -std::numeric_limits<double>::infinity();
      for (int j = lo; j <= i; ++j) m = std::max(m, x40[(size_t)j - 1]);
      double sum = 0;
      for (int j = lo; j <= i; ++j) sum += std::exp(x40[(size_t)j - 1] - m);
      lp += m + std::log(sum);
      for (int j = lo; j <= i; ++j)
        grad[(size_t)j - 1] += std::exp(x40[(size_t)j - 1] - m) / sum;
    }
    cases.push_back({"log_sum_exp, effectful bound", bound_lp + R"(
data { int T; }
parameters { vector[T] x; }
model {
  for (i in 1:T)
    target += log_sum_exp(x[bound_lp(max(1, i - 2), 0.5):i]);
}
)",
                     "{\"T\": 40}", x40, "", lp, grad, false});
  }
  // prod and log_sum_exp of empty ranges of a zero-length parameter: 1 and
  // -inf on every trip.
  cases.push_back({"prod and log_sum_exp of a zero-length vector",
                   R"(
data { int T; }
parameters { vector[0] z; real y; }
model {
  for (i in 1:T)
    target += prod(z[i:i - 1]) + exp(log_sum_exp(z[i:i - 1])) - 0.5 * y ^ 2;
}
)",
                   "{\"T\": 40}",
                   {0.25},
                   "",
                   40.0 - 20.0 * 0.0625,
                   {-10.0},
                   false});

  // A whole parameter vector against a sliding range of data, in either
  // order: target += dot_product(z, w[i:i + 2]) for i in 1:38.
  for (int whole_first = 0; whole_first < 2; ++whole_first) {
    const std::vector<double> z = {0.3, -1.1, 0.7};
    double lp = 0;
    std::vector<double> grad(3, 0.0);
    for (int i = 1; i <= 38; ++i)
      for (int k = 0; k < 3; ++k) {
        lp += z[(size_t)k] * w40v[(size_t)(i - 1 + k)];
        grad[(size_t)k] += w40v[(size_t)(i - 1 + k)];
      }
    const std::string call = whole_first ? "dot_product(z, w[i:i + 2])"
                                         : "dot_product(w[i:i + 2], z)";
    cases.push_back({whole_first ? "whole vector first" : "whole vector second",
                     R"(
data { int T; vector[T] w; }
parameters { vector[3] z; }
model {
  for (i in 1:T - 2)
    target += )" + call + R"(;
}
)",
                     data40, z, "", lp, grad, true});
  }
  for (const Case& c : cases) {
    SourceRun by_engine[2];
    for (int native = 0; native < 2; ++native) {
      if (native && !jit_available()) break;
      const std::string what =
          std::string(c.name) + (native ? " (native)" : " (interp)");
      SourceRun& r = by_engine[native];
      r = run_source("range_dot", c.code, c.data, c.q, native != 0);
      expect_eq(what + ": runs on the engine", r.native, native != 0);
      if (c.ranged)
        expect_true(what + ": keeps a ranged dot in a rolled loop",
                    r.ranged_dots >= 1 && r.loops >= 1);
      if (!c.error.empty()) {
        expect_true(what + " throws '" + c.error + "', got '" + r.error + "'",
                    r.error.rfind(c.error, 0) == 0);
        continue;
      }
      expect_true(what + " runs: " + r.error, r.error.empty());
      if (!r.error.empty()) continue;
      if (c.lp == 0.0 && c.grad.empty()) {
        // lp is -0.5 * sum(x^2), and the gradient -x.
        double want = 0;
        for (double v : c.q) want -= 0.5 * v * v;
        close(what + " lp", r.lp, want, 1e-12);
        for (size_t k = 0; k < c.q.size(); ++k)
          close(what + " grad", r.grad[k], -c.q[k], 1e-12);
        continue;
      }
      close(what + " lp", r.lp, c.lp, 1e-12);
      for (size_t k = 0; k < c.grad.size(); ++k)
        close(what + " grad[" + std::to_string(k) + "]", r.grad[k], c.grad[k],
              1e-12);
    }
    if (!jit_available()) continue;
    const SourceRun &a = by_engine[0], &b = by_engine[1];
    expect_true(std::string(c.name) + ": same error on both engines",
                a.error == b.error);
    bool same = bits(a.lp, b.lp) && a.grad.size() == b.grad.size();
    for (size_t k = 0; same && k < a.grad.size(); ++k)
      same = bits(a.grad[k], b.grad[k]);
    expect_true(std::string(c.name) + ": same bits on both engines", same);
  }

  // Repeated evaluations of ranged dot_product over computed intermediates
  // (exp and softmax) with full, partial, and empty slices. If ranged OP_DOT
  // ever claimed kAdjOverwrite, adjoints outside the slice (or for empty
  // slices) would be left stale/uninitialized across evaluations.
  const struct InterpCase {
    const char* name;
    std::string code;
  } interp_cases[] = {
      {"ranged dot over exp intermediate", R"(
data { int T; int k; vector[T] w; }
parameters { vector[T] theta; }
model {
  vector[T] v = exp(theta);
  int lo = k;
  if (theta[1] > 1e9) lo = k == 1 ? 2 : 1;
  target += dot_product(v[lo:T], w[lo:T]);
}
)"},
      {"ranged dot over softmax intermediate", R"(
data { int T; int k; vector[T] w; }
parameters { vector[T] theta; }
model {
  vector[T] v = softmax(theta);
  int lo = k;
  if (theta[1] > 1e9) lo = k == 1 ? 2 : 1;
  target += dot_product(v[lo:T], w[lo:T]);
}
)"},
  };
  const std::vector<std::vector<double>> qs = {
      {0.2, -0.5, 0.7, -0.1, 0.4, -0.3},
      {-0.6, 0.3, -0.2, 0.9, -0.4, 0.5},
      {0.1, 0.8, -0.7, 0.2, -0.5, 0.3},
  };
  const int ks[] = {1, 3, 7};  // full, partial non-empty, empty (k > T)
  for (const InterpCase& ic : interp_cases) {
    for (int k : ks) {
      const std::string data = "{\"T\": 6, \"k\": " + std::to_string(k) +
                               ", \"w\": [1.2, -0.7, 0.5, 1.8, -1.1, 0.4]}";
      const StancResult sr = embedded_stanc_compile(
          ic.code.c_str(), "ranged_dot_intermediate.stan", nullptr, 0, 0);
      expect_true(std::string(ic.name) + ": stanc3 ok: " + sr.error,
                  sr.mir.has_value());
      if (!sr.mir) continue;
      std::vector<std::vector<double>> grads_by_engine[2];
      std::vector<double> lps_by_engine[2];
      for (int native = 0; native < 2; ++native) {
        if (native && !jit_available()) break;
        const std::string tag = std::string(ic.name) +
                                " k=" + std::to_string(k) +
                                (native ? " (native)" : " (interp)");
        if (native) {
          test_unsetenv("STANLI_DISABLE_JIT");
          test_setenv("STANLI_JIT_FORCE", "1");
          test_setenv("STANLI_JIT_SYNC", "1");
        } else {
          test_setenv("STANLI_DISABLE_JIT", "1");
        }
        CompiledModel cm = compile_model(*sr.mir, DataMap::from_json(data), 1);
        const Module& m = *cm.program.program->module;
        bool found_ranged_dot_bwd = false;
        for (uint32_t oi = 0; oi < m.num_ops(); ++oi) {
          const Op op = m.op(OpId{oi});
          if (op.kind != OpKind::CallKernel || op.aux >= m.sites.size())
            continue;
          const KernelSite& site = m.sites[op.aux];
          const KernelCall call = (KernelCall)op.sub;
          const bool bwd = call == KernelCall::BackwardPop ||
                           call == KernelCall::BackwardRead;
          if (bwd && site.opcode == OP_DOT && site.n_in == 6) {
            found_ranged_dot_bwd = true;
            expect_true(tag + ": ranged OP_DOT backward has no kAdjOverwrite",
                        (op.flags & kAdjOverwrite) == 0);
          }
        }
        expect_true(tag + ": ranged OP_DOT backward present",
                    found_ranged_dot_bwd);
        Executor ex(std::move(cm.program));
        // Repeated evaluations on the same Executor with distinct params.
        for (size_t qi = 0; qi < qs.size(); ++qi) {
          const std::vector<double>& q = qs[qi];
          std::vector<double> grad(q.size(), 1234.5);
          for (size_t j = 0; j < q.size(); ++j) ex.params_data()[j] = q[j];
          const double lp = ex.gradient(grad.data());
          expect_eq(tag + " rep=" + std::to_string(qi) + ": engine",
                    ex.runs_native(), native != 0);
          lps_by_engine[native].push_back(lp);
          grads_by_engine[native].push_back(grad);
          // Central finite differences on the same Executor.
          const double eps = 1e-6;
          for (size_t j = 0; j < q.size(); ++j) {
            std::vector<double> q_hi = q, q_lo = q;
            q_hi[j] += eps;
            q_lo[j] -= eps;
            for (size_t t = 0; t < q.size(); ++t) ex.params_data()[t] = q_hi[t];
            const double lp_hi = ex.forward_value_only();
            for (size_t t = 0; t < q.size(); ++t) ex.params_data()[t] = q_lo[t];
            const double lp_lo = ex.forward_value_only();
            const double fd = (lp_hi - lp_lo) / (2.0 * eps);
            close(tag + " rep=" + std::to_string(qi) + " fd[" +
                      std::to_string(j) + "]",
                  grad[j], fd, 1e-6);
          }
          // For empty slice, exact gradient is 0.0 everywhere.
          if (k > 6) {
            for (size_t j = 0; j < q.size(); ++j)
              expect_true(
                  tag + " rep=" + std::to_string(qi) + " empty slice zero grad",
                  grad[j] == 0.0);
          }
        }
      }
      test_unsetenv("STANLI_DISABLE_JIT");
      test_unsetenv("STANLI_JIT_FORCE");
      test_unsetenv("STANLI_JIT_SYNC");
      if (jit_available()) {
        expect_eq(std::string(ic.name) + " k=" + std::to_string(k) + " reps",
                  (int)lps_by_engine[0].size(), (int)lps_by_engine[1].size());
        for (size_t qi = 0; qi < lps_by_engine[0].size(); ++qi) {
          expect_true(std::string(ic.name) + " k=" + std::to_string(k) +
                          " lp bits parity",
                      bits(lps_by_engine[0][qi], lps_by_engine[1][qi]));
          for (size_t j = 0; j < grads_by_engine[0][qi].size(); ++j)
            expect_true(
                std::string(ic.name) + " k=" + std::to_string(k) +
                    " grad bits parity",
                bits(grads_by_engine[0][qi][j], grads_by_engine[1][qi][j]));
        }
      }
    }
  }
}

void test_svd_single_factors_source() {
  const auto bits = [](double a, double b) {
    return std::memcmp(&a, &b, sizeof a) == 0;
  };
  // Rectangular m > n, rectangular m < n, square, 1x1, empty (0x0, 3x0, 0x3),
  // data-only (transformed data + GQ) and active parameters, plus repeated
  // singular values (finite singular_values gradient).
  const std::string code = R"(
data {
  matrix[4, 2] D_tall;
  matrix[2, 4] D_wide;
  matrix[3, 3] D_sq;
}
transformed data {
  vector[2] td_sv_t = singular_values(D_tall);
  matrix[4, 2] td_u_t = svd_U(D_tall);
  matrix[2, 2] td_v_t = svd_V(D_tall);
  vector[2] td_sv_w = singular_values(D_wide);
  matrix[2, 2] td_u_w = svd_U(D_wide);
  matrix[4, 2] td_v_w = svd_V(D_wide);
  vector[3] td_sv_s = singular_values(D_sq);
  matrix[0, 0] e00;
  matrix[3, 0] e30;
  matrix[0, 3] e03;
  vector[0] sv_e00 = singular_values(e00);
  matrix[0, 0] u_e30 = svd_U(e30);
  matrix[0, 0] v_e03 = svd_V(e03);
}
parameters {
  matrix[4, 2] A_tall;
  matrix[2, 4] A_wide;
  matrix[3, 3] A_sq;
  matrix[1, 1] A_1x1;
  real s_rep;
}
model {
  vector[2] sv_t = singular_values(A_tall);
  matrix[4, 2] u_t = svd_U(A_tall);
  matrix[2, 2] v_t = svd_V(A_tall);
  vector[2] sv_w = singular_values(A_wide);
  matrix[2, 2] u_w = svd_U(A_wide);
  matrix[4, 2] v_w = svd_V(A_wide);
  vector[3] sv_s = singular_values(A_sq);
  matrix[3, 3] u_s = svd_U(A_sq);
  matrix[3, 3] v_s = svd_V(A_sq);
  vector[1] sv_1 = singular_values(A_1x1);
  // Repeated singular values: singular_values gradient is finite (0.3).
  vector[3] sv_rep = singular_values(diag_matrix(rep_vector(2.0 + 0.1 * s_rep, 3)));
  matrix[0, 0] ae00;
  target += 1.3 * sum(sv_t) + 0.2 * sum(u_t) + 0.3 * sum(v_t)
          + 1.1 * sum(sv_w) + 0.25 * sum(u_w) + 0.15 * sum(v_w)
          + 0.9 * sum(sv_s) + 0.1 * sum(u_s) + 0.12 * sum(v_s)
          + 0.8 * sv_1[1] + sum(sv_rep)
          + sum(singular_values(ae00)) + sum(svd_U(ae00)) + sum(svd_V(ae00))
          + 0.01 * (sum(td_sv_t) + sum(td_u_t) + sum(td_v_t)
                    + sum(td_sv_w) + sum(td_u_w) + sum(td_v_w)
                    + sum(td_sv_s) + sum(sv_e00) + sum(u_e30) + sum(v_e03));
}
)";
  const std::string data = R"({
    "D_tall": [[1.2, -0.5], [0.3, 2.1], [-1.4, 0.7], [0.8, 1.5]],
    "D_wide": [[1.1, -0.7, 0.4, 2.0], [-0.3, 1.5, -1.2, 0.6]],
    "D_sq": [[2.1, 0.4, -0.3], [0.2, -1.7, 0.9], [0.5, 0.6, 1.3]]
  })";
  // 8 + 8 + 9 + 1 + 1 = 27 parameters (non-degenerate entries).
  const std::vector<double> q = {
      0.8,  -0.4, 1.3,  0.2, -0.9, 1.1,  0.5,  -0.7,       // A_tall (4x2)
      1.2,  0.3,  -0.6, 1.4, 0.7,  -0.8, 0.4,  1.0,        // A_wide (2x4)
      1.7,  -0.3, 0.5,  0.4, -1.2, 0.9,  -0.2, 0.6,  1.5,  // A_sq (3x3)
      -1.3,                                                // A_1x1
      0.4                                                  // s_rep
  };
  SourceRun by_engine[2];
  for (int native = 0; native < 2; ++native) {
    if (native && !jit_available()) break;
    const std::string tag = std::string("svd_single_factors") +
                            (native ? " (native)" : " (interp)");
    by_engine[native] =
        run_source("svd_single_factors", code, data, q, native != 0);
    const SourceRun& r = by_engine[native];
    expect_eq(tag + ": engine", r.native, native != 0);
    expect_true(tag + ": ok: " + r.error, r.error.empty());
    expect_true(tag + ": finite lp", std::isfinite(r.lp));
    // Exact derivative wrt s_rep: d/ds sum(3 * (2 + 0.1 * s)) = 0.3.
    close(tag + ": repeated sv grad", r.grad.back(), 0.3, 1e-12);
    // Central finite differences across all 27 parameters.
    const double eps = 1e-6;
    for (size_t j = 0; j < q.size(); ++j) {
      std::vector<double> q_hi = q, q_lo = q;
      q_hi[j] += eps;
      q_lo[j] -= eps;
      const double lp_hi =
          run_source("svd_single_factors", code, data, q_hi, native != 0).lp;
      const double lp_lo =
          run_source("svd_single_factors", code, data, q_lo, native != 0).lp;
      close(tag + ": fd[" + std::to_string(j) + "]", r.grad[j],
            (lp_hi - lp_lo) / (2.0 * eps), 1e-6);
    }
  }
  if (jit_available()) {
    expect_true("svd_single_factors: lp bits parity",
                bits(by_engine[0].lp, by_engine[1].lp));
    for (size_t j = 0; j < q.size(); ++j)
      expect_true("svd_single_factors: grad bits parity",
                  bits(by_engine[0].grad[j], by_engine[1].grad[j]));
  }
  // Exact match between singular_values/svd_U/svd_V and svd(A).{1,2,3}.
  const std::string svd_ref_code = R"(
parameters {
  matrix[4, 2] A_tall;
  matrix[2, 4] A_wide;
}
model {
  tuple(matrix[4, 2], vector[2], matrix[2, 2]) st = svd(A_tall);
  tuple(matrix[2, 2], vector[2], matrix[4, 2]) sw = svd(A_wide);
  target += 1.3 * sum(st.2) + 0.2 * sum(st.1) + 0.3 * sum(st.3)
          + 1.1 * sum(sw.2) + 0.25 * sum(sw.1) + 0.15 * sum(sw.3);
}
)";
  const std::string svd_single_code = R"(
parameters {
  matrix[4, 2] A_tall;
  matrix[2, 4] A_wide;
}
model {
  target += 1.3 * sum(singular_values(A_tall)) + 0.2 * sum(svd_U(A_tall))
          + 0.3 * sum(svd_V(A_tall))
          + 1.1 * sum(singular_values(A_wide)) + 0.25 * sum(svd_U(A_wide))
          + 0.15 * sum(svd_V(A_wide));
}
)";
  const std::vector<double> q16(q.begin(), q.begin() + 16);
  const SourceRun r_ref =
      run_source("svd_ref_cmp", svd_ref_code, "{}", q16, false);
  const SourceRun r_sgl =
      run_source("svd_sgl_cmp", svd_single_code, "{}", q16, false);
  close("svd vs singular_values/U/V lp", r_sgl.lp, r_ref.lp, 1e-13);
  for (size_t j = 0; j < q16.size(); ++j)
    close("svd vs singular_values/U/V grad[" + std::to_string(j) + "]",
          r_sgl.grad[j], r_ref.grad[j], 1e-12);
}

void test_tuple_return_udf_source() {
  const auto bits = [](double a, double b) {
    return std::memcmp(&a, &b, sizeof a) == 0;
  };
  const std::string code = R"(
functions {
  tuple(matrix, matrix) my_qr_thin(matrix A) {
    return qr_thin(A);
  }
  tuple(matrix, matrix) my_qr_thin_nested(matrix A) {
    return my_qr_thin(A);
  }
  tuple(matrix, matrix) my_qr(matrix A) {
    return qr(A);
  }
  tuple(matrix, vector, matrix) my_svd(matrix A) {
    return svd(A);
  }
  tuple(matrix, vector) my_eig(matrix S) {
    return eigendecompose_sym(S);
  }
  tuple(matrix, vector) my_literal(matrix A, vector v) {
    return (A, v);
  }
  tuple(matrix, matrix) my_cond_qr(matrix A, matrix B, real x) {
    if (x > 0)
      return qr_thin(A);
    else
      return qr_thin(B);
  }
  tuple(tuple(matrix, matrix), vector) my_nested_tuple(matrix A) {
    return (qr_thin(A), singular_values(A));
  }
  tuple(vector, array[] int, array[] int) my_csr(matrix D) {
    return csr_extract(D);
  }
  real use_zero_tmp(matrix M) {
    matrix[0, 0] tmp;
    tmp = M;
    return 0.05 * sum(tmp);
  }
}
data {
  matrix[4, 2] D_tall;
  matrix[3, 3] D_sparse;
}
transformed data {
  tuple(matrix[4, 2], matrix[2, 2]) td_qr = my_qr_thin(D_tall);
  tuple(vector[3], array[3] int, array[4] int) td_csr = my_csr(D_sparse);
}
parameters {
  matrix[4, 2] A_tall;
  matrix[4, 2] B_tall;
  matrix[3, 3] A_sq;
  real gate;
}
model {
  // Rectangular M > N, square M == N, nested UDF call, qr, svd, eig, literal,
  // conditional return, nested tuple, and shadowed inner zero-size locals.
  tuple(matrix[4, 2], matrix[2, 2]) q1 = my_qr_thin(A_tall);
  tuple(matrix[4, 2], matrix[2, 2]) q2 = my_qr_thin_nested(A_tall);
  tuple(matrix[3, 3], matrix[3, 3]) q_sq = my_qr_thin(A_sq);
  tuple(matrix[4, 4], matrix[4, 2]) q_full = my_qr(A_tall);
  tuple(matrix[4, 2], vector[2], matrix[2, 2]) s1 = my_svd(A_tall);
  tuple(matrix[3, 3], vector[3]) e1 = my_eig(A_sq + A_sq');
  tuple(matrix[4, 2], vector[2]) l1 = my_literal(A_tall, s1.2);
  tuple(matrix[4, 2], matrix[2, 2]) c1 = my_cond_qr(A_tall, B_tall, gate);
  tuple(tuple(matrix[4, 2], matrix[2, 2]), vector[2]) n1 = my_nested_tuple(A_tall);
  real shadowed_acc = 0.0;
  {
    matrix[0, 0] tmp;
    shadowed_acc += use_zero_tmp(A_sq);
    tmp = A_tall;
    shadowed_acc += 0.05 * sum(tmp);
  }
  target += 0.4 * sum(q1.1) + 0.5 * sum(q1.2)
          + 0.2 * sum(q2.1) + 0.3 * sum(q2.2)
          + 0.15 * sum(q_sq.1) + 0.25 * sum(q_sq.2)
          + 0.1 * sum(q_full.1) + 0.15 * sum(q_full.2)
          + 0.2 * sum(s1.1) + 0.5 * sum(s1.2) + 0.25 * sum(s1.3)
          + 0.1 * sum(e1.1) + 0.4 * sum(e1.2)
          + 0.15 * sum(l1.1) + 0.2 * sum(l1.2)
          + 0.3 * sum(c1.1) + 0.35 * sum(c1.2)
          + 0.1 * sum(n1.1.1) + 0.1 * sum(n1.1.2) + 0.2 * sum(n1.2)
          + shadowed_acc
          + 0.01 * (sum(td_qr.1) + sum(td_qr.2) + sum(td_csr.1)) * gate;
}
)";
  const std::string data = R"({
    "D_tall": [[1.2, -0.5], [0.3, 2.1], [-1.4, 0.7], [0.8, 1.5]],
    "D_sparse": [[1.5, 0.0, 0.0], [0.0, 2.3, 0.0], [0.0, 0.0, -0.8]]
  })";
  // 8 + 8 + 9 + 1 = 26 parameters.
  const std::vector<double> q = {
      0.8,  -0.4, 1.3, 0.2,  -0.9, 1.1, 0.5,  -0.7,       // A_tall
      -0.5, 1.1,  0.6, -0.9, 1.4,  0.2, -0.3, 0.8,        // B_tall
      1.7,  -0.3, 0.5, 0.4,  -1.2, 0.9, -0.2, 0.6,  1.5,  // A_sq
      0.6                                                 // gate (> 0)
  };
  SourceRun by_engine[2];
  for (int native = 0; native < 2; ++native) {
    if (native && !jit_available()) break;
    const std::string tag =
        std::string("tuple_return_udf") + (native ? " (native)" : " (interp)");
    by_engine[native] =
        run_source("tuple_return_udf", code, data, q, native != 0);
    const SourceRun& r = by_engine[native];
    expect_eq(tag + ": engine", r.native, native != 0);
    expect_true(tag + ": ok: " + r.error, r.error.empty());
    expect_true(tag + ": finite lp", std::isfinite(r.lp));
    const double eps = 1e-6;
    for (size_t j = 0; j < q.size(); ++j) {
      std::vector<double> q_hi = q, q_lo = q;
      q_hi[j] += eps;
      q_lo[j] -= eps;
      const double lp_hi =
          run_source("tuple_return_udf", code, data, q_hi, native != 0).lp;
      const double lp_lo =
          run_source("tuple_return_udf", code, data, q_lo, native != 0).lp;
      close(tag + ": fd[" + std::to_string(j) + "]", r.grad[j],
            (lp_hi - lp_lo) / (2.0 * eps), 1e-6);
    }
  }
  if (jit_available()) {
    expect_true("tuple_return_udf: lp bits parity",
                bits(by_engine[0].lp, by_engine[1].lp));
    for (size_t j = 0; j < q.size(); ++j)
      expect_true("tuple_return_udf: grad bits parity",
                  bits(by_engine[0].grad[j], by_engine[1].grad[j]));
  }

  // Negative test 1: genuinely conflicting tuple return sizes across runtime
  // branches must still be refused.
  {
    const std::string bad_branch = R"(
functions {
  tuple(matrix, matrix) bad_qr(matrix A, matrix B, real x) {
    if (x > 0)
      return qr_thin(A);
    else
      return qr_thin(B);
  }
}
parameters {
  matrix[3, 2] A;
  matrix[4, 2] B;
  real x;
}
model {
  tuple(matrix[3, 2], matrix[2, 2]) r = bad_qr(A, B, x);
  target += sum(r.1);
}
)";
    const StancResult sr = embedded_stanc_compile(
        bad_branch.c_str(), "bad_tuple_branch.stan", nullptr, 0, 0);
    expect_true("bad_tuple_branch: stanc3 ok: " + sr.error, sr.mir.has_value());
    if (sr.mir) {
      bool refused = false;
      try {
        (void)compile_model(*sr.mir, DataMap::from_json("{}"), 1);
      } catch (const std::exception& ex) {
        refused = true;
        expect_true(
            std::string("bad_tuple_branch refusal: ") + ex.what(),
            std::string(ex.what()).find("different") != std::string::npos ||
                std::string(ex.what()).find("size") != std::string::npos);
      }
      expect_true("bad_tuple_branch must be refused", refused);
    }
  }

  // Negative test 2: genuinely conflicting sizes assigned to the same local
  // zero-size container across runtime branches must still be refused.
  {
    const std::string bad_local = R"(
parameters {
  matrix[3, 2] A;
  matrix[4, 2] B;
  real x;
}
model {
  matrix[0, 0] tmp;
  if (x > 0)
    tmp = A;
  else
    tmp = B;
  target += sum(tmp);
}
)";
    const StancResult sr = embedded_stanc_compile(
        bad_local.c_str(), "bad_local_branch.stan", nullptr, 0, 0);
    expect_true("bad_local_branch: stanc3 ok: " + sr.error, sr.mir.has_value());
    if (sr.mir) {
      bool refused = false;
      try {
        (void)compile_model(*sr.mir, DataMap::from_json("{}"), 1);
      } catch (const std::exception& ex) {
        refused = true;
        expect_true(std::string("bad_local_branch refusal: ") + ex.what(),
                    std::string(ex.what()).find("different sizes") !=
                        std::string::npos);
      }
      expect_true("bad_local_branch must be refused", refused);
    }
  }
}

void test_runtime_slice_mixed_bounds_source() {
  const std::vector<double> z = {0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8};
  // Exact regression for mixed Upfrom + runtime Between slices inside sum().
  const std::string base = R"(
data { array[3] int obs; }
parameters { vector[8] z; }
model {
  vector[5] mu = rep_vector(0.5, 5);
  int idx = 0, n = 4;
  for (j in 1:3) { if (obs[j] == 0) idx += 1; }
  target += sum(mu[2:] + z[idx + 1:idx + n]);
}
)";
  struct ObsCase {
    const char* json;
    int idx;
    double lp;
  };
  const ObsCase obs_cases[] = {
      {R"({"obs":[1,0,1]})", 1, 3.4},
      {R"({"obs":[1,1,1]})", 0, 3.0},
      {R"({"obs":[0,0,0]})", 3, 4.2},
  };
  for (const ObsCase& oc : obs_cases) {
    for (int native = 0; native < 2; ++native) {
      if (native && !jit_available()) break;
      const std::string tag = "mixed_slice_add_idx" + std::to_string(oc.idx) +
                              (native ? " (native)" : " (interp)");
      const SourceRun r =
          run_source("mixed_slice_add", base, oc.json, z, native != 0);
      expect_true(tag + ": ok: " + r.error, r.error.empty());
      close(tag + ": lp", r.lp, oc.lp, 1e-12);
      for (int j = 0; j < 8; ++j)
        close(tag + ": grad[" + std::to_string(j) + "]", r.grad[(size_t)j],
              (j >= oc.idx && j < oc.idx + 4) ? 1.0 : 0.0, 1e-12);
    }
  }

  // Reversed order, other elementwise ops, Downfrom/All/matrix slices,
  // 3-arg fma, assignment, empty slice, and runtime IndexUpfrom against static
  // vector, each checked against independent analytical lp AND gradient (not
  // just JIT-vs-interp parity).
  struct AnalyticalCase {
    const char* name;
    const char* body;
    double lp;
    std::vector<double> grad;
  };
  const auto grad_slice_const = [](int start, double c) {
    std::vector<double> g(8, 0.0);
    for (int j = start; j < start + 4; ++j) g[(size_t)j] = c;
    return g;
  };
  const std::vector<double> div_g = {0.0,
                                     -0.5 / (0.2 * 0.2),
                                     -0.5 / (0.3 * 0.3),
                                     -0.5 / (0.4 * 0.4),
                                     -0.5 / (0.5 * 0.5),
                                     0.0,
                                     0.0,
                                     0.0};
  const double log_half = std::log(0.5);
  const double pow_lp = std::pow(0.5, 0.2) + std::pow(0.5, 0.3) +
                        std::pow(0.5, 0.4) + std::pow(0.5, 0.5);
  const std::vector<double> pow_g = {0.0,
                                     std::pow(0.5, 0.2) * log_half,
                                     std::pow(0.5, 0.3) * log_half,
                                     std::pow(0.5, 0.4) * log_half,
                                     std::pow(0.5, 0.5) * log_half,
                                     0.0,
                                     0.0,
                                     0.0};
  const double lse_sum =
      std::exp(0.7) + std::exp(0.8) + std::exp(0.9) + std::exp(1.0);
  const double lse_lp = std::log(lse_sum);
  const std::vector<double> lse_g = {0.0,
                                     std::exp(0.7) / lse_sum,
                                     std::exp(0.8) / lse_sum,
                                     std::exp(0.9) / lse_sum,
                                     std::exp(1.0) / lse_sum,
                                     0.0,
                                     0.0,
                                     0.0};
  const std::vector<double> fma_g = {0.0, 0.5, 1.5, 1.5, 1.5, 1.0, 0.0, 0.0};
  const std::vector<double> up_static_g = {0.0, 1.0, 1.0, 1.0,
                                           1.0, 1.0, 1.0, 1.0};
  const std::vector<double> zero_g(8, 0.0);
  const AnalyticalCase variants[] = {
      {"rt_plus_upfrom", "target += sum(z[idx + 1:idx + n] + mu[2:]);", 3.4,
       grad_slice_const(1, 1.0)},
      {"upfrom_sub_rt", "target += sum(mu[2:] - z[idx + 1:idx + n]);", 0.6,
       grad_slice_const(1, -1.0)},
      {"upfrom_mul_rt", "target += sum(mu[2:] .* z[idx + 1:idx + n]);", 0.7,
       grad_slice_const(1, 0.5)},
      {"upfrom_div_rt", "target += sum(mu[2:] ./ z[idx + 1:idx + n]);",
       0.5 / 0.2 + 0.5 / 0.3 + 0.5 / 0.4 + 0.5 / 0.5, div_g},
      {"upfrom_pow_rt", "target += sum(mu[2:] .^ z[idx + 1:idx + n]);", pow_lp,
       pow_g},
      {"downfrom_plus_rt", "target += sum(mu[:4] + z[idx + 1:idx + n]);", 3.4,
       grad_slice_const(1, 1.0)},
      {"rt_downfrom_plus_upfrom",
       "int k = 3 + idx; target += sum(mu[2:] + z[:k]);", 3.0,
       grad_slice_const(0, 1.0)},
      {"rt_downfrom_rev", "int k = 3 + idx; target += sum(z[:k] + mu[2:]);",
       3.0, grad_slice_const(0, 1.0)},
      {"all_plus_rt",
       "vector[4] w = rep_vector(0.5, 4);"
       "target += sum(w[:] + z[idx + 1:idx + n]);",
       3.4, grad_slice_const(1, 1.0)},
      {"mat_col_upfrom_plus_rt",
       "matrix[5, 2] M = rep_matrix(0.5, 5, 2);"
       "target += sum(M[2:, 1] + z[idx + 1:idx + n]);",
       3.4, grad_slice_const(1, 1.0)},
      {"assign_upfrom_plus_rt",
       "vector[4] d = mu[2:] + z[idx + 1:idx + n]; target += sum(d);", 3.4,
       grad_slice_const(1, 1.0)},
      {"assign_between_plus_rt",
       "vector[4] d = mu[2:5] + z[idx + 1:idx + n]; target += sum(d);", 3.4,
       grad_slice_const(1, 1.0)},
      {"mean_upfrom_plus_rt", "target += mean(mu[2:] + z[idx + 1:idx + n]);",
       0.85, grad_slice_const(1, 0.25)},
      {"lse_upfrom_plus_rt",
       "target += log_sum_exp(mu[2:] + z[idx + 1:idx + n]);", lse_lp, lse_g},
      {"fma_rt_rt",
       "target += sum(fma(mu[2:], z[idx + 1:idx + n], z[idx + 2:idx + n + "
       "1]));",
       2.5, fma_g},
      {"rt_upfrom_static",
       "target += sum(rep_vector(0.5, 8 - idx) + z[idx + 1:]);", 7.0,
       up_static_g},
      {"empty_slice_sum",
       "int m = idx - 1; target += sum(mu[5:4] + z[idx + 1:idx + m]);", 0.0,
       zero_g},
  };
  for (const AnalyticalCase& vc : variants) {
    const std::string code =
        "data { array[3] int obs; }\nparameters { vector[8] z; }\nmodel {\n"
        "  vector[5] mu = rep_vector(0.5, 5);\n"
        "  int idx = 0, n = 4;\n"
        "  for (j in 1:3) { if (obs[j] == 0) idx += 1; }\n  " +
        std::string(vc.body) + "\n}\n";
    for (int native = 0; native < 2; ++native) {
      if (native && !jit_available()) break;
      const std::string tag =
          std::string(vc.name) + (native ? " (native)" : " (interp)");
      const SourceRun r =
          run_source(vc.name, code, R"({"obs":[1,0,1]})", z, native != 0);
      expect_true(tag + ": " + r.error, r.error.empty());
      close(tag + ": lp", r.lp, vc.lp, 1e-12);
      for (size_t j = 0; j < z.size(); ++j)
        close(tag + ": grad[" + std::to_string(j) + "]", r.grad[j], vc.grad[j],
              1e-12);
    }
  }

  // Programmatic Cartesian slice matrix over 11 operand forms (each yielding
  // a known length-4 vector) x 2-arg consumers in both LR and RL orders, plus
  // 1-arg consumers and bounded append_row/append_col/append_array, checked
  // against exact analytical lp and full 8-element gradient in interp and JIT.
  struct SliceForm {
    const char* name;
    const char* expr;
    int z_start;  // -1 means constant 0.5 vector; >= 0 means z[z_start..+4)
    double cval;
  };
  const SliceForm forms[] = {
      {"static_between", "mu[2:5]", -1, 0.5},
      {"rt_between", "z[idx + 1:idx + n]", 1, 0.0},
      {"static_upfrom", "mu[2:]", -1, 0.5},
      {"rt_upfrom", "z5[idx + 1:]", 1, 0.0},
      {"static_downfrom", "mu[:4]", -1, 0.5},
      {"rt_downfrom", "z[:k]", 0, 0.0},
      {"all", "w[:]", -1, 0.5},
      {"mat_col_static", "M[2:, 1]", -1, 0.5},
      {"mat_col_rt", "M[idx + 1:idx + n, 1]", -1, 0.5},
      {"bounded_local", "b", 0, 0.0},
      {"segment", "segment(z, idx + 1, n)", 1, 0.0},
  };
  const auto form_vals = [&](const SliceForm& f) {
    std::vector<double> v(4, f.cval);
    if (f.z_start >= 0)
      for (int i = 0; i < 4; ++i) v[(size_t)i] = z[(size_t)(f.z_start + i)];
    return v;
  };
  const auto add_form_grad = [](std::vector<double>& g, const SliceForm& f,
                                int lane, double d) {
    if (f.z_start >= 0) g[(size_t)(f.z_start + lane)] += d;
  };
  // Pack all 11 forms x 2 partners (mu[2:] and z[idx+1:idx+n]) x {+, -, .*}
  // in BOTH LR and RL orders into one model per consumer for fast execution!
  const auto check_cartesian_bin = [&](const char* op_name, const char* op_sym,
                                       int op_kind) {
    std::string body;
    double want_lp = 0.0;
    std::vector<double> want_g(8, 0.0);
    const SliceForm partners[] = {forms[2], forms[1]};  // mu[2:], rt_between
    for (const SliceForm& f : forms) {
      for (const SliceForm& pt : partners) {
        const auto fv = form_vals(f);
        const auto pv = form_vals(pt);
        for (int rev = 0; rev < 2; ++rev) {
          const SliceForm& A = rev ? pt : f;
          const SliceForm& B = rev ? f : pt;
          const auto& av = rev ? pv : fv;
          const auto& bv = rev ? fv : pv;
          body += "  target += sum((" + std::string(A.expr) + ") " + op_sym +
                  " (" + std::string(B.expr) + "));\n";
          for (int i = 0; i < 4; ++i) {
            const double x = av[(size_t)i], y = bv[(size_t)i];
            if (op_kind == 0) {
              want_lp += x + y;
              add_form_grad(want_g, A, i, 1.0);
              add_form_grad(want_g, B, i, 1.0);
            } else if (op_kind == 1) {
              want_lp += x - y;
              add_form_grad(want_g, A, i, 1.0);
              add_form_grad(want_g, B, i, -1.0);
            } else {
              want_lp += x * y;
              add_form_grad(want_g, A, i, y);
              add_form_grad(want_g, B, i, x);
            }
          }
        }
      }
    }
    const std::string code =
        "data { array[3] int obs; }\nparameters { vector[8] z; }\nmodel {\n"
        "  vector[5] mu = rep_vector(0.5, 5);\n"
        "  vector[4] w = rep_vector(0.5, 4);\n"
        "  matrix[5, 2] M = rep_matrix(0.5, 5, 2);\n"
        "  int idx = 0, n = 4;\n"
        "  for (j in 1:3) { if (obs[j] == 0) idx += 1; }\n"
        "  int k = 3 + idx;\n"
        "  vector[5] z5 = z[1:5];\n"
        "  vector[k] b = z[1:k];\n" +
        body + "}\n";
    for (int native = 0; native < 2; ++native) {
      if (native && !jit_available()) break;
      const std::string tag = std::string("cartesian_") + op_name +
                              (native ? " (native)" : " (interp)");
      const SourceRun r =
          run_source(op_name, code, R"({"obs":[1,0,1]})", z, native != 0);
      expect_true(tag + ": " + r.error, r.error.empty());
      close(tag + ": lp", r.lp, want_lp, 1e-11);
      for (size_t j = 0; j < z.size(); ++j)
        close(tag + ": grad[" + std::to_string(j) + "]", r.grad[j], want_g[j],
              1e-11);
    }
  };
  check_cartesian_bin("add", "+", 0);
  check_cartesian_bin("sub", "-", 1);
  check_cartesian_bin("mul", ".*", 2);

  // Bounded append_row / append_col / append_array (both operand orders,
  // scalars, matrices, and direct assignment) verified analytically.
  const std::string app_code = R"(
data { array[3] int obs; }
parameters { vector[8] z; }
model {
  vector[5] mu = rep_vector(0.5, 5);
  int idx = 0, n = 4;
  for (j in 1:3) { if (obs[j] == 0) idx += 1; }
  vector[8] u1 = append_row(mu[2:], z[idx + 1:idx + n]);
  vector[8] u2 = append_row(z[idx + 1:idx + n], mu[2:]);
  vector[5] u3 = append_row(1.0, z[idx + 1:idx + n]);
  row_vector[8] r1 = append_col(to_row_vector(mu[2:]), to_row_vector(z[idx + 1:idx + n]));
  array[8] real a1 = append_array(to_array_1d(mu[2:]), to_array_1d(z[idx + 1:idx + n]));
  target += sum(u1) + sum(u2) + sum(u3) + sum(r1) + sum(a1);
}
)";
  const double app_lp = 3.4 + 3.4 + 2.4 + 3.4 + 3.4;  // 16.0
  const std::vector<double> app_g = {0.0, 5.0, 5.0, 5.0, 5.0, 0.0, 0.0, 0.0};
  for (int native = 0; native < 2; ++native) {
    if (native && !jit_available()) break;
    const std::string tag =
        std::string("bounded_append") + (native ? " (native)" : " (interp)");
    const SourceRun r = run_source("bounded_append", app_code,
                                   R"({"obs":[1,0,1]})", z, native != 0);
    expect_true(tag + ": " + r.error, r.error.empty());
    close(tag + ": lp", r.lp, app_lp, 1e-12);
    for (size_t j = 0; j < z.size(); ++j)
      close(tag + ": grad[" + std::to_string(j) + "]", r.grad[j], app_g[j],
            1e-12);
  }

  // Nonuniform weighted matrix append tests covering:
  //   append_row(row_vector, row_vector) -> 2 x 4 matrix
  //   append_col(vector, vector)         -> 4 x 2 matrix
  //   append_row(matrix, row_vector)     -> 3 x 4 matrix
  //   append_col(matrix, vector)         -> 4 x 3 matrix
  //   append_row(matrix, matrix)         -> 4 x 2 matrix
  //   empty matrix append (0 x 2)
  const std::string mat_app_code = R"(
data { array[3] int obs; }
parameters { vector[8] z; }
model {
  int idx = 0, n = 4;
  for (j in 1:3) { if (obs[j] == 0) idx += 1; }
  row_vector[4] ra = [1.0, 2.0, 3.0, 4.0];
  row_vector[n] rb = to_row_vector(z[idx + 1:idx + n]);
  matrix[2, 4] mrr = append_row(ra, rb);
  matrix[2, 4] w24 = [[1.0, 2.0, 3.0, 5.0], [7.0, 11.0, 13.0, 17.0]];

  vector[4] va = [2.0, 3.0, 5.0, 7.0]';
  vector[n] vb = z[idx + 1:idx + n];
  matrix[4, 2] mcv = append_col(va, vb);
  matrix[4, 2] w42 = [[1.0, 19.0], [2.0, 23.0], [3.0, 29.0], [4.0, 31.0]];

  matrix[3, 4] m34 = append_row(mrr, ra);
  matrix[4, 3] m43 = append_col(mcv, va);
  matrix[4, 2] m42 = append_row(mcv[:2, :], mcv[3:4, :]);
  matrix[0, 2] me = append_row(mcv[2:1, :], mcv[3:2, :]);

  target += sum(mrr .* w24) + sum(mcv .* w42)
          + m34[2, 3] * 37.0 + m43[4, 2] * 41.0 + m42[3, 2] * 43.0 + sum(me);
}
)";
  // z[2:5] = [0.2, 0.3, 0.4, 0.5]
  // sum(mrr .* w24) = (1+4+9+20) + (7*0.2+11*0.3+13*0.4+17*0.5) = 52.4
  // sum(mcv .* w42) = (2+6+15+28) + (19*0.2+23*0.3+29*0.4+31*0.5) = 88.8
  // m34[2, 3] * 37 = 14.8; m43[4, 2] * 41 = 20.5; m42[3, 2] * 43 = 17.2
  const double mat_app_lp = 52.4 + 88.8 + 14.8 + 20.5 + 17.2;
  const std::vector<double> mat_app_g = {0.0,
                                         7.0 + 19.0,
                                         11.0 + 23.0,
                                         13.0 + 29.0 + 37.0 + 43.0,
                                         17.0 + 31.0 + 41.0,
                                         0.0,
                                         0.0,
                                         0.0};
  for (int native = 0; native < 2; ++native) {
    if (native && !jit_available()) break;
    const std::string tag = std::string("bounded_mat_append") +
                            (native ? " (native)" : " (interp)");
    const SourceRun r = run_source("bounded_mat_append", mat_app_code,
                                   R"({"obs":[1,0,1]})", z, native != 0);
    expect_true(tag + ": " + r.error, r.error.empty());
    close(tag + ": lp", r.lp, mat_app_lp, 1e-11);
    for (size_t j = 0; j < z.size(); ++j)
      close(tag + ": grad[" + std::to_string(j) + "]", r.grad[j], mat_app_g[j],
            1e-11);
  }
  // Mismatch rejections for vector-pair matrix appends.
  const std::pair<const char*, const char*> app_fails[] = {
      {"append_row_rv_mismatch",
       "row_vector[4] ra = [1.0, 2.0, 3.0, 4.0];"
       "matrix[2, 4] m = append_row(ra, to_row_vector(z[idx + 1:idx + 3]));"
       "target += sum(m);"},
      {"append_col_v_mismatch",
       "vector[4] va = [1.0, 2.0, 3.0, 4.0]';"
       "matrix[4, 2] m = append_col(va, z[idx + 1:idx + 3]);"
       "target += sum(m);"},
  };
  for (const auto& [nm, body] : app_fails) {
    const std::string code =
        "data { array[3] int obs; }\nparameters { vector[8] z; }\nmodel {\n"
        "  int idx = 0;\n  for (j in 1:3) { if (obs[j] == 0) idx += 1; }\n  " +
        std::string(body) + "\n}\n";
    for (int native = 0; native < 2; ++native) {
      if (native && !jit_available()) break;
      const SourceRun r =
          run_source(nm, code, R"({"obs":[1,0,1]})", z, native != 0);
      expect_true(std::string(nm) + (native ? " (native)" : " (interp)") +
                      ": expected error",
                  !r.error.empty());
    }
  }

  // Size mismatch, upper-bound overflow, and lower-bound underflow rejections.
  const auto check_fail = [&](const char* nm, int init_idx, int n_val) {
    const std::string code =
        "data { array[3] int obs; }\nparameters { vector[8] z; }\nmodel {\n"
        "  vector[5] mu = rep_vector(0.5, 5);\n"
        "  int idx = " +
        std::to_string(init_idx) + ", n = " + std::to_string(n_val) +
        ";\n  for (j in 1:3) { if (obs[j] == 0) idx += 1; }\n"
        "  target += sum(mu[2:] + z[idx + 1:idx + n]);\n}\n";
    for (int native = 0; native < 2; ++native) {
      if (native && !jit_available()) break;
      const SourceRun r =
          run_source(nm, code, R"({"obs":[1,0,1]})", z, native != 0);
      expect_true(std::string(nm) + (native ? " (native)" : " (interp)") +
                      ": expected error",
                  !r.error.empty());
    }
  };
  check_fail("mismatch_n3", 0, 3);
  check_fail("oob_hi_n8", 0, 8);
  check_fail("oob_lo_neg", -2, 4);  // idx = -2 + 1 = -1 -> lo = 0 < 1
}

void test_recursive_solver_hof_source() {
  // 1. Recursive UDF calling a solver HOF (ode_rk45) lowers via CallUdf and
  //    matches finite-difference gradients on interp & JIT.
  const std::string rec_ode = R"(
functions {
  vector decay_rhs(real t, vector y, real k) {
    return -k * y;
  }
  real rec_ode_sum(int n, real y0, real k) {
    if (n <= 0)
      return y0;
    array[1] vector[1] sol = ode_rk45(decay_rhs, [y0]', 0.0, {0.2}, k);
    return sol[1, 1] + rec_ode_sum(n - 1, sol[1, 1], k);
  }
}
parameters {
  real y0;
  real k;
}
model {
  target += rec_ode_sum(3, y0, k);
}
)";
  const std::vector<double> q = {1.5, 0.7};
  const double eps = 1e-6;
  for (int native = 0; native < 2; ++native) {
    if (native && !jit_available()) break;
    const std::string tag =
        std::string("rec_ode_sum") + (native ? " (native)" : " (interp)");
    const SourceRun r =
        run_source("rec_ode_sum", rec_ode, "{}", q, native != 0);
    expect_true(tag + ": ok: " + r.error, r.error.empty());
    if (!r.error.empty()) continue;
    const double a = std::exp(-0.2 * 0.7);
    const double want = 1.5 * (a + a * a + 2.0 * a * a * a);
    close(tag + ": lp", r.lp, want, 1e-5);
    for (size_t j = 0; j < q.size(); ++j) {
      std::vector<double> qp = q, qm = q;
      qp[j] += eps;
      qm[j] -= eps;
      const SourceRun rp = run_source("rec_ode_sum", rec_ode, "{}", qp, false);
      const SourceRun rm = run_source("rec_ode_sum", rec_ode, "{}", qm, false);
      const double fd = (rp.lp - rm.lp) / (2.0 * eps);
      close(tag + ": grad[" + std::to_string(j) + "]", r.grad[j], fd, 1e-4);
    }
  }

  // 2. Self-recursive solver callback compiles (deferred on cycle) instead of
  //    failing at compile time with callback nesting limit.
  const std::string cycle_ode = R"(
functions {
  vector cyc_rhs(real t, vector y, real k) {
    return ode_rk45(cyc_rhs, y, 0.0, {0.1}, k)[1];
  }
}
parameters {
  real k;
}
model {
  if (k > 100.0)
    target += ode_rk45(cyc_rhs, [1.0]', 0.0, {0.1}, k)[1, 1];
  target += -0.5 * square(k);
}
)";
  const SourceRun rc =
      run_source("cyc_ode_deferred", cycle_ode, "{}", {0.5}, false);
  expect_true("cyc_ode_deferred: ok: " + rc.error, rc.error.empty());
  if (rc.error.empty()) {
    close("cyc_ode_deferred: lp", rc.lp, -0.125, 1e-12);
    close("cyc_ode_deferred: grad[0]", rc.grad[0], -0.5, 1e-12);
  }

  // 3. Recursive UDF calling ode_rk45 with a dynamic array[] real sliced inside
  //    the ODE RHS, plus CheckIndex + FMA-contractible arithmetic + stdlib
  //    density (lognormal_lcdf) in both model and generated quantities
  //    (write_array). Guards dynamic callback raw_dims, per-function
  //    contract_fma after recursive UDF AD, and write_array density inlining.
  const std::string rec_dyn_arr_ode = R"(
functions {
  vector arr_slice_rhs(real t, vector y, array[] real theta,
                       int n1, int n2) {
    array[n1] real p1 = theta[1:n1];
    array[n2] real p2 = theta[n1 + 1:n1 + n2];
    real rate = p1[1] * p1[2] + p2[1];
    return -rate * y;
  }
  real rec_arr_ode(int depth, array[] real params, array[] real pparams) {
    int n1 = num_elements(params);
    int n2 = num_elements(pparams);
    real base = lognormal_lcdf(1.5 | params[1], exp(params[2])) +
                params[1] * pparams[1];
    if (depth <= 0) return base;
    array[n1 + n2] real theta = append_array(params, pparams);
    array[1] vector[1] sol =
        ode_rk45(arr_slice_rhs, [1.0]', 0.0, {0.25}, theta, n1, n2);
    return base + sol[1, 1] + 0.5 * rec_arr_ode(depth - 1, params, pparams);
  }
}
parameters {
  array[2] real params;
  array[1] real pparams;
}
model {
  int d = params[1] > -1e9 ? 2 : 1;
  target += rec_arr_ode(d, params, pparams);
}
generated quantities {
  int d = params[1] > -1e9 ? 2 : 1;
  real gq_val = rec_arr_ode(d, params, pparams);
}
)";
  const std::vector<double> q3 = {0.2, -0.3, 0.4};
  double ref_lp = 0.0;
  for (int native = 0; native < 2; ++native) {
    if (native && !jit_available()) break;
    const std::string tag =
        std::string("rec_dyn_arr_ode") + (native ? " (native)" : " (interp)");
    const SourceRun r =
        run_source("rec_dyn_arr_ode", rec_dyn_arr_ode, "{}", q3, native != 0);
    expect_true(tag + ": ok: " + r.error, r.error.empty());
    if (!r.error.empty()) continue;
    if (native == 0)
      ref_lp = r.lp;
    else
      close(tag + ": interp/native lp parity", r.lp, ref_lp, 1e-12);
    for (size_t j = 0; j < q3.size(); ++j) {
      std::vector<double> qp = q3, qm = q3;
      qp[j] += eps;
      qm[j] -= eps;
      const SourceRun rp =
          run_source("rec_dyn_arr_ode", rec_dyn_arr_ode, "{}", qp, false);
      const SourceRun rm =
          run_source("rec_dyn_arr_ode", rec_dyn_arr_ode, "{}", qm, false);
      const double fd = (rp.lp - rm.lp) / (2.0 * eps);
      close(tag + ": grad[" + std::to_string(j) + "]", r.grad[j], fd, 1e-4);
    }
  }
  {
    const StancResult sr = embedded_stanc_compile(
        rec_dyn_arr_ode.c_str(), "rec_dyn_arr_ode.stan", nullptr, 0, 0);
    expect_true("rec_dyn_arr_ode wa: stanc3 ok: " + sr.error,
                sr.mir.has_value());
    if (sr.mir) {
      CompiledModel cm = compile_model(*sr.mir, DataMap::from_json("{}"), 1);
      expect_true("rec_dyn_arr_ode wa: present", cm.write_array.has_value());
      if (cm.write_array) {
        expect_true("rec_dyn_arr_ode wa: not truncated",
                    !cm.write_array->truncated.has_value());
        Executor wex(std::move(cm.write_array->program));
        for (size_t j = 0; j < q3.size(); ++j) wex.params_data()[j] = q3[j];
        wex.run_forward_only();
        const double gq_val =
            wex.value_ptr(cm.write_array->columns.back().slot)[0];
        // Primal-only RK45 in write_array uses different step sizes than
        // coupled sensitivity RK45 in model; both respect default 1e-6 tol.
        close("rec_dyn_arr_ode wa: gq_val == lp", gq_val, ref_lp, 1e-5);
      }
    }
  }
}

void test_dyn_solver_callbacks_source() {
  auto check_fd = [&](const std::string& label, const std::string& code,
                      const std::string& data_json,
                      const std::vector<double>& q, double eps = 1e-6,
                      double tol = 1e-5) {
    for (int native = 0; native < 2; ++native) {
      if (native && !jit_available()) break;
      const std::string tag = label + (native ? " (native)" : " (interp)");
      const SourceRun r = run_source(label, code, data_json, q, native != 0);
      expect_true(tag + ": ok: " + r.error, r.error.empty());
      if (!r.error.empty()) continue;
      expect_true(tag + ": finite lp", std::isfinite(r.lp));
      expect_true(tag + ": runs native", !native || r.native);
      for (size_t j = 0; j < q.size(); ++j) {
        std::vector<double> qp = q, qm = q;
        qp[j] += eps;
        qm[j] -= eps;
        const SourceRun rp = run_source(label, code, data_json, qp, false);
        const SourceRun rm = run_source(label, code, data_json, qm, false);
        expect_true(tag + ": fd+ ok: " + rp.error, rp.error.empty());
        expect_true(tag + ": fd- ok: " + rm.error, rm.error.empty());
        const double fd = (rp.lp - rm.lp) / (2.0 * eps);
        const double scale = std::max(1.0, std::fabs(fd));
        if (!(std::fabs(r.grad[j] - fd) <= tol * scale)) {
          ++failures;
          std::printf("FAIL %s: grad[%zu] got=%.12g fd=%.12g err=%.3e\n",
                      tag.c_str(), j, r.grad[j], fd, std::fabs(r.grad[j] - fd));
        }
      }
    }
  };

  // 1. ODE with dynamic matrix (kMatrixLeaf, rank 2) + dynamic vector.
  check_fd("dyn_ode_rk45",
           R"(
functions {
  vector rhs(real t, vector y, vector v, matrix M) {
    real rate = sum(v) + M[1, 1] + M[rows(M), cols(M)];
    return -rate * y;
  }
}
parameters {
  vector[3] u;
  matrix[3, 2] A;
}
model {
  int k = u[1] > 0 ? 2 : 1;
  vector[k] vk = u[1:k];
  matrix[k, 2] Mk = A[1:k, :];
  array[1] vector[1] sol = ode_rk45(rhs, [1.0]', 0.0, {0.5}, vk, Mk);
  target += sol[1, 1];
}
)",
           "{}", {0.3, -0.2, 0.5, 0.1, 0.4, -0.1, 0.2, -0.3, 0.6});

  // 2. Algebra solver (solve_newton) with dynamic vector.
  check_fd("dyn_solve_newton",
           R"(
functions {
  vector sys(vector y, vector v) {
    return [y[1] - sum(v)]';
  }
}
parameters {
  vector[3] u;
}
model {
  int k = u[1] > 0 ? 3 : 2;
  vector[k] vk = u[1:k];
  vector[1] root = solve_newton(sys, [0.0]', vk);
  target += root[1] * root[1];
}
)",
           "{}", {0.4, -0.5, 0.7});

  // 3. Quadrature (integrate_1d_gauss_kronrod) with dynamic vector.
  check_fd("dyn_integrate_1d",
           R"(
functions {
  real integrand(real x, real xc, vector v) {
    return sum(v) * x * x;
  }
}
parameters {
  vector[3] u;
}
model {
  int k = u[1] > 0 ? 2 : 3;
  vector[k] vk = u[1:k];
  target += integrate_1d_gauss_kronrod(integrand, 0.0, 1.0, vk);
}
)",
           "{}", {0.5, 0.2, -0.4});

  // 4. Laplace marginal with dynamic vector passed into ll_fun.
  check_fd("dyn_laplace_ll_fun",
           R"(
functions {
  real ll_fun(vector theta, vector v, real s) {
    real acc = 0.0;
    for (i in 1:num_elements(v)) acc += v[i];
    return -0.5 * (square(theta[1]) + square(theta[2])) + (acc + s) * theta[1];
  }
  matrix K_fun(real alpha, real beta) {
    return [[square(alpha) + beta, 0.1], [0.1, square(alpha) + beta]];
  }
}
parameters {
  vector[3] u;
  real alpha;
}
model {
  int k = u[1] > 0 ? 2 : 3;
  vector[k] vk = u[1:k];
  target += laplace_marginal(ll_fun, (vk, 0.5), 1, K_fun, (alpha, 1.0));
}
)",
           "{}", {0.3, -0.2, 0.1, 0.5});

  // 5. Active equal-endpoint quadrature with dynamic vector (zero value/grad).
  check_fd("dyn_integrate_1d_equal_endpoints",
           R"(
functions {
  real integrand(real x, real xc, vector v) {
    return sum(v) * x * x;
  }
}
parameters {
  vector[3] u;
  real a;
}
model {
  int k = u[1] > 0 ? 2 : 3;
  vector[k] vk = u[1:k];
  target += integrate_1d_gauss_kronrod(integrand, a, a, vk);
}
)",
           "{}", {0.5, 0.2, -0.4, 0.7});

  // 6. Quadrature with empty dynamic vector (0 elements, active parameter_count
  // separated from element count).
  check_fd("dyn_integrate_1d_empty_arg",
           R"(
functions {
  real integrand(real x, real xc, vector v) {
    return (num_elements(v) == 0 ? 1.0 : sum(v)) * x * x;
  }
}
parameters {
  vector[3] u;
}
model {
  int k = u[1] > 0 ? 0 : 2;
  vector[k] vk = u[1:k];
  target += integrate_1d_gauss_kronrod(integrand, 0.0, 1.0, vk);
}
)",
           "{}", {0.5, 0.2, -0.4});

  // 6b. Adjoint ODE with active dynamic vector, kMatrixLeaf matrix, and static
  // scalar callback args (interp + forced JIT + FD + static equivalent).
  const std::string dyn_adj_src = R"(
functions {
  vector rhs(real t, vector y, real s, vector v, matrix M) {
    real rate = s + sum(v) + M[1, 1] + M[rows(M), cols(M)];
    return -rate * y;
  }
}
parameters {
  real s;
  vector[3] u;
  matrix[3, 2] A;
  real y0_val;
}
model {
  int k = u[1] > 0 ? 2 : 1;
  vector[k] vk = u[1:k];
  matrix[k, 2] Mk = A[1:k, :];
  array[2] vector[1] sol = ode_adjoint_tol_ctl(
      rhs, [y0_val]', 0.0, {0.25, 0.6},
      1e-8, [1e-8]', 1e-8, [1e-8]', 1e-8, 1e-8,
      10000, 100, 1, 2, 2,
      s, vk, Mk);
  target += sol[1, 1] + 0.5 * sol[2, 1];
}
)";
  const std::vector<double> dyn_adj_q{0.2,  0.3, -0.2, 0.5, 0.1, 0.4,
                                      -0.1, 0.2, -0.3, 0.6, 1.2};
  check_fd("dyn_ode_adjoint_vec_mat", dyn_adj_src, "{}", dyn_adj_q, 1e-6, 1e-4);
  // Compare dynamic k=2 against the exact static equivalent.
  const std::string static_adj_src = R"(
functions {
  vector rhs(real t, vector y, real s, vector v, matrix M) {
    real rate = s + sum(v) + M[1, 1] + M[rows(M), cols(M)];
    return -rate * y;
  }
}
parameters {
  real s;
  vector[3] u;
  matrix[3, 2] A;
  real y0_val;
}
model {
  vector[2] vk = u[1:2];
  matrix[2, 2] Mk = A[1:2, :];
  array[2] vector[1] sol = ode_adjoint_tol_ctl(
      rhs, [y0_val]', 0.0, {0.25, 0.6},
      1e-8, [1e-8]', 1e-8, [1e-8]', 1e-8, 1e-8,
      10000, 100, 1, 2, 2,
      s, vk, Mk);
  target += sol[1, 1] + 0.5 * sol[2, 1];
}
)";
  {
    const SourceRun rd = run_source("dyn_ode_adjoint_cmp_dyn", dyn_adj_src,
                                    "{}", dyn_adj_q, jit_available());
    const SourceRun rs = run_source("dyn_ode_adjoint_cmp_static",
                                    static_adj_src, "{}", dyn_adj_q, false);
    expect_true("dyn_ode_adjoint static cmp ok: " + rd.error + rs.error,
                rd.error.empty() && rs.error.empty());
    if (rd.error.empty() && rs.error.empty()) {
      expect_true("dyn_ode_adjoint lp == static",
                  std::fabs(rd.lp - rs.lp) <= 1e-9);
      for (size_t j = 0; j < dyn_adj_q.size(); ++j)
        expect_true(
            "dyn_ode_adjoint grad == static [" + std::to_string(j) + "]",
            std::fabs(rd.grad[j] - rs.grad[j]) <= 1e-8);
    }
  }

  // 6c. Adjoint ODE with runtime-sized data-only / integer-only dynamic array
  // args (constructed from runtime condition so they do not constant-fold).
  {
    const std::string dyn_int_data_src = R"(
functions {
  vector rhs(real t, vector y, real theta, array[] int idx, array[] real w) {
    real rate = theta;
    for (i in 1:size(idx)) rate += w[idx[i]];
    return -rate * y;
  }
}
data {
  array[3] int idx_all;
  array[3] real w_all;
}
parameters {
  real theta;
  real y0_val;
}
model {
  int k = 1;
  while (k < 2 && y0_val > 1.0) {
    k += 1;
  }
  array[k] int idx = idx_all[1:k];
  array[1] vector[1] sol = ode_adjoint_tol_ctl(
      rhs, [y0_val]', 0.0, {0.5},
      1e-8, [1e-8]', 1e-8, [1e-8]', 1e-8, 1e-8,
      10000, 100, 1, 2, 2,
      theta, idx, w_all[1:(k + 1)]);
  target += sol[1, 1];
}
)";
    const std::string dyn_int_data_json =
        R"({"idx_all": [1, 3, 2], "w_all": [0.2, 0.5, 0.3]})";
    {
      const StancResult sr = embedded_stanc_compile(
          dyn_int_data_src.c_str(), "dyn_ode_adjoint_int_data.stan", nullptr, 0,
          0);
      expect_true("dyn_ode_adjoint_int_data stanc3: " + sr.error,
                  sr.mir.has_value());
      if (sr.mir) {
        CompiledModel cm =
            compile_model(*sr.mir, DataMap::from_json(dyn_int_data_json), 1);
        const KernelSite* site = nullptr;
        for (const KernelSite& s : cm.program.program->module->sites)
          if (s.opcode == OP_ODE_ADJOINT) site = &s;
        expect_true("dyn_ode_adjoint_int_data has OP_ODE_ADJOINT site",
                    site != nullptr);
        if (site) {
          const auto* spec =
              static_cast<const OdeAdjointSpec*>(site->udata.get());
          expect_true("dyn_ode_adjoint_int_data has prog",
                      spec && spec->prog != nullptr);
          if (spec && spec->prog) {
            const auto& dargs = spec->prog->callback.dyn_args;
            expect_true("dyn_ode_adjoint_int_data dyn_args size == 2 (got " +
                            std::to_string(dargs.size()) + ")",
                        dargs.size() == 2);
            if (dargs.size() == 2) {
              expect_true(
                  "dyn_ode_adjoint_int_data dyn_args inactive int+real "
                  "(0: act=" +
                      std::to_string(dargs[0].active) +
                      " int=" + std::to_string(dargs[0].is_int) +
                      ", 1: act=" + std::to_string(dargs[1].active) +
                      " int=" + std::to_string(dargs[1].is_int) + ")",
                  !dargs[0].active && dargs[0].is_int && !dargs[1].active &&
                      !dargs[1].is_int);
            }
          }
        }
      }
    }
    check_fd("dyn_ode_adjoint_int_data_k2", dyn_int_data_src, dyn_int_data_json,
             {0.4, 1.5}, 1e-6, 1e-4);
    check_fd("dyn_ode_adjoint_int_data_k1", dyn_int_data_src, dyn_int_data_json,
             {0.4, 0.5}, 1e-6, 1e-4);
    // Exact closed-form check confirms runtime-varying idx and w contents.
    const SourceRun r2 =
        run_source("dyn_ode_adjoint_int_data_k2_val", dyn_int_data_src,
                   dyn_int_data_json, {0.4, 1.5}, jit_available());
    const SourceRun r1 =
        run_source("dyn_ode_adjoint_int_data_k1_val", dyn_int_data_src,
                   dyn_int_data_json, {0.4, 0.5}, jit_available());
    const double exact_k2 = 1.5 * std::exp(-(0.4 + 0.2 + 0.3) * 0.5);
    const double exact_k1 = 0.5 * std::exp(-(0.4 + 0.2) * 0.5);
    expect_true("dyn_ode_adjoint_int_data k=2 exact lp",
                r2.error.empty() && std::fabs(r2.lp - exact_k2) <= 1e-7);
    expect_true("dyn_ode_adjoint_int_data k=1 exact lp",
                r1.error.empty() && std::fabs(r1.lp - exact_k1) <= 1e-7);
  }

  // 6d. Adjoint ODE with empty dynamic vector (0 elements at u[1] > 0).
  const std::string dyn_adj_empty_src = R"(
functions {
  vector rhs(real t, vector y, vector v) {
    real rate = num_elements(v) == 0 ? 0.5 : sum(v);
    return -rate * y;
  }
}
parameters {
  vector[3] u;
  real y0_val;
}
model {
  int k = u[1] > 0 ? 0 : 2;
  vector[k] vk = u[1:k];
  array[1] vector[1] sol = ode_adjoint_tol_ctl(
      rhs, [y0_val]', 0.0, {0.4},
      1e-8, [1e-8]', 1e-8, [1e-8]', 1e-8, 1e-8,
      10000, 100, 1, 2, 2,
      vk);
  target += sol[1, 1];
}
)";
  check_fd("dyn_ode_adjoint_empty_0", dyn_adj_empty_src, "{}",
           {0.5, 0.2, -0.4, 1.1}, 1e-6, 1e-4);
  check_fd("dyn_ode_adjoint_empty_2", dyn_adj_empty_src, "{}",
           {-0.5, 0.6, -0.1, 1.1}, 1e-6, 1e-4);

  // 6e. Adjoint ODE with numerically shape-dependent dynamic matrix RHS
  // (1x2 vs 2x1, identical flat elements) plus a direct-kernel
  // forward(A) -> forward(B) -> backward(A) test on the same KernelState to
  // directly exercise the dyn_hdr_ check in DirectAdjoint::holds().
  {
    const std::string shape_src = R"(
functions {
  vector rhs(real t, vector y, matrix M) {
    real off = rows(M) == 1 ? 0.7 * M[1, 2] : 1.5 * M[2, 1];
    real rate = 0.2 * M[1, 1] + off;
    return -rate * y;
  }
}
parameters {
  matrix[2, 2] A;
}
model {
  int nr = A[1, 1] > 0.0 ? 1 : 2;
  int nc = 3 - nr;
  matrix[nr, nc] M = A[1:nr, 1:nc];
  array[1] vector[1] sol = ode_adjoint_tol_ctl(
      rhs, [1.0]', 0.0, {0.4},
      1e-8, [1e-8]', 1e-8, [1e-8]', 1e-8, 1e-8,
      10000, 100, 1, 2, 2,
      M);
  target += sol[1, 1];
}
)";
    check_fd("dyn_ode_adjoint_shape_1x2", shape_src, "{}", {0.4, 0.2, 0.8, 0.5},
             1e-6, 1e-4);
    check_fd("dyn_ode_adjoint_shape_2x1", shape_src, "{}",
             {-0.4, 0.8, 0.2, 0.5}, 1e-6, 1e-4);
    const StancResult sr = embedded_stanc_compile(
        shape_src.c_str(), "dyn_ode_adjoint_shape_direct.stan", nullptr, 0, 0);
    expect_true("dyn_ode_adjoint_shape_direct stanc3: " + sr.error,
                sr.mir.has_value());
    if (sr.mir) {
      CompiledModel cm = compile_model(*sr.mir, DataMap::from_json("{}"), 1);
      const KernelSite* site = nullptr;
      for (const KernelSite& s : cm.program.program->module->sites)
        if (s.opcode == OP_ODE_ADJOINT) site = &s;
      const Kernel* k = find_kernel(OP_ODE_ADJOINT);
      expect_true("dyn_ode_adjoint_shape_direct site & kernel",
                  site != nullptr && k != nullptr);
      if (site && k) {
        const auto* spec =
            static_cast<const OdeAdjointSpec*>(site->udata.get());
        expect_true(
            "dyn_ode_adjoint_shape_direct has dynamic matrix arg",
            spec && spec->prog && !spec->prog->callback.dyn_args.empty());
        const KernelShape shape = kernel_shape(*site);
        auto make_ctx = [&](std::vector<double>& y0, std::vector<double>& t0,
                            std::vector<double>& ts, std::vector<double>& th,
                            std::vector<double>& out,
                            std::vector<double>& out_adj,
                            std::vector<double>& th_adj, KernelState* st) {
          KernelCtx ctx;
          ctx.n_in = 4;
          ctx.variant = site->variant;
          ctx.udata = site->udata.get();
          ctx.state = st;
          ctx.in[0] = Desc{y0.data(), (int64_t)y0.size()};
          ctx.in[1] = Desc{t0.data(), (int64_t)t0.size()};
          ctx.in[2] = Desc{ts.data(), (int64_t)ts.size()};
          ctx.in[3] = Desc{th.data(), (int64_t)th.size()};
          ctx.in_adj[3] = Desc{th_adj.data(), (int64_t)th_adj.size()};
          ctx.out = Desc{out.data(), (int64_t)out.size()};
          ctx.out_adj_vec = Desc{out_adj.data(), (int64_t)out_adj.size()};
          return ctx;
        };
        std::vector<double> y0{1.0}, t0{0.0}, ts{0.4}, w{1.0};
        std::vector<double> th_a{1.0, 2.0, 0.4, 0.8};  // 1x2, flat [0.4, 0.8]
        std::vector<double> th_b{2.0, 1.0, 0.4, 0.8};  // 2x1, flat [0.4, 0.8]
        std::vector<double> out_a(1), out_b(1), out_ref(1);
        std::vector<double> adj_a(4, 0.0), adj_ref(4, 0.0), adj_b(4, 0.0);
        // Reference: clean forward(A) -> backward(A) on its own state.
        std::unique_ptr<KernelState> st_ref(k->make_state(shape));
        KernelCtx ctx_ref =
            make_ctx(y0, t0, ts, th_a, out_ref, w, adj_ref, st_ref.get());
        k->forward(ctx_ref);
        k->backward(ctx_ref);
        // Interleaved: forward(A) -> forward(B) -> backward(A) on one state.
        std::unique_ptr<KernelState> st(k->make_state(shape));
        KernelCtx ctx_a = make_ctx(y0, t0, ts, th_a, out_a, w, adj_a, st.get());
        KernelCtx ctx_b = make_ctx(y0, t0, ts, th_b, out_b, w, adj_b, st.get());
        k->forward(ctx_a);
        k->forward(ctx_b);
        expect_true("dyn_ode_adjoint_shape_direct A != B",
                    std::fabs(out_a[0] - out_b[0]) > 1e-2);
        k->backward(ctx_a);
        expect_true("dyn_ode_adjoint_shape_direct hdr untouched",
                    adj_a[0] == 0.0 && adj_a[1] == 0.0);
        expect_true("dyn_ode_adjoint_shape_direct value matches ref",
                    std::fabs(out_a[0] - out_ref[0]) == 0.0);
        for (size_t j = 0; j < 4; ++j)
          expect_true("dyn_ode_adjoint_shape_direct adj[" + std::to_string(j) +
                          "] matches ref",
                      adj_a[j] == adj_ref[j]);
      }
    }
  }

  // 6f. Exception unwinding & recovery on the same Executor / KernelState
  // (callback reject inside CVodeF -> release(), post-forward reject ->
  // discard_pending(), then clean recovery with matching lp/grad).
  {
    const std::string throw_src = R"(
functions {
  vector rhs(real t, vector y, vector v) {
    if (v[1] < 0.0) reject("bad v[1]");
    return -sum(v) * y;
  }
}
parameters {
  vector[2] u;
}
model {
  int k = u[2] > 0 ? 2 : 1;
  vector[k] vk = u[1:k];
  array[1] vector[1] sol = ode_adjoint_tol_ctl(
      rhs, [1.0]', 0.0, {0.3},
      1e-8, [1e-8]', 1e-8, [1e-8]', 1e-8, 1e-8,
      10000, 100, 1, 2, 2,
      vk);
  if (u[1] > 10.0) reject("after forward");
  target += sol[1, 1];
}
)";
    const SourceRun ref = run_source("dyn_ode_adjoint_throw_ref", throw_src,
                                     "{}", {0.3, 0.5}, false);
    expect_true("dyn_ode_adjoint ref ok: " + ref.error,
                ref.error.empty() && std::isfinite(ref.lp));
    auto check_same_exec = [&](bool native, const std::string& tag) {
      const char* keys[] = {"STANLI_DISABLE_JIT", "STANLI_JIT_FORCE",
                            "STANLI_JIT_SYNC"};
      std::optional<std::string> saved[3];
      for (int k = 0; k < 3; ++k)
        if (const char* v = std::getenv(keys[k])) saved[k] = v;
      if (native) {
        test_unsetenv("STANLI_DISABLE_JIT");
        test_setenv("STANLI_JIT_FORCE", "1");
        test_setenv("STANLI_JIT_SYNC", "1");
      } else {
        test_setenv("STANLI_DISABLE_JIT", "1");
      }
      auto restore_env = [&] {
        for (int k = 0; k < 3; ++k)
          if (saved[k])
            test_setenv(keys[k], saved[k]->c_str());
          else
            test_unsetenv(keys[k]);
      };
      try {
        const StancResult sr = embedded_stanc_compile(
            throw_src.c_str(), (tag + ".stan").c_str(), nullptr, 0, 0);
        if (!sr.mir) throw std::runtime_error(tag + ": stanc3: " + sr.error);
        CompiledModel cm = compile_model(*sr.mir, DataMap::from_json("{}"), 1);
        Executor ex(std::move(cm.program));
        std::vector<double> g(2, 0.0);
        // 1) Throw inside rhs during forward CVodeF (tests release()).
        ex.params_data()[0] = -0.5;
        ex.params_data()[1] = 0.5;
        bool threw_rhs = false;
        try {
          (void)ex.gradient(g.data());
        } catch (const std::domain_error&) {
          threw_rhs = true;
        }
        expect_true(tag + " rhs reject threw", threw_rhs);
        // 2) Throw after forward succeeded (tests discard_pending()).
        ex.params_data()[0] = 11.0;
        ex.params_data()[1] = -0.5;
        bool threw_after = false;
        try {
          (void)ex.gradient(g.data());
        } catch (const std::domain_error&) {
          threw_after = true;
        }
        expect_true(tag + " post-forward reject threw", threw_after);
        // 3) Clean recovery on the exact same Executor/KernelState.
        ex.params_data()[0] = 0.3;
        ex.params_data()[1] = 0.5;
        std::fill(g.begin(), g.end(), 0.0);
        const double lp = ex.gradient(g.data());
        expect_true(tag + ": runs native", !native || ex.runs_native());
        expect_true(tag + " recovery lp matches ref",
                    std::fabs(lp - ref.lp) <= 1e-9);
        for (size_t j = 0; j < 2; ++j)
          expect_true(tag + " recovery grad[" + std::to_string(j) + "] matches",
                      std::fabs(g[j] - ref.grad[j]) <= 1e-8);
        restore_env();
      } catch (...) {
        restore_env();
        throw;
      }
    };
    check_same_exec(false, "dyn_ode_adjoint_throw_interp");
    if (jit_available()) check_same_exec(true, "dyn_ode_adjoint_throw_jit");
  }

  // 7. Laplace marginal with integer-only dynamic argument buffer preserved.
  check_fd("dyn_laplace_int_only_arg",
           R"(
functions {
  real ll_fun(vector theta, array[] int idx) {
    real acc = 0.0;
    for (i in 1:size(idx)) acc += theta[idx[i]];
    return -0.5 * (square(theta[1]) + square(theta[2])) + acc;
  }
  matrix K_fun(real alpha) {
    return [[square(alpha) + 0.5, 0.1], [0.1, square(alpha) + 0.5]];
  }
}
data {
  int n;
  array[n] int idx;
}
parameters {
  real alpha;
}
model {
  target += laplace_marginal(ll_fun, (idx, ), 1, K_fun, (alpha, ));
}
)",
           R"({"n":2,"idx":[1,2]})", {0.5});
}

void test_bounded_rowvec_vec_matmul_source() {
  const std::string code = R"(
parameters {
  vector[5] u;
  real c;
}
model {
  int k = 0;
  if (c > 0)
    k = 3;
  else
    k = 2;
  row_vector[k] a = rep_row_vector(2.0, k);
  vector[k] b = u[1:k];
  real z = a * b;
  target += z;
}
)";
  const std::vector<double> q = {1.0, 2.0, 4.0, 8.0, 16.0, 1.0};
  for (int native = 0; native < 2; ++native) {
    if (native && !jit_available()) break;
    const std::string tag = std::string("bounded_rowvec_vec_matmul") +
                            (native ? " (native)" : " (interp)");
    const SourceRun r =
        run_source("bounded_rowvec_vec_matmul", code, "{}", q, native != 0);
    expect_true(tag + ": ok: " + r.error, r.error.empty());
    close(tag + ": lp", r.lp, 14.0, 1e-12);
    for (size_t j = 0; j < 5; ++j)
      close(tag + ": grad[" + std::to_string(j) + "]", r.grad[j],
            j < 3 ? 2.0 : 0.0, 1e-12);
  }
}

void test_parity_builtins_source() {
  const std::string code = R"(
data {
  int<lower=0> N;
  array[N] int r;
  array[N] int c;
  int a;
  int b;
}
parameters {
  matrix[3, 3] M;
}
model {
  matrix[3, 3] S = symmetrize_from_lower_tri(M);
  matrix[3, 3] W = [[1.0, 2.0, 3.0],
                    [5.0, 7.0, 11.0],
                    [13.0, 17.0, 19.0]];
  target += sum(W .* S);
  vector[N] z = zip_index(M, r, c);
  for (i in 1:N) target += (i + 0.5) * z[i];
  target += modulus(a, b) + modulus(-7, 3) + modulus(12, 4);
}
generated quantities {
  matrix[2, 2] Mu = [[0.1, -0.2], [0.3, 0.4]];
  matrix[2, 2] Om = [[2.0, 0.3], [0.3, 1.5]];
  matrix[2, 2] draw_mn = matrix_normal_prec_rng(Mu, Om, Om);
  vector[2] draw_mvn = multi_normal_prec_rng([0.5, -0.5]', Om);
}
)";
  const std::vector<double> q = {1.0, 2.0,   3.0,   100.0, 4.0,
                                 5.0, 200.0, 300.0, 6.0};
  const double want_lp =
      (1.0 * 1.0 + 2.0 * 2.0 + 3.0 * 3.0 + 5.0 * 2.0 + 7.0 * 4.0 + 11.0 * 5.0 +
       13.0 * 3.0 + 17.0 * 5.0 + 19.0 * 6.0) +
      (1.5 * 100.0 + 2.5 * 3.0 + 3.5 * 4.0 + 4.5 * 3.0) + (2.0 - 1.0 + 0.0);
  const std::vector<double> want_grad = {1.0,  7.0, 23.0, 1.5, 10.5,
                                         28.0, 0.0, 0.0,  19.0};
  for (int native = 0; native < 2; ++native) {
    if (native && !jit_available()) break;
    const std::string tag =
        std::string("parity_builtins") + (native ? " (native)" : " (interp)");
    const SourceRun r = run_source(
        "parity_builtins", code,
        R"({"N":4,"r":[1,3,2,3],"c":[2,1,2,1],"a":17,"b":5})", q, native != 0);
    expect_true(tag + ": ok: " + r.error, r.error.empty());
    close(tag + ": lp", r.lp, want_lp, 1e-12);
    for (size_t j = 0; j < want_grad.size(); ++j)
      close(tag + ": grad[" + std::to_string(j) + "]", r.grad[j], want_grad[j],
            1e-12);
    const SourceRun empty =
        run_source("parity_builtins_empty", code,
                   R"({"N":0,"r":[],"c":[],"a":17,"b":5})", q, native != 0);
    expect_true(tag + " empty: ok: " + empty.error, empty.error.empty());
    const SourceRun oob_r =
        run_source("parity_builtins_oob_r", code,
                   R"({"N":1,"r":[4],"c":[1],"a":17,"b":5})", q, native != 0);
    expect_true(tag + " oob_r rejects", !oob_r.error.empty());
    const SourceRun oob_c =
        run_source("parity_builtins_oob_c", code,
                   R"({"N":1,"r":[1],"c":[0],"a":17,"b":5})", q, native != 0);
    expect_true(tag + " oob_c rejects", !oob_c.error.empty());
    const SourceRun mod0 =
        run_source("parity_builtins_mod0", code,
                   R"({"N":0,"r":[],"c":[],"a":5,"b":0})", q, native != 0);
    expect_true(tag + " mod0 rejects", !mod0.error.empty());
  }
  const SourceRun mm = run_source(
      "parity_builtins_mm",
      "data { array[2] int r; array[3] int c; } parameters { matrix[2,2] M; } "
      "model { target += sum(zip_index(M, r, c)); }",
      R"({"r":[1,2],"c":[1,2,1]})", {1, 2, 3, 4}, false);
  expect_true("parity_builtins zip_index mismatch rejects", !mm.error.empty());
  bool ns_rejected = false;
  try {
    const SourceRun ns =
        run_source("parity_builtins_ns",
                   "parameters { matrix[2,3] M; } model { target += "
                   "sum(symmetrize_from_lower_tri(M)); }",
                   "{}", {1, 2, 3, 4, 5, 6}, false);
    ns_rejected = !ns.error.empty();
  } catch (const std::exception&) {
    ns_rejected = true;
  }
  expect_true("parity_builtins non-square symmetrize rejects", ns_rejected);
  const SourceRun z0 =
      run_source("parity_builtins_z0",
                 "parameters { matrix[0,0] M; } model { target += "
                 "sum(symmetrize_from_lower_tri(M)); }",
                 "{}", {}, false);
  expect_true("parity_builtins 0x0 symmetrize ok: " + z0.error,
              z0.error.empty());
}

void test_dyn_bspline_and_filter_regressions_source() {
  // 1. Recursive Cox-de Boor B-spline UDF with early `return b_spline;` inside
  //    `if (order == 1)` (regression for missing kResult dyn_filler SIGBUS),
  //    plus specialization-inlining when `order` is static inside a rolled loop
  //    (zero CallUdf ops, matching the non-early-return form on interp & JIT).
  auto make_bspline = [](bool early_return) {
    return std::string(R"(
functions {
  vector build_b_spline(vector t, vector ext_knots, int ind, int order) {
    int n = num_elements(t);
    vector[n] b_spline;
    vector[n] w1 = rep_vector(0.0, n);
    vector[n] w2 = rep_vector(0.0, n);
    if (order == 1) {
      for (i in 1:n) {
        b_spline[i] = (ext_knots[ind] <= t[i]) && (t[i] < ext_knots[ind + 1]);
      }
)") + (early_return ? "      return b_spline;\n" : "") +
           R"(
    } else {
      if (ext_knots[ind] != ext_knots[ind + order - 1]) {
        w1 = (t - ext_knots[ind]) / (ext_knots[ind + order - 1] - ext_knots[ind]);
      }
      if (ext_knots[ind + 1] != ext_knots[ind + order]) {
        w2 = 1.0
             - (t - ext_knots[ind + 1])
               / (ext_knots[ind + order] - ext_knots[ind + 1]);
      }
      b_spline = w1 .* build_b_spline(t, ext_knots, ind, order - 1)
                 + w2 .* build_b_spline(t, ext_knots, ind + 1, order - 1);
    }
    return b_spline;
  }
}
data {
  int<lower=1> N;
  int<lower=1> K_int;
  int<lower=1> spline_degree;
  vector[N] X;
  vector[N] Y;
  real x_min;
  real x_max;
}
transformed data {
  int num_knots = K_int + 2;
  int num_basis = num_knots + spline_degree - 1;
  real span = x_max - x_min;
}
parameters {
  simplex[K_int + 1] knot_gaps;
  vector[num_basis] a;
  real<lower=0> sigma;
}
transformed parameters {
  vector[num_knots] knots;
  knots[1] = x_min;
  for (k in 1:K_int) {
    knots[k + 1] = knots[k] + span * knot_gaps[k];
  }
  knots[num_knots] = x_max;
  vector[2 * spline_degree + num_knots] ext_knots = append_row(
      append_row(rep_vector(x_min, spline_degree), knots),
      rep_vector(x_max, spline_degree));
  matrix[N, num_basis] B;
  for (ind in 1:num_basis) {
    B[:, ind] = build_b_spline(X, ext_knots, ind, spline_degree + 1);
  }
  B[N, num_basis] = 1.0;
  vector[N] Y_hat = B * a;
}
model {
  knot_gaps ~ dirichlet(rep_vector(10.0, K_int + 1));
  a ~ normal(0, 2);
  sigma ~ exponential(1);
  Y ~ normal(Y_hat, sigma);
}
)";
  };
  // Case 1a: spline_degree = 2 (within speculative-inline budget -> 0 CallUdf).
  const std::string bs_data_d2 = R"({
    "N": 12,
    "K_int": 2,
    "spline_degree": 2,
    "X": [0.0, 0.09, 0.18, 0.27, 0.36, 0.45, 0.55, 0.64, 0.73, 0.82, 0.91, 1.0],
    "Y": [0.1, 0.3, 0.5, 0.6, 0.4, 0.2, -0.1, -0.3, -0.2, 0.1, 0.4, 0.5],
    "x_min": 0.0,
    "x_max": 1.0
  })";
  const std::string bs_early = make_bspline(true);
  const std::string bs_plain = make_bspline(false);
  const std::vector<double> bs_q_d2 = {0.1,  -0.2, 0.15, -0.1,
                                       0.25, -0.3, 0.05, 0.4};
  {
    const StancResult sr = embedded_stanc_compile(
        bs_early.c_str(), "bspline_early_ir.stan", nullptr, 0, 0);
    expect_true("bspline_early stanc3: " + sr.error, sr.mir.has_value());
    if (sr.mir) {
      CompiledModel cm =
          compile_model(*sr.mir, DataMap::from_json(bs_data_d2), 1);
      const Module& m = *cm.program.program->module;
      int call_udfs = 0;
      for (uint32_t oi = 0; oi < m.num_ops(); ++oi)
        if (m.op(OpId{oi}).kind == OpKind::CallUdf) ++call_udfs;
      expect_eq("bspline_early d2 specialized without CallUdf", call_udfs, 0);
    }
  }
  // Case 1b: spline_degree = 3 (exceeds 512-op inline budget -> CallUdf
  // fallback with early return; verifies dyn_filler prevents SIGBUS).
  const std::string bs_data = R"({
    "N": 12,
    "K_int": 2,
    "spline_degree": 3,
    "X": [0.0, 0.09, 0.18, 0.27, 0.36, 0.45, 0.55, 0.64, 0.73, 0.82, 0.91, 1.0],
    "Y": [0.1, 0.3, 0.5, 0.6, 0.4, 0.2, -0.1, -0.3, -0.2, 0.1, 0.4, 0.5],
    "x_min": 0.0,
    "x_max": 1.0
  })";
  const std::vector<double> bs_q = {0.1,  -0.2, 0.15, -0.1, 0.25,
                                    -0.3, 0.05, 0.4,  -0.2};
  for (const auto& [label, bdata, bq] :
       std::vector<std::tuple<std::string, std::string, std::vector<double>>>{
           {"d2", bs_data_d2, bs_q_d2}, {"d3", bs_data, bs_q}}) {
    const SourceRun ref = run_source(("bspline_plain_" + label).c_str(),
                                     bs_plain, bdata, bq, false);
    expect_true("bspline_plain_" + label + " ok: " + ref.error,
                ref.error.empty());
    for (int native = 0; native < 2; ++native) {
      if (native && !jit_available()) break;
      const std::string tag =
          "bspline_early_" + label + (native ? " (native)" : " (interp)");
      const SourceRun r =
          run_source(tag.c_str(), bs_early, bdata, bq, native != 0);
      expect_true(tag + " ok: " + r.error, r.error.empty());
      close(tag + " lp", r.lp, ref.lp, 1e-12);
      expect_eq(tag + " grad size", (int)r.grad.size(), (int)ref.grad.size());
      for (size_t j = 0; j < ref.grad.size(); ++j)
        close(tag + " grad[" + std::to_string(j) + "]", r.grad[j], ref.grad[j],
              1e-12);
    }
  }

  // 2. Parameter-dependent integer filter loop feeding dynamic slices
  //    `keep_lo[1:nlo]` / `X[keep_lo[1:nlo]]`:
  //    - stays rolled (not exploded into N unrolled Ifs)
  //    - coalesces DynStore storage roots and uses kDynStorePullFromCell +
  //      DynZeroSlot instead of O(N^2) DynSkipIdx
  //    - matches interp, native JIT, and finite-difference gradients across
  //      interior splits and empty-branch boundaries (nlo == 0 / nk == 0).
  const std::string filter_src = R"(
data {
  int<lower=1> N;
  int<lower=1> P;
  matrix[N, P] X;
  vector[N] z;
  vector[N] y;
}
parameters {
  real alpha;
  vector[P] beta;
  real gamma;
  real<lower=-1.0, upper=1.0> tau;
  real<lower=0> sigma;
}
model {
  alpha ~ normal(0, 2);
  beta ~ normal(0, 1);
  gamma ~ normal(0, 2);
  tau ~ normal(0, 0.5);
  sigma ~ exponential(1);
  array[N] int keep_hi;
  array[N] int keep_lo;
  int nk = 0;
  int nlo = 0;
  for (i in 1:N) {
    if (z[i] > tau) {
      nk += 1;
      keep_hi[nk] = i;
    } else {
      nlo += 1;
      keep_lo[nlo] = i;
    }
  }
  if (nlo > 0) {
    vector[nlo] mu_lo = alpha + X[keep_lo[1:nlo]] * beta;
    target += normal_lpdf(y[keep_lo[1:nlo]] | mu_lo, sigma);
  }
  if (nk > 0) {
    vector[nk] z_hi = z[keep_hi[1:nk]];
    vector[nk] mu_hi = alpha + X[keep_hi[1:nk]] * beta + gamma * (z_hi - tau);
    target += normal_lpdf(y[keep_hi[1:nk]] | mu_hi, sigma);
  }
}
)";
  constexpr int kFilterN = 80;
  std::string filter_json = "{\"N\":80,\"P\":2,\"X\":[";
  for (int i = 0; i < kFilterN; ++i) {
    if (i) filter_json += ",";
    const double x0 = -1.0 + 2.0 * i / (kFilterN - 1);
    const double x1 = std::sin(0.3 * i);
    filter_json += "[" + std::to_string(x0) + "," + std::to_string(x1) + "]";
  }
  filter_json += "],\"z\":[";
  for (int i = 0; i < kFilterN; ++i) {
    if (i) filter_json += ",";
    filter_json += std::to_string(-0.8 + 1.6 * i / (kFilterN - 1));
  }
  filter_json += "],\"y\":[";
  for (int i = 0; i < kFilterN; ++i) {
    if (i) filter_json += ",";
    filter_json += std::to_string(0.25 * std::cos(0.2 * i) - 0.1 * (i % 5));
  }
  filter_json += "]}";
  {
    const StancResult sr = embedded_stanc_compile(
        filter_src.c_str(), "dyn_filter_ir.stan", nullptr, 0, 0);
    expect_true("dyn_filter stanc3: " + sr.error, sr.mir.has_value());
    if (sr.mir) {
      CompiledModel cm =
          compile_model(*sr.mir, DataMap::from_json(filter_json), 1);
      const Module& m = *cm.program.program->module;
      auto root_of = [&](ValueId v) {
        uint32_t r = v.v;
        while (r < m.storage_of.size() && m.storage_of[r] != r)
          r = m.storage_of[r];
        return r;
      };
      int n_if = 0, n_ds = 0, n_ds_same_root = 0, n_ds_act = 0;
      int n_pull_cell = 0, n_zero = 0, n_skip = 0;
      const auto& fn1 = m.functions[1];
      auto walk = [&](auto&& self, RegionId r) -> void {
        for (OpId oi : m.region(r).ops) {
          const ir::Op op = m.op(oi);
          if (op.kind == OpKind::If) ++n_if;
          if (op.kind == OpKind::DynStore) {
            ++n_ds;
            if (root_of(m.in(op, 0)) == root_of(m.out(op, 0))) ++n_ds_same_root;
            const ValueId ov = m.out(op, 0);
            if (ov.v < fn1.val_to_adj_cell.size() &&
                fn1.val_to_adj_cell[ov.v] != kNone)
              ++n_ds_act;
          }
          if (op.kind == OpKind::AdjAccum) {
            const AdjMode dm = static_cast<AdjMode>(op.sub);
            if (dm == AdjMode::DynStorePull &&
                (op.law & ir::kDynStorePullFromCell))
              ++n_pull_cell;
            if (dm == AdjMode::DynZeroSlot) ++n_zero;
            if (dm == AdjMode::DynSkipIdx) ++n_skip;
          }
          for (int k = 0; k < op.n_regions; ++k) self(self, op.region_id(k));
        }
      };
      walk(walk, m.functions[1].body);
      expect_true("dyn_filter loop stayed rolled (n_if < 120)", n_if < 120);
      expect_true("dyn_filter has DynStores", n_ds > 0);
      expect_eq("dyn_filter all DynStores coalesced", n_ds_same_root, n_ds);
      // When 1D dynamic fusion eliminates all active intermediate DynStores,
      // no DynStorePullFromCell/DynZeroSlot ops are needed; otherwise both
      // must be present.
      expect_true(
          "dyn_filter uses DynStorePullFromCell + DynZeroSlot (or fused away)",
          n_ds_act == 0 || (n_pull_cell > 0 && n_zero > 0));
      expect_eq("dyn_filter zero DynSkipIdx copies", n_skip, 0);
    }
  }
  const std::vector<std::vector<double>> filter_pts = {
      {0.1, 0.2, -0.3, 0.4, 0.05, 0.1},  // interior split
      {0.1, 0.2, -0.3, 0.4, -3.0,
       0.1},                            // tanh(-3) ~= -0.995 < -0.8 -> nlo == 0
      {0.1, 0.2, -0.3, 0.4, 3.0, 0.1},  // tanh(+3) ~= +0.995 > +0.8 -> nk == 0
  };
  // Verify the empty-branch sentinel directly via a companion model so the
  // test cannot silently stay on the interior branch.
  const std::string filter_flag_src =
      filter_src.substr(0, filter_src.rfind('}')) +
      "  if (nlo == 0) target += 1000.0;\n"
      "  if (nk == 0) target += 2000.0;\n"
      "}\n";
  {
    const SourceRun r_int = run_source("dyn_filter_flag_int", filter_flag_src,
                                       filter_json, filter_pts[0], false);
    const SourceRun r_int_base = run_source("dyn_filter_base_int", filter_src,
                                            filter_json, filter_pts[0], false);
    close("dyn_filter interior hits neither empty branch",
          r_int.lp - r_int_base.lp, 0.0, 1e-12);
    const SourceRun r_nlo0 = run_source("dyn_filter_flag_nlo0", filter_flag_src,
                                        filter_json, filter_pts[1], false);
    const SourceRun r_nlo0_base = run_source("dyn_filter_base_nlo0", filter_src,
                                             filter_json, filter_pts[1], false);
    close("dyn_filter tau=-3 truly hits nlo==0", r_nlo0.lp - r_nlo0_base.lp,
          1000.0, 1e-12);
    const SourceRun r_nk0 = run_source("dyn_filter_flag_nk0", filter_flag_src,
                                       filter_json, filter_pts[2], false);
    const SourceRun r_nk0_base = run_source("dyn_filter_base_nk0", filter_src,
                                            filter_json, filter_pts[2], false);
    close("dyn_filter tau=+3 truly hits nk==0", r_nk0.lp - r_nk0_base.lp,
          2000.0, 1e-12);
  }
  for (size_t pi = 0; pi < filter_pts.size(); ++pi) {
    const std::string tag = "dyn_filter_pt" + std::to_string(pi);
    const SourceRun ri =
        run_source(tag.c_str(), filter_src, filter_json, filter_pts[pi], false);
    expect_true(tag + " interp ok: " + ri.error, ri.error.empty());
    if (jit_available()) {
      const SourceRun rj = run_source(tag.c_str(), filter_src, filter_json,
                                      filter_pts[pi], true);
      expect_true(tag + " jit ok: " + rj.error, rj.error.empty());
      close(tag + " jit lp", rj.lp, ri.lp, 1e-12);
      for (size_t j = 0; j < ri.grad.size(); ++j)
        close(tag + " jit grad[" + std::to_string(j) + "]", rj.grad[j],
              ri.grad[j], 1e-12);
    }
    // Central finite-difference check on lp against analytic gradient.
    const double eps = 1e-6;
    for (size_t j = 0; j < ri.grad.size(); ++j) {
      std::vector<double> qp = filter_pts[pi], qm = filter_pts[pi];
      qp[j] += eps;
      qm[j] -= eps;
      const SourceRun rp =
          run_source(tag.c_str(), filter_src, filter_json, qp, false);
      const SourceRun rm =
          run_source(tag.c_str(), filter_src, filter_json, qm, false);
      expect_true(tag + " fd ok", rp.error.empty() && rm.error.empty());
      const double fd = (rp.lp - rm.lp) / (2.0 * eps);
      close(tag + " fd grad[" + std::to_string(j) + "]", ri.grad[j], fd, 1e-5);
    }
  }

  // 3. value_if() where the `then` arm always rejects with an incompatible
  //    scalar int placeholder shape (`1 %/% 0`) and the `else` arm is a
  //    dynamic vector slice `u[1:k]` (regression: original Yield must be popped
  //    BEFORE emitting dyn_filler so the DynAlloc stays live in rt and is
  //    yielded).
  {
    Expr k_expr;
    k_expr.kind = Expr::TernaryIf;
    k_expr.args = {cmp("Greater__", var("c"), lit_real(0.0)), lit_int(2),
                   lit_int(3)};
    k_expr.unsized = kInt;
    Expr slice_ix;
    slice_ix.kind = Expr::IndexBetween;
    slice_ix.args = {lit_int(1), k_expr};
    Expr else_vec = index(var("u", kVec), {slice_ix}, kVec);
    Expr then_rej = fun("IntDivide__", {lit_int(1), lit_int(0)}, kInt);
    Expr tern;
    tern.kind = Expr::TernaryIf;
    tern.args = {cmp("Less__", var("c"), lit_real(-10.0)), then_rej, else_vec};
    tern.unsized = kVec;
    const Stmt body = target(fun("sum", {tern}));
    const std::map<std::string, OuterValue> ext{{"u", vector_in(4)},
                                                {"c", scalar_in()}};
    ModelPasses passes;
    passes.enabled = false;
    Island is = lower_model_body({body}, ext,
                                 {{"u", {1.0, 2.0, 4.0, 8.0}}, {"c", {1.0}}},
                                 {}, nullptr, passes);
    if (lowered("value_if_then_reject_dyn", is)) {
      const Module& m = *is.res.program->module;
      bool saw_dyn_filler_before_yield = false;
      auto walk_ifs = [&](auto&& self, RegionId r) -> void {
        for (OpId oi : m.region(r).ops) {
          const ir::Op op = m.op(oi);
          if (op.kind == OpKind::If && op.n_out > 0) {
            const auto& tops = m.region(op.region_id(0)).ops;
            if (tops.size() >= 2 && m.op(tops.back()).kind == OpKind::Yield) {
              for (size_t i = 0; i + 1 < tops.size(); ++i) {
                const ir::Op cand = m.op(tops[i]);
                if (cand.kind == OpKind::DynAlloc && cand.n_out == 1 &&
                    m.in(m.op(tops.back()), 0) == m.out(cand, 0))
                  saw_dyn_filler_before_yield = true;
              }
            }
          }
          for (int k = 0; k < op.n_regions; ++k) self(self, op.region_id(k));
        }
      };
      walk_ifs(walk_ifs, m.functions[0].body);
      expect_true("value_if_then_reject_dyn keeps dyn_filler before Yield",
                  saw_dyn_filler_before_yield);
      const size_t u0 = (size_t)is.param_spans.at("u").first;
      const size_t c0_idx = (size_t)is.param_spans.at("c").first;
      std::vector<double> ok_in(5, 0.0), bad_in(5, 0.0);
      ok_in[u0 + 0] = bad_in[u0 + 0] = 1.0;
      ok_in[u0 + 1] = bad_in[u0 + 1] = 2.0;
      ok_in[u0 + 2] = bad_in[u0 + 2] = 4.0;
      ok_in[u0 + 3] = bad_in[u0 + 3] = 8.0;
      ok_in[c0_idx] = 1.0;
      bad_in[c0_idx] = -20.0;
      for (int native = 0; native < 2; ++native) {
        if (native && !jit_available()) break;
        const std::string tag = std::string("value_if_then_reject_dyn") +
                                (native ? " (native)" : " (interp)");
        const Run r = run(is, ok_in, {}, native != 0);
        close(tag + " lp", r.lp, 3.0, 1e-12);
        close(tag + " grad[0]", r.grad[u0 + 0], 1.0, 1e-12);
        close(tag + " grad[1]", r.grad[u0 + 1], 1.0, 1e-12);
        close(tag + " grad[2]", r.grad[u0 + 2], 0.0, 1e-12);
        bool threw = false;
        try {
          (void)run(is, bad_in, {}, native != 0);
        } catch (const std::exception&) {
          threw = true;
        }
        expect_true(tag + " rejects when c < -10", threw);
      }
    }
  }
}

#endif

void test_log_sum_exp_nan() {
  const double inf = std::numeric_limits<double>::infinity();
  const double nan = std::numeric_limits<double>::quiet_NaN();
  std::vector<std::vector<double>> cases = {
      {inf, nan},       {-inf, nan},       {1.0, inf, nan}, {nan, inf},
      {nan, 1.0},       {1.0, nan, 2.0},   {nan, -inf},     {1.0, inf},
      {inf, 1.0},       {-inf, -inf},      {inf, -inf},     {0.3, -1.2, 2.5},
      {-inf, 0.5, inf}, {2.0, -inf, -0.5}, {nan, nan},      {-inf, -inf, nan},
      {nan, -inf, inf}};
  const std::vector<double> ten = {1, 2, 3, 4, 5, 6, 7, 8, 9};
  for (const std::vector<double>& tail : std::vector<std::vector<double>>{
           {inf, nan}, {-inf, nan}, {nan, inf}, {inf, -inf}, {0.5, -inf}}) {
    std::vector<double> v = ten;
    v.insert(v.end(), tail.begin(), tail.end());
    cases.push_back(v);
    std::vector<double> w = tail;
    w.insert(w.end(), ten.begin(), ten.end());
    cases.push_back(w);
  }
  uint64_t state = 7;
  for (int n = 1; n <= (int)kShortLogSumExp; ++n)
    for (int rep = 0; rep < 8; ++rep) {
      std::vector<double> v((size_t)n);
      for (double& e : v) {
        state = state * 6364136223846793005ull + 1442695040888963407ull;
        e = 60.0 * ((double)(state >> 11) * 0x1.0p-53) - 40.0;
      }
      cases.push_back(v);
    }
  if (jit_available()) {
    test_setenv("STANLI_JIT_FORCE", "1");
    test_setenv("STANLI_JIT_STATS", "1");
  }
  for (const std::vector<double>& x : cases) {
    const int64_t n = (int64_t)x.size();
    std::string tag = "log_sum_exp {";
    for (double v : x) tag += " " + std::to_string(v);
    tag += " }";
    bool any_nan = false;
    for (double v : x) any_nan |= std::isnan(v);
    const Eigen::Map<const Eigen::VectorXd> xm(x.data(), (Eigen::Index)n);
    const double sm_value = stan::math::log_sum_exp(xm);
    // v whole (a Reduce) and v[k:n] with a runtime k = 1 (OP_LOG_SUM_EXP
    // over a runtime range).
    Expr ix;
    ix.kind = Expr::IndexBetween;
    ix.args = {var("k", kInt), lit_int((int)n)};
    for (int ranged = 0; ranged < 2; ++ranged) {
      const Stmt s = assign(
          "l", fun("log_sum_exp", {ranged ? index(var("v", kVec), {ix}, kVec)
                                          : var("v", kVec)}));
      const std::map<std::string, OuterValue> ext{
          {"v", vector_in(n)}, {"k", int_in()}, {"l", scalar_in()}};
      std::vector<double> by_engine[2], grad_by_engine[2];
      for (int native = 0; native < 2; ++native) {
        if (native && !jit_available()) break;
        const std::string at =
            tag + (ranged ? " ranged" : "") + (native ? " native" : " interp");
        Island is = lower(s, ext, {{"v", x}, {"k", {1}}, {"l", {0}}}, {"l"});
        if (!lowered(at, is)) return;
        const std::vector<double> in = is.inputs();
        const double w = 0.75;
        Engine eng = Engine::Interp;
        const Run r = run(is, in, {w}, native != 0, &eng);
        const size_t at_v = (size_t)is.param_spans.at("v").first;
        std::vector<double> grad((size_t)n);
        for (int64_t k = 0; k < n; ++k)
          grad[(size_t)k] = r.grad[at_v + (size_t)k];
        if (native)
          expect_true(at + " runs generated code", eng == Engine::Native);
        const double y = r.out[0];
        const auto bits = [](double a, double b) {
          return std::memcmp(&a, &b, sizeof a) == 0 ||
                 (std::isnan(a) && std::isnan(b));
        };
        if (!ranged && n <= kShortLogSumExp) {
          const double want =
              reduce_row_value(ReduceOp::LogSumExp, 0, 0, x.data(), n);
          expect_true(at + " value has reduce_value's bits", bits(y, want));
          std::vector<double> c((size_t)n, 0.0);
          reduce_row_pullback(ReduceOp::LogSumExp, x.data(), n, want, w,
                              c.data());
          for (int64_t k = 0; k < n; ++k)
            expect_true(at + " partial " + std::to_string(k) +
                            " has reduce_pullback's bits",
                        bits(grad[(size_t)k], c[(size_t)k]));
        }
        if (any_nan) {
          expect_true(at + " value is NaN", std::isnan(y));
          for (int64_t k = 0; k < n; ++k)
            expect_true(at + " partial " + std::to_string(k) + " is NaN",
                        std::isnan(grad[(size_t)k]));
        } else {
          if (std::isfinite(sm_value))
            close(at + " value", y, sm_value, 1e-15);
          else
            expect_true(at + " value " + std::to_string(y), y == sm_value);
          for (int64_t k = 0; k < n; ++k) {
            const double want = w * std::exp(x[(size_t)k] - sm_value);
            const std::string pk = at + " partial " + std::to_string(k);
            if (std::isnan(want))
              expect_true(pk + " is NaN", std::isnan(grad[(size_t)k]));
            else
              close(pk, grad[(size_t)k], want, 1e-14);
          }
        }
        by_engine[native] = r.out;
        grad_by_engine[native] = grad;
      }
      if (!by_engine[1].empty()) {
        // The same bits on both engines; a NaN's sign and payload are the
        // one documented difference.
        const auto same = [](const std::vector<double>& a,
                             const std::vector<double>& b) {
          for (size_t k = 0; k < a.size(); ++k)
            if (!(std::isnan(a[k]) && std::isnan(b[k])) &&
                std::memcmp(&a[k], &b[k], sizeof(double)) != 0)
              return false;
          return a.size() == b.size();
        };
        expect_true(tag + " engines agree on the value",
                    same(by_engine[0], by_engine[1]));
        expect_true(tag + " engines agree on the partials",
                    same(grad_by_engine[0], grad_by_engine[1]));
      }
    }
  }
  if (jit_available()) {
    test_unsetenv("STANLI_JIT_FORCE");
    test_unsetenv("STANLI_JIT_STATS");
  }
}

// w = v; w[3:10] = u: a slice assignment writes its 8 cells with one
// multi-index Insert that may update w in place, instead of gathering a new
// 40-element container from w and u.
void test_slice_assign_in_place() {
  Stmt s =
      block({decl("w", "SVector", {lit_int(40)}), assign("w", var("v", kVec)),
             assign("w", var("u", kVec), {between(3, 10)}),
             assign("a", fun("sum", {fun("exp", {var("w", kVec)}, kVec)}))});
  std::map<std::string, OuterValue> ext{
      {"v", vector_in(40)}, {"u", vector_in(8)}, {"a", scalar_in()}};
  std::vector<double> v(40), u(8);
  for (int k = 0; k < 40; ++k) v[(size_t)k] = 0.01 * k - 0.2;
  for (int k = 0; k < 8; ++k) u[(size_t)k] = 0.5 - 0.1 * k;
  Island is = lower(s, ext, {{"v", v}, {"u", u}, {"a", {0}}}, {"a"});
  if (!lowered("slice_assign_in_place", is)) return;
  const Module& m = *is.res.program->module;
  int gathers = 0, concats = 0, runs = 0;
  const std::function<void(RegionId)> walk_fn = [&](RegionId r) {
    for (OpId oi : m.region(r).ops) {
      const ir::Op op = m.op(oi);
      if (op.kind == OpKind::Gather && !(op.law & ir::kGatherRun)) ++gathers;
      concats += op.kind == OpKind::Concat;
      runs += op.kind == OpKind::Insert && (op.law & ir::kInsertRun) != 0;
      for (int k = 0; k < op.n_regions; ++k) walk_fn(op.region_id(k));
    }
  };
  walk_fn(m.functions[is.res.program->plain_fn].body);
  expect_eq("no gather rebuild", gathers, 0);
  expect_eq("no concat rebuild", concats, 0);
  expect_eq("one run insert", runs, 1);
  double want = 0;
  for (int k = 0; k < 40; ++k)
    want += std::exp(k >= 2 && k < 10 ? u[(size_t)(k - 2)] : v[(size_t)k]);
  const Run r = run(is, is.inputs(), {1.0});
  close("slice assign value", r.out[0], want);
  check_fd("slice_assign_in_place", is, is.inputs(), {1.0});
  // A slice of most of the container takes the run Insert too.
  Stmt big =
      block({decl("w", "SVector", {lit_int(40)}), assign("w", var("v", kVec)),
             assign("w", var("u", kVec), {between(3, 32)}),
             assign("a", fun("sum", {fun("exp", {var("w", kVec)}, kVec)}))});
  std::vector<double> u30(30);
  for (int k = 0; k < 30; ++k) u30[(size_t)k] = 0.3 - 0.02 * k;
  Island bis = lower(
      big, {{"v", vector_in(40)}, {"u", vector_in(30)}, {"a", scalar_in()}},
      {{"v", v}, {"u", u30}, {"a", {0}}}, {"a"});
  if (!lowered("slice_assign_most", bis)) return;
  int big_runs = 0;
  const Module& bm = *bis.res.program->module;
  for (OpId oi : bm.region(bm.functions[bis.res.program->plain_fn].body).ops) {
    const ir::Op op = bm.op(oi);
    big_runs += op.kind == OpKind::Insert && (op.law & ir::kInsertRun) != 0;
  }
  expect_eq("most of the container: one run insert", big_runs, 1);
  check_fd("slice_assign_most", bis, bis.inputs(), {1.0});
}

void test_shifted_column_slice_insert() {
  // Rolled loop assigning dynamic matrix columns: for (j in 1:4) mat[:, j] =
  // ... Must emit ONE kInsertRun Insert per column assignment, not M scalar
  // ops, and cover active RHS (InsertPull), inactive RHS (AdjZero), and
  // save_old_.
  constexpr int M = 12, K = 4;
  auto mat_in = [](int r, int c, bool active = true) {
    OuterValue ov;
    ov.kind = ViewKind::Matrix;
    ov.rows = r;
    ov.cols = c;
    ov.len = r * c;
    ov.static_var = active;
    return ov;
  };
  auto vec_data = [](int n) {
    OuterValue ov = vector_in(n);
    ov.static_var = false;
    return ov;
  };
  auto all_ix = []() {
    Expr ix;
    ix.kind = Expr::IndexAll;
    return ix;
  };
  Stmt s = block({
      decl("mat", "SMatrix", {lit_int(M), lit_int(K)}),
      assign("mat", var("m0", kMat)),
      for_("j", lit_int(1), lit_int(K),
           {assign("mat",
                   add(var("v", kVec),
                       index(var("c", kVec), {single(var("j", kInt))})),
                   {all_ix(), single(var("j", kInt))})}),
      // Read mat before overwriting column j with inactive data (triggers
      // both save_old_ and AdjZero with kInsertRun).
      assign("a", fun("sum", {fun("exp", {var("mat", kMat)}, kMat)})),
      for_("j", lit_int(1), lit_int(2),
           {assign("mat", var("d", kVec), {all_ix(), single(var("j", kInt))})}),
      assign("a", add(var("a"),
                      fun("sum", {fun("square", {var("mat", kMat)}, kMat)}))),
  });
  std::vector<double> m0((size_t)(M * K)), v(M), c(K), d(M);
  for (int i = 0; i < M * K; ++i) m0[(size_t)i] = 0.02 * i - 0.3;
  for (int i = 0; i < M; ++i) {
    v[(size_t)i] = 0.05 * i - 0.1;
    d[(size_t)i] = 0.1 * (i + 1);
  }
  for (int j = 0; j < K; ++j) c[(size_t)j] = 0.2 * (j + 1);
  std::map<std::string, OuterValue> ext{{"m0", mat_in(M, K)},
                                        {"v", vector_in(M)},
                                        {"c", vector_in(K)},
                                        {"d", vec_data(M)},
                                        {"a", scalar_in()}};
  ModelPasses passes;
  passes.enabled = false;
  Island is = lower_model_body(
      {s}, ext, {{"m0", m0}, {"v", v}, {"c", c}, {"d", d}, {"a", {0}}}, {"a"},
      nullptr, passes);
  if (!lowered("shifted_column_slice_insert", is)) return;
  const Module& m = *is.res.program->module;
  ir::VerifyError verr;
  expect_true("shifted_column_slice_insert verify: " + verr.message,
              ir::verify_module(m, ir::IrStage::Core, &verr));
  int run_inserts = 0, scalar_inserts = 0;
  for (OpId oi : m.region(m.functions[0].body).ops) {
    const ir::Op op = m.op(oi);
    if (op.kind == OpKind::For) {
      for (OpId boi : m.region(op, 0).ops) {
        const ir::Op bop = m.op(boi);
        if (bop.kind == OpKind::Insert) {
          if (bop.law & ir::kInsertRun)
            ++run_inserts;
          else
            ++scalar_inserts;
        }
      }
    }
  }
  expect_eq("one run insert per rolled loop", run_inserts, 2);
  expect_eq("no scalar unrolled inserts", scalar_inserts, 0);
  double want = 0;
  for (int j = 0; j < K; ++j)
    for (int i = 0; i < M; ++i) {
      const double x1 = v[(size_t)i] + c[(size_t)j];
      const double x2 = j < 2 ? d[(size_t)i] : x1;
      want += std::exp(x1) + x2 * x2;
    }
  const Run r = run(is, is.inputs(), {1.0});
  close("shifted_column_slice_insert value", r.out[0], want);
  check_fd("shifted_column_slice_insert", is, is.inputs(), {1.0});
}
}  // namespace

// A whole model rolls its loops first. A loop whose rolled body refuses
// (here a vector whose size is the loop variable) is unrolled where it
// stands (Lowerer::for_stmt), or after lowering the whole model again when
// a runtime If encloses it. Either way, the loops before and after it stay
// rolled and read the values it leaves.
//
//   s = 0
//   for (i in 1:3) s = s + x * i                              rolls
//   for (j in 1:4) { vector[j] v = rep_vector(x, j); s = s + sum(v) * j }
//   for (k in 1:2) s = s + x * x * k                          rolls
//   target += s                       (36 x + 3 x^2; gradient 36 + 6 x)
//
// `nested` puts the refusing loop inside a rolled loop over i in 1:2 (its
// terms then count twice), `branch` inside if (x > 0).
void test_model_loop_refusal() {
  for (const char* shape : {"plain", "nested", "branch"}) {
    const std::string what = std::string("model loop refusal ") + shape;
    Stmt refusing = for_(
        "j", lit_int(1), lit_int(4),
        {decl("v", "SVector", {var("j", kInt)}),
         assign("v", fun("rep_vector", {var("x"), var("j", kInt)}, kVec)),
         assign("s", add(var("s"),
                         mul(fun("sum", {var("v", kVec)}), var("j", kInt))))});
    const std::string kind = shape;
    if (kind == "nested")
      refusing = for_("n", lit_int(1), lit_int(2), {refusing});
    else if (kind == "branch")
      refusing = if_(cmp("Greater__", var("x"), lit_real(0)), {refusing});
    std::vector<Stmt> body = {
        decl("s", "SReal"),
        assign("s", lit_real(0)),
        for_("i", lit_int(1), lit_int(3),
             {assign("s", add(var("s"), mul(var("x"), var("i", kInt))))}),
        refusing,
        for_("k", lit_int(1), lit_int(2),
             {assign("s", add(var("s"),
                              mul(mul(var("x"), var("x")), var("k", kInt))))}),
        target(var("s"))};
    ModelPasses passes;
    passes.enabled = false;
    Island is = lower_model_body(body, {{"x", scalar_in()}}, {{"x", {0.7}}}, {},
                                 nullptr, passes);
    if (!lowered(what, is)) continue;
    const Module& m = *is.res.program->module;
    size_t fors = 0;
    for (uint32_t oi = 0; oi < m.num_ops(); ++oi)
      fors += m.op(OpId{oi}).kind == OpKind::For;
    // The loops over i and k, and the one over n.
    const size_t want_fors = kind == "nested" ? 3 : 2;
    expect_true(what + ": " + std::to_string(fors) + " For", fors >= want_fors);
    const double x = 0.7, copies = kind == "nested" ? 2 : 1;
    const Run r = run(is, is.inputs(), {});
    close(what + " lp", r.lp, 6 * x + copies * 30 * x + 3 * x * x);
    close(what + " grad", grad_of(is, r, "x"), 6 + copies * 30 + 6 * x);
  }
}

// Regression test for Lowerer::for_stmt's LoopSnapshot refusal-unroll path
// (which Emscripten 6.0.6 -fwasm-exceptions -O3 miscompiled when catch both
// rethrew and recovered in place):
// 1. 2D matrix indexing inside a rolled loop feeding poisson_log_lpmf with
//    data integer arrays y=[0, 11], r=[1, 2], c=[2, 1].
// 2. Dynamic-size local vector[k[i]] inside a rolled loop with k=[2, 3].
void test_model_loop_snapshot_unroll() {
  const UnsizedView kIntArr{1, UnsizedLeaf::Int};
  // Case 1: for (i in 1:2) target += poisson_log_lpmf(y[i] | m[r[i], c[i]])
  {
    Expr lp_call =
        fun("poisson_log_lpmf",
            {index(var("y", kIntArr, true), {single(var("i", kInt))}, kInt),
             index(var("m", kMat),
                   {single(index(var("r", kIntArr, true),
                                 {single(var("i", kInt))}, kInt)),
                    single(index(var("c", kIntArr, true),
                                 {single(var("i", kInt))}, kInt))},
                   kReal)},
            kReal);
    lp_call.fn_suffix = mir::FnSuffix::Lpmf;
    std::vector<Stmt> body = {
        for_("i", lit_int(1), lit_int(2), {target(lp_call)})};
    ModelPasses passes;
    passes.enabled = false;
    // Column-major 2x2: m[1,1]=0.4, m[2,1]=-0.3, m[1,2]=0.8, m[2,2]=0.2.
    const std::vector<double> mv{0.4, -0.3, 0.8, 0.2};
    Island is = lower_model_body(
        body, {{"m", matrix_in(2, 2)}}, {{"m", mv}}, {}, nullptr, passes,
        {{"y", {0, 11}}, {"r", {1, 2}}, {"c", {2, 1}}});
    if (lowered("loop snapshot poisson_log", is)) {
      const Run r = run(is, is.inputs(), {});
      const double want_lp = stan::math::poisson_log_lpmf(0, mv[2]) +
                             stan::math::poisson_log_lpmf(11, mv[1]);
      close("loop snapshot poisson_log lp", r.lp, want_lp);
      // d/d(eta) poisson_log_lpmf(y | eta) = y - exp(eta)
      close("loop snapshot poisson_log grad m[1,1]", r.grad[0], 0.0);
      close("loop snapshot poisson_log grad m[2,1]", r.grad[1],
            11.0 - std::exp(mv[1]));
      close("loop snapshot poisson_log grad m[1,2]", r.grad[2],
            0.0 - std::exp(mv[2]));
      close("loop snapshot poisson_log grad m[2,2]", r.grad[3], 0.0);
    }
  }

  // Case 2: for (i in 1:2) { vector[k[i]] v = rep_vector(x, k[i]);
  //                          target += sum(v); }
  {
    Expr ki = index(var("k", kIntArr, true), {single(var("i", kInt))}, kInt);
    std::vector<Stmt> body = {
        for_("i", lit_int(1), lit_int(2),
             {decl("v", "SVector", {ki}),
              assign("v", fun("rep_vector", {var("x"), ki}, kVec)),
              target(fun("sum", {var("v", kVec)}))})};
    ModelPasses passes;
    passes.enabled = false;
    Island is = lower_model_body(body, {{"x", scalar_in()}}, {{"x", {0.7}}}, {},
                                 nullptr, passes, {{"k", {2, 3}}});
    if (lowered("loop snapshot dynamic vec", is)) {
      const Run r = run(is, is.inputs(), {});
      close("loop snapshot dynamic vec lp", r.lp, 5.0 * 0.7);
      close("loop snapshot dynamic vec grad", grad_of(is, r, "x"), 5.0);
    }
  }
}

// A rolled loop of discrete densities whose outcomes are data (y[i]) keeps
// the loop: lowering passes the outcomes as runtime values
// (OP_RUNTIME_INT_DENSITY), and vectorize_loops packs the trips' outcomes
// into the idata of one vector call, as pass_reroll_densities did for the
// unrolled copies. When only the outcome varies by trip, each distinct
// outcome takes one scalar call, which the target adds times its count.
void test_model_rolled_discrete_outcomes() {
  constexpr int N = 5;
  const UnsizedView kIntArr{1, UnsizedLeaf::Int};
  const std::vector<long> y01{1, 0, 0, 1, 1}, yb{2, 0, 3, 1, 4},
      trials{3, 2, 5, 1, 4}, yo{1, 3, 1, 2, 3};
  const std::vector<double> xs{0.3, -1.2, 0.8, 0.1, -0.4}, cuts{-0.5, 0.7};
  const double a = 0.25;
  auto at_i = [&](const char* name, UnsizedView t, bool data) {
    return index(var(name, t, data), {single(var("i", kInt))},
                 t.leaf == UnsizedLeaf::Int ? kInt : kReal);
  };
  struct Case {
    std::string name;
    Expr call;
    uint16_t opcode;
    // The vector call's idata, or empty for the repeated-outcome case.
    std::vector<int32_t> idata;
    int scalar_calls;
    double want_lp;
  };
  std::vector<Case> cases;
  {
    Expr call = fun(
        "bernoulli_logit_lpmf",
        {at_i("y01", kIntArr, true), add(var("a"), at_i("x", kVec, false))});
    call.fn_suffix = mir::FnSuffix::Lpmf;
    double lp = 0;
    for (int i = 0; i < N; ++i)
      lp += stan::math::bernoulli_logit_lpmf((int)y01[i], a + xs[i]);
    cases.push_back({"bernoulli_logit",
                     call,
                     OP_BERNOULLI_LOGIT_LPMF,
                     {1, 0, 0, 1, 1},
                     0,
                     lp});
  }
  {
    Expr call = fun("binomial_logit_lpmf",
                    {at_i("yb", kIntArr, true), at_i("trials", kIntArr, true),
                     at_i("x", kVec, false)});
    call.fn_suffix = mir::FnSuffix::Lpmf;
    double lp = 0;
    for (int i = 0; i < N; ++i)
      lp += stan::math::binomial_logit_lpmf((int)yb[i], (int)trials[i], xs[i]);
    cases.push_back({"binomial_logit",
                     call,
                     OP_BINOMIAL_LOGIT_LPMF,
                     {N, 2, 0, 3, 1, 4, N, 3, 2, 5, 1, 4, 0},
                     0,
                     lp});
  }
  for (const Case& cv : cases) {
    const std::string what = "rolled discrete outcomes " + cv.name;
    std::vector<Stmt> body = {
        for_("i", lit_int(1), lit_int(N), {target(cv.call)})};
    ModelPasses passes;
    passes.enabled = true;
    passes.vectorize_for_interp = true;
    int lowered_runtime = 0, vectorized_runtime = -1, vector_calls = 0,
        scalar_calls = 0;
    passes.after_stage = [&](const char* name, const Module& m, uint32_t fn) {
      const std::string stage = name;
      if (stage != "lower" && stage != "vectorize_for_interp") return;
      std::vector<ir::Op> calls;
      const std::function<void(RegionId)> walk = [&](RegionId r) {
        for (OpId oi : m.region(r).ops) {
          const ir::Op op = m.op(oi);
          if (op.kind == OpKind::CallKernel) calls.push_back(op);
          for (int k = 0; k < op.n_regions; ++k) walk(op.region_id(k));
        }
      };
      walk(m.functions[fn].body);
      int runtime = 0;
      for (const ir::Op& op : calls) {
        const KernelSite& site = m.sites[op.aux];
        runtime += site.opcode == OP_RUNTIME_INT_DENSITY;
        if (stage != "vectorize_for_interp" || site.opcode != cv.opcode)
          continue;
        if (!cv.idata.empty() &&
            std::vector<int32_t>(site.idata.begin(), site.idata.end()) ==
                cv.idata)
          ++vector_calls;
        if (site.in_len[0] == 1) ++scalar_calls;
      }
      (stage == "lower" ? lowered_runtime : vectorized_runtime) = runtime;
    };
    Island is = lower_model_body(
        body, {{"a", scalar_in()}, {"x", vector_in(N)}, {"c", vector_in(2)}},
        {{"a", {a}}, {"x", xs}, {"c", cuts}}, {}, nullptr, passes,
        {{"y01", y01}, {"yb", yb}, {"trials", trials}, {"yo", yo}});
    if (!lowered(what, is)) continue;
    expect_true(what + ": the loop stays rolled", lowered_runtime >= 1);
    expect_eq(what + ": no runtime outcome after vectorizing",
              vectorized_runtime, 0);
    if (cv.idata.empty())
      expect_eq(what + ": one call per distinct outcome", scalar_calls,
                cv.scalar_calls);
    else
      expect_true(what + ": one vector call", vector_calls >= 1);
    const Run r = run(is, is.inputs(), {});
    close(what + " lp", r.lp, cv.want_lp, 1e-12);
    check_fd(what, is, is.inputs(), {});
  }
  // A body that branches on the outcome unrolls, so that each copy folds
  // its branch: no runtime outcome reaches the lowered program.
  {
    const std::string what = "rolled discrete outcomes branch";
    Expr call = fun("bernoulli_logit_lpmf",
                    {at_i("y01", kIntArr, true), at_i("x", kVec, false)});
    call.fn_suffix = mir::FnSuffix::Lpmf;
    std::vector<Stmt> body = {
        for_("i", lit_int(1), lit_int(N),
             {if_(cmp("Equals__", at_i("y01", kIntArr, true), lit_int(1)),
                  {target(call)})})};
    ModelPasses passes;
    passes.enabled = true;
    passes.vectorize_for_interp = true;
    int runtime = -1;
    passes.after_stage = [&](const char* name, const Module& m, uint32_t fn) {
      if (std::string(name) != "lower") return;
      runtime = 0;
      const std::function<void(RegionId)> walk = [&](RegionId r) {
        for (OpId oi : m.region(r).ops) {
          const ir::Op op = m.op(oi);
          runtime += op.kind == OpKind::CallKernel &&
                     m.sites[op.aux].opcode == OP_RUNTIME_INT_DENSITY;
          for (int k = 0; k < op.n_regions; ++k) walk(op.region_id(k));
        }
      };
      walk(m.functions[fn].body);
    };
    Island is = lower_model_body(body, {{"x", vector_in(N)}}, {{"x", xs}}, {},
                                 nullptr, passes, {{"y01", y01}});
    if (lowered(what, is)) {
      expect_eq(what + ": the loop unrolls", runtime, 0);
      double lp = 0;
      for (int i = 0; i < N; ++i)
        if (y01[i] == 1) lp += stan::math::bernoulli_logit_lpmf(1, xs[i]);
      close(what + " lp", run(is, is.inputs(), {}).lp, lp, 1e-12);
    }
  }
}

// Rolled discrete-outcome loops at the edges of what
// runtime_outcome_density and vectorize_loops take. Each case lowers the
// loop twice: as the vectorizer leaves it, and with vectorize_for_interp
// off, where each trip makes its own call, as Stan does. The two must give
// the same target and gradient.
struct RolledOutcomeModel {
  Island is;
  // OP_RUNTIME_INT_DENSITY calls after lowering and after stdlib inlining
  // (-1: the stage did not run), and in the final program.
  int lowered = -1;
  int after_inline = -1;
  int in_program = 0;
  // Of those in the final program, the planned calls with a backward
  // (runtime_int_density_bwd).
  int planned_bwd = 0;
  // Kernel calls of `opcode` after the vectorizer: all, and scalar ones.
  int vector_calls = 0;
  int scalar_calls = 0;
};

int count_runtime_int_densities(const Module& m, RegionId r,
                                int* planned_bwd = nullptr) {
  int n = 0;
  for (OpId oi : m.region(r).ops) {
    const ir::Op op = m.op(oi);
    if (op.kind == OpKind::CallKernel &&
        m.sites[op.aux].opcode == OP_RUNTIME_INT_DENSITY) {
      ++n;
      if (planned_bwd && m.sites[op.aux].backward == &runtime_int_density_bwd)
        ++*planned_bwd;
    }
    for (int k = 0; k < op.n_regions; ++k)
      n += count_runtime_int_densities(m, op.region_id(k), planned_bwd);
  }
  return n;
}

RolledOutcomeModel lower_rolled_outcomes(
    const std::vector<Stmt>& body, const std::map<std::string, OuterValue>& ext,
    const std::map<std::string, std::vector<long>>& ints,
    const std::map<std::string, std::vector<double>>& values, bool vectorize,
    uint16_t opcode = 0, const FunMap* funs = nullptr) {
  RolledOutcomeModel out;
  ModelPasses passes;
  passes.enabled = true;
  passes.vectorize_for_interp = vectorize;
  passes.after_stage = [&](const char* name, const Module& m, uint32_t fn) {
    const std::string stage = name;
    if (stage == "lower")
      out.lowered = count_runtime_int_densities(m, m.functions[fn].body);
    if (stage == "inline_stdlib_densities")
      out.after_inline = count_runtime_int_densities(m, m.functions[fn].body);
    if (stage != "vectorize_for_interp" || opcode == 0) return;
    const std::function<void(RegionId)> walk = [&](RegionId r) {
      for (OpId oi : m.region(r).ops) {
        const ir::Op op = m.op(oi);
        if (op.kind == OpKind::CallKernel && m.sites[op.aux].opcode == opcode) {
          ++out.vector_calls;
          out.scalar_calls += m.sites[op.aux].in_len[0] == 1;
        }
        for (int k = 0; k < op.n_regions; ++k) walk(op.region_id(k));
      }
    };
    walk(m.functions[fn].body);
  };
  out.is = lower_model_body(body, ext, values, {}, funs, passes, ints);
  if (out.is.res.ok) {
    const Module& m = *out.is.res.program->module;
    for (const auto& f : m.functions)
      out.in_program +=
          count_runtime_int_densities(m, f.body, &out.planned_bwd);
  }
  return out;
}

// Equal, NaN equal to NaN and -inf to -inf.
void same(const std::string& what, double got, double want, double rtol) {
  if (std::isnan(got) && std::isnan(want)) return;
  if (std::isinf(want) && got == want) return;
  close(what, got, want, rtol);
}

// Lowers the loop with and without the vectorizer, checks both against
// want_lp, and (with same_grad) checks that they give the same gradient.
// Returns the vectorized model.
RolledOutcomeModel check_rolled_outcomes(
    const std::string& what, const std::vector<Stmt>& body,
    const std::map<std::string, OuterValue>& ext,
    const std::map<std::string, std::vector<long>>& ints,
    const std::map<std::string, std::vector<double>>& values, double want_lp,
    uint16_t opcode = 0, const FunMap* funs = nullptr, bool same_grad = true) {
  RolledOutcomeModel vec =
      lower_rolled_outcomes(body, ext, ints, values, true, opcode, funs);
  const RolledOutcomeModel ref =
      lower_rolled_outcomes(body, ext, ints, values, false, 0, funs);
  if (!lowered(what + " (vectorized)", vec.is) ||
      !lowered(what + " (per trip)", ref.is))
    return vec;
  const Run rv = run(vec.is, vec.is.inputs(), {});
  const Run rr = run(ref.is, ref.is.inputs(), {});
  same(what + " lp (vectorized)", rv.lp, want_lp, 1e-12);
  same(what + " lp (per trip)", rr.lp, want_lp, 1e-12);
  expect_eq(what + " gradient size", rv.grad.size(), rr.grad.size());
  for (size_t k = 0; same_grad && k < rv.grad.size() && k < rr.grad.size(); ++k)
    same(what + " grad[" + std::to_string(k) + "]", rv.grad[k], rr.grad[k],
         1e-10);
  if (std::isfinite(want_lp)) {
    check_fd(what + " (vectorized)", vec.is, vec.is.inputs(), {});
    check_fd(what + " (per trip)", ref.is, ref.is.inputs(), {});
  }
  return vec;
}

void test_model_rolled_discrete_outcome_edges() {
  const UnsizedView kIntArr{1, UnsizedLeaf::Int};
  auto at_i = [](const char* name, UnsizedView t) {
    return index(var(name, t, t.leaf == UnsizedLeaf::Int),
                 {single(var("i", kInt))},
                 t.leaf == UnsizedLeaf::Int ? kInt : kReal);
  };
  auto lpmf = [](const char* name, std::vector<Expr> args) {
    Expr call = fun(name, std::move(args));
    call.fn_suffix = mir::FnSuffix::Lpmf;
    return call;
  };
  auto loop = [](int n, std::vector<Stmt> body) {
    return std::vector<Stmt>{
        for_("i", lit_int(1), lit_int(n), std::move(body))};
  };

  // (a) A scalar outcome with a vector rate: Stan broadcasts the outcome
  // over the rate's elements, so the planned call writes it into idata once
  // per element, or not at all for an empty vector.
  {
    const std::vector<long> y{2, 0, 3};
    const std::vector<double> a{0.3, -0.7};
    double lp = 0;
    for (long yi : y)
      for (double aj : a) lp += stan::math::poisson_lpmf((int)yi, std::exp(aj));
    const std::vector<Stmt> body = loop(
        3,
        {target(lpmf("poisson_lpmf", {at_i("y", kIntArr),
                                      fun("exp", {var("a", kVec)}, kVec)}))});
    const RolledOutcomeModel m = check_rolled_outcomes(
        "rolled outcome broadcast", body, {{"a", vector_in(2)}}, {{"y", y}},
        {{"a", a}}, lp);
    expect_eq("rolled outcome broadcast: no runtime call after inlining",
              m.after_inline, 0);
  }
  {
    const std::vector<Stmt> body = loop(
        3,
        {target(lpmf("poisson_lpmf", {at_i("y", kIntArr),
                                      fun("exp", {var("a", kVec)}, kVec)}))});
    check_rolled_outcomes("rolled outcome empty rate", body,
                          {{"a", vector_in(0)}}, {{"y", {2, 0, 3}}},
                          {{"a", {}}}, 0.0);
  }
  // Two integer arguments with a vector probability as long as the loop,
  // and one longer than it.
  for (int trips : {2, 3}) {
    const std::vector<long> y{1, 0, 2}, n{2, 1, 3};
    const std::vector<double> v{0.4, -1.1};
    double lp = 0;
    for (int i = 0; i < trips; ++i)
      for (double vj : v)
        lp += stan::math::binomial_logit_lpmf((int)y[i], (int)n[i], vj);
    const std::vector<Stmt> body = loop(
        trips, {target(lpmf(
                   "binomial_logit_lpmf",
                   {at_i("y", kIntArr), at_i("n", kIntArr), var("v", kVec)}))});
    check_rolled_outcomes(
        "rolled outcome broadcast binomial_logit " + std::to_string(trips),
        body, {{"v", vector_in(2)}}, {{"y", y}, {"n", n}}, {{"v", v}}, lp);
  }

  // (b) Support boundaries. poisson at a rate of 0 with an outcome of 1 is
  // -inf. That boundary depends on a parameter, so the vector call returns
  // -inf for the whole loop, as it does for a loop whose outcome is a
  // constant and as pass_reroll_densities' call does for an unrolled loop:
  // the target matches, and the gradient at a target of -inf is not used.
  {
    const std::vector<Stmt> body = loop(
        2, {target(lpmf("poisson_lpmf",
                        {at_i("y", kIntArr), mul(var("a"), var("i", kInt))}))});
    check_rolled_outcomes("rolled outcome poisson rate 0", body,
                          {{"a", scalar_in()}}, {{"y", {1, 0}}}, {{"a", {0.0}}},
                          -std::numeric_limits<double>::infinity(), 0, nullptr,
                          false);
  }
  // The same boundary on trip 1 only (rate a * (i - 1)): the vector call
  // drops the partials of trips 2 and 3, which the trip-by-trip loop keeps,
  // for a constant outcome and for a runtime one alike.
  {
    auto vector_grad = [&](const Expr& outcome, const std::vector<long>& y,
                           bool vectorize, int* lowered_runtime) {
      const Expr rate = mul(var("a"), sub(var("i", kInt), lit_int(1), kInt));
      const RolledOutcomeModel m = lower_rolled_outcomes(
          loop(3, {target(lpmf("poisson_lpmf", {outcome, rate}))}),
          {{"a", scalar_in()}}, {{"y", y}}, {{"a", {0.5}}}, vectorize);
      if (!lowered("rolled outcome poisson boundary", m.is))
        return std::numeric_limits<double>::quiet_NaN();
      const Run r = run(m.is, m.is.inputs(), {});
      expect_true("rolled outcome poisson boundary lp",
                  r.lp == -std::numeric_limits<double>::infinity());
      if (lowered_runtime) *lowered_runtime = m.lowered;
      return r.grad[0];
    };
    int runtime = 0;
    const double constant = vector_grad(lit_int(1), {}, true, nullptr);
    const double rolled =
        vector_grad(at_i("y", kIntArr), {1, 2, 1}, true, &runtime);
    expect_true("rolled outcome poisson boundary: a runtime outcome",
                runtime >= 1);
    same("rolled outcome poisson boundary: as for a constant outcome", rolled,
         constant, 0);
    expect_true(
        "rolled outcome poisson boundary: per trip keeps partials",
        vector_grad(at_i("y", kIntArr), {1, 2, 1}, false, nullptr) != 0);
  }
  // A loop that adds a broadcast term and a per-trip term.
  {
    const std::vector<long> y{2, 0, 3};
    const std::vector<double> a{0.3, -0.7}, x{0.5, -0.2, 0.9};
    double lp = 0;
    for (size_t i = 0; i < y.size(); ++i) {
      for (double aj : a)
        lp += stan::math::poisson_lpmf((int)y[i], std::exp(aj));
      lp += stan::math::poisson_lpmf((int)y[i], std::exp(x[i]));
    }
    const std::vector<Stmt> body = loop(
        3, {target(lpmf("poisson_lpmf", {at_i("y", kIntArr),
                                         fun("exp", {var("a", kVec)}, kVec)})),
            target(lpmf("poisson_lpmf",
                        {at_i("y", kIntArr), fun("exp", {at_i("x", kVec)})}))});
    check_rolled_outcomes("rolled outcome broadcast and per trip", body,
                          {{"a", vector_in(2)}, {"x", vector_in(3)}},
                          {{"y", y}}, {{"a", a}, {"x", x}}, lp);
  }
  // beta_binomial returns -inf for an outcome outside 0..N, which the data
  // decide: each trip keeps its own call, so the other trips keep their
  // partials.
  {
    const std::vector<long> y{2, -1, 0, 1}, n{3, 2, 0, 4};
    const double inf = std::numeric_limits<double>::infinity();
    // Loop-invariant shapes: one call per distinct outcome.
    const std::vector<Stmt> body =
        loop(4, {target(lpmf("beta_binomial_lpmf",
                             {at_i("y", kIntArr), at_i("n", kIntArr), var("al"),
                              var("be")}))});
    check_rolled_outcomes("rolled outcome beta_binomial negative", body,
                          {{"al", scalar_in()}, {"be", scalar_in()}},
                          {{"y", y}, {"n", n}}, {{"al", {1.5}}, {"be", {0.7}}},
                          -inf);
    // Shapes that vary by trip: one vector call.
    const std::vector<Stmt> varying =
        loop(4, {target(lpmf("beta_binomial_lpmf",
                             {at_i("y", kIntArr), at_i("n", kIntArr),
                              fun("exp", {at_i("x", kVec)}), var("be")}))});
    const std::vector<double> x{0.2, -0.3, 0.5, 0.1};
    check_rolled_outcomes("rolled outcome beta_binomial negative varying",
                          varying, {{"x", vector_in(4)}, {"be", scalar_in()}},
                          {{"y", y}, {"n", n}}, {{"x", x}, {"be", {0.7}}},
                          -inf);
    // The same trips without the negative outcome, zero trials included.
    const std::vector<long> y_ok{2, 1, 0, 1};
    double lp = 0;
    for (int i = 0; i < 4; ++i)
      lp += stan::math::beta_binomial_lpmf((int)y_ok[i], (int)n[i],
                                           std::exp(x[(size_t)i]), 0.7);
    const RolledOutcomeModel zero = check_rolled_outcomes(
        "rolled outcome beta_binomial zero trials", varying,
        {{"x", vector_in(4)}, {"be", scalar_in()}}, {{"y", y_ok}, {"n", n}},
        {{"x", x}, {"be", {0.7}}}, lp, OP_BETA_BINOMIAL_LPMF);
    expect_eq("rolled outcome beta_binomial zero trials: one vector call",
              zero.vector_calls, 1);
  }

  // (c) Two integer arguments where only they vary: each distinct (y, n)
  // pair takes one scalar call, added times its count. (1, 3) and (1, 4)
  // share y but not n, so they stay apart.
  {
    const std::vector<long> y{1, 1, 1, 2, 1, 2}, n{3, 3, 4, 4, 3, 4};
    const double th = 0.35;
    double lp = 0;
    for (size_t i = 0; i < y.size(); ++i)
      lp += stan::math::binomial_logit_lpmf((int)y[i], (int)n[i], th);
    const std::vector<Stmt> body = loop(
        6, {target(lpmf("binomial_logit_lpmf",
                        {at_i("y", kIntArr), at_i("n", kIntArr), var("th")}))});
    const RolledOutcomeModel m = check_rolled_outcomes(
        "rolled outcome repeated pairs", body, {{"th", scalar_in()}},
        {{"y", y}, {"n", n}}, {{"th", {th}}}, lp, OP_BINOMIAL_LOGIT_LPMF);
    expect_eq("rolled outcome repeated pairs: one call per pair",
              m.scalar_calls, 3);
    expect_eq("rolled outcome repeated pairs: no runtime call left",
              m.in_program, 0);
  }

  // (d) A rate read from rep_matrix(alpha', N): the vectorizer reads alpha
  // at the composed indices.
  {
    constexpr int N = 4;
    const std::vector<long> y{0, 3, 1, 2};
    const std::vector<double> alpha{0.2, -0.4}, x{0.1, 0.6, -0.5, 0.3};
    double lp = 0;
    for (int i = 0; i < N; ++i)
      lp += stan::math::poisson_log_lpmf((int)y[(size_t)i],
                                         alpha[1] + x[(size_t)i]);
    const std::vector<Stmt> body = {
        decl("M", "SMatrix", {lit_int(N), lit_int(2)}),
        assign("M", fun("rep_matrix",
                        {fun("transpose", {var("alpha", kVec)}, kRowVec),
                         lit_int(N)},
                        kMat)),
        for_("i", lit_int(1), lit_int(N),
             {target(lpmf("poisson_log_lpmf",
                          {at_i("y", kIntArr),
                           add(index(var("M", kMat), {single(var("i", kInt)),
                                                      single(lit_int(2))}),
                               at_i("x", kVec))}))})};
    const RolledOutcomeModel m = check_rolled_outcomes(
        "rolled outcome rep_matrix", body,
        {{"alpha", vector_in(2)}, {"x", vector_in(N)}}, {{"y", y}},
        {{"alpha", alpha}, {"x", x}}, lp, OP_POISSON_LOG_LPMF);
    expect_true("rolled outcome rep_matrix: the loop stays rolled",
                m.lowered >= 1);
    expect_eq("rolled outcome rep_matrix: one vector call", m.vector_calls, 1);
  }

  // (e) A loop whose body calls foo_lp(y[i], x[i]), a statement that
  // branches on the outcome inside the function: the loop unrolls, so each
  // copy folds the branch.
  {
    constexpr int N = 5;
    const std::vector<long> y{1, 0, 0, 1, 1};
    const std::vector<double> x{0.3, -1.2, 0.8, 0.1, -0.4};
    FunDef foo;
    foo.name = "foo_lp";
    foo.arg_names = {"yy", "xx"};
    foo.arg_views = {kInt, kReal};
    foo.arg_data_only = {true, false};
    foo.body = {if_(cmp("Equals__", var("yy", kInt, true), lit_int(1)),
                    {target(lpmf("bernoulli_logit_lpmf",
                                 {var("yy", kInt, true), var("xx")}))})};
    const FunMap funs{{"foo_lp", &foo}};
    Stmt call;
    call.kind = Stmt::NRFunApp;
    call.fn_lib = Expr::Lib::UserDefined;
    call.fn_name = "foo_lp";
    call.fn_suffix = mir::FnSuffix::Target;
    call.fn_args = {at_i("y", kIntArr), at_i("x", kVec)};
    double lp = 0;
    for (int i = 0; i < N; ++i)
      if (y[(size_t)i] == 1)
        lp += stan::math::bernoulli_logit_lpmf(1, x[(size_t)i]);
    const RolledOutcomeModel m = check_rolled_outcomes(
        "rolled outcome branched foo_lp", loop(N, {call}),
        {{"x", vector_in(N)}}, {{"y", y}}, {{"x", x}}, lp, 0, &funs);
    expect_eq("rolled outcome branched foo_lp: the loop unrolls", m.lowered, 0);
  }

  // (f) A planned call that stays to the end: poisson_lcdf has a kernel of
  // its own, not a stdlib definition, so no pass replaces the call, and the
  // gradient runs runtime_int_density_bwd. With a vector rate, the call
  // writes each trip's outcome into idata once per element of the rate.
  {
    const std::vector<long> y{2, 0, 4, 1};
    const std::vector<double> v{0.4, -0.9};
    double lp = 0;
    for (long yi : y)
      for (double vj : v) lp += stan::math::poisson_lcdf((int)yi, std::exp(vj));
    const std::vector<Stmt> body = loop(
        4, {target(fun("poisson_lcdf", {at_i("y", kIntArr),
                                        fun("exp", {var("v", kVec)}, kVec)}))});
    for (bool vectorize : {false, true}) {
      const std::string what = std::string("rolled outcome planned kernel") +
                               (vectorize ? " (vectorized)" : "");
      const RolledOutcomeModel m = lower_rolled_outcomes(
          body, {{"v", vector_in(2)}}, {{"y", y}}, {{"v", v}}, vectorize);
      if (!lowered(what, m.is)) continue;
      expect_true(what + ": the loop stays rolled", m.lowered >= 1);
      expect_true(what + ": runtime_int_density_bwd runs", m.planned_bwd >= 1);
      close(what + " lp", run(m.is, m.is.inputs(), {}).lp, lp, 1e-12);
      check_fd(what, m.is, m.is.inputs(), {});
    }
  }
}

void test_post_stdlib_target_fold() {
  // Lower a counted loop calling normal_lpdf(1.0 / i | mu, 1.3) with
  // vectorize_for_interp = false so the scalar density stays in the loop until
  // pass_inline_stdlib_densities inlines it, then pass_loop_data_hoist_and_spec
  // eliminates the dead domain check on 1.0 / i and
  // fold_loop_target_terms_post_stdlib fires to hoist the loop-invariant
  // normalizing term.
  constexpr int N = 8;
  Expr yi = fun("divide", {lit_real(1.0), var("i", kInt, true)});
  Expr call = fun("normal_lpdf", {yi, var("mu"), lit_real(1.3)});
  call.fn_suffix = mir::FnSuffix::Lpdf;
  std::vector<Stmt> body = {for_("i", lit_int(1), lit_int(N), {target(call)})};

  ModelPasses passes;
  passes.enabled = true;
  passes.vectorize_for_interp = false;
  bool saw_inlined = false;
  bool saw_post_stdlib_hoist = false;
  bool saw_post_stdlib_fold = false;
  passes.after_stage = [&](const char* name, const Module&, uint32_t) {
    if (std::string(name) == "inline_stdlib_densities") saw_inlined = true;
    if (std::string(name) == "loop_data_hoist_and_spec_post_stdlib")
      saw_post_stdlib_hoist = true;
    if (std::string(name) == "fold_loop_target_terms_post_stdlib")
      saw_post_stdlib_fold = true;
  };

  Island is = lower_model_body(body, {{"mu", scalar_in()}}, {{"mu", {0.4}}}, {},
                               nullptr, passes);
  if (!lowered("post_stdlib_target_fold", is)) return;
  expect_true("post_stdlib_target_fold saw inline_stdlib_densities",
              saw_inlined);
  expect_true(
      "post_stdlib_target_fold fired loop_data_hoist_and_spec_post_stdlib",
      saw_post_stdlib_hoist);
  expect_true(
      "post_stdlib_target_fold fired fold_loop_target_terms_post_stdlib",
      saw_post_stdlib_fold);

  const double mu = 0.4, sigma = 1.3;
  double ss = 0.0;
  for (int i = 1; i <= N; ++i) {
    const double yv = 1.0 / (double)i;
    ss += (yv - mu) * (yv - mu);
  }
  const double want_lp = -0.5 * ss / (sigma * sigma) - N * std::log(sigma) -
                         0.5 * N * std::log(2.0 * M_PI);
  const Run r = run(is, is.inputs(), {});
  close("post_stdlib_target_fold lp", r.lp, want_lp, 1e-12);
  check_fd("post_stdlib_target_fold", is, is.inputs(), {});
}

// target += von_mises_lpdf(y | mu, kappa): the inlined density's loop
// selects on kappa < 7.75, a loop-invariant condition once LICM has moved
// it out, and unswitch_post_stdlib splits the loop into one copy per arm.
// Each copy gives the values and gradients of the unoptimized program on
// both sides of 7.75, at kappa 0 and at extreme finite kappa, and a bad
// argument raises the same first error.
void test_post_stdlib_unswitch_von_mises() {
  constexpr int N = 8;
  Expr call =
      fun("von_mises_lpdf", {var("y", kVec, true), var("mu"), var("kappa")});
  call.fn_suffix = mir::FnSuffix::Lpdf;
  const std::vector<Stmt> body = {target(call)};
  OuterValue y_data = vector_in(N);
  y_data.active = false;
  y_data.static_var = false;
  const std::map<std::string, OuterValue> vm_ext{
      {"y", y_data}, {"mu", scalar_in()}, {"kappa", scalar_in()}};
  std::vector<double> y;
  for (int k = 0; k < N; ++k) y.push_back(-3.0 + 0.8 * k);
  y[3] = 0.25;  // y == mu
  ModelPasses p_off;
  p_off.enabled = false;
  ModelPasses p_on;
  p_on.enabled = true;
  bool unswitched = false;
  p_on.after_stage = [&](const char* name, const Module&, uint32_t) {
    if (std::string(name) == "unswitch_post_stdlib") unswitched = true;
  };
  Island base = lower_model_body(body, vm_ext,
                                 {{"y", y}, {"mu", {0.25}}, {"kappa", {0.0}}},
                                 {}, nullptr, p_off);
  Island opt = lower_model_body(body, vm_ext,
                                {{"y", y}, {"mu", {0.25}}, {"kappa", {0.0}}},
                                {}, nullptr, p_on);
  if (!lowered("unswitch von_mises base", base) ||
      !lowered("unswitch von_mises opt", opt))
    return;
  expect_true("von_mises fired unswitch_post_stdlib", unswitched);
  const double dmax = std::numeric_limits<double>::max();
  // Every y at mu keeps lp finite at extreme kappa.
  const std::vector<double> y_mu(N, 0.25);
  struct Point {
    double mu, kappa;
    bool at_mu;
  };
  const std::vector<Point> finite{{0.25, 0.0, false},
                                  {0.25, 1e-300, false},
                                  {-1.0, 0.5, false},
                                  {0.25, 7.7, false},
                                  {0.25, std::nextafter(7.75, 0.0), false},
                                  {0.25, 7.75, false},
                                  {2.0, 7.8, false},
                                  {0.25, 30.0, false},
                                  {-2.5, 1e6, false},
                                  {0.25, 1e300, false},
                                  {0.25, dmax, false},
                                  {0.25, 0.0, true},
                                  {0.25, 7.7, true},
                                  {0.25, 7.8, true},
                                  {0.25, 1e300, true},
                                  {0.25, dmax, true}};
  const auto eval = [&](const ModelPasses& mp, double mu, double kappa,
                        const std::vector<double>& yv, std::string* error) {
    Island is = lower_model_body(body, vm_ext,
                                 {{"y", yv}, {"mu", {mu}}, {"kappa", {kappa}}},
                                 {}, nullptr, mp);
    try {
      return run(is, is.inputs(), {});
    } catch (const std::exception& e) {
      *error = e.what();
      return Run{};
    }
  };
  for (const Point& pt : finite) {
    char at[96];
    std::snprintf(at, sizeof at, "von_mises mu %g kappa %.17g%s", pt.mu,
                  pt.kappa, pt.at_mu ? " y at mu" : "");
    const std::vector<double>& yv = pt.at_mu ? y_mu : y;
    std::string eb, eo;
    const Run rb = eval(p_off, pt.mu, pt.kappa, yv, &eb);
    const Run ro = eval(p_on, pt.mu, pt.kappa, yv, &eo);
    if (!eb.empty() || !eo.empty()) {
      ++failures;
      std::printf("FAIL %s threw: '%s' / '%s'\n", at, eb.c_str(), eo.c_str());
      continue;
    }
    // Equal, or both finite and within rtol. An infinite `want` needs `got`
    // to be the same infinity: close() alone would accept any value, since
    // |got - want| <= rtol * |want| holds.
    const auto near = [](const std::string& what, double got, double want,
                         double rtol) {
      if (got == want) return;
      if (std::isinf(want) || std::isinf(got))
        report_mismatch(what, got, want, "infinities differ");
      else
        close(what, got, want, rtol);
    };
    // Stan Math's prim von_mises_lpdf loses extreme kappa (0 at 1e300,
    // NaN at DBL_MAX), where the stdlib density stays finite
    // (test_stdlib_density): it is the reference only below.
    if (pt.kappa <= 1e6) {
      const double want = stan::math::von_mises_lpdf<false>(
          Eigen::Map<const Eigen::VectorXd>(yv.data(), N), pt.mu, pt.kappa);
      near(std::string(at) + " lp (Stan Math)", ro.lp, want, 1e-13);
    }
    if (pt.at_mu)
      expect_true(std::string(at) + " finite", std::isfinite(ro.lp));
    near(std::string(at) + " lp", ro.lp, rb.lp, 1e-14);
    if (ro.grad.size() != rb.grad.size()) {
      ++failures;
      std::printf("FAIL %s gradient sizes differ\n", at);
      continue;
    }
    for (size_t k = 0; k < ro.grad.size(); ++k)
      near(std::string(at) + " grad[" + std::to_string(k) + "]", ro.grad[k],
           rb.grad[k], 1e-12);
  }
  // Bad arguments, one at a time and together: Stan Math checks y, then
  // mu, then kappa.
  std::vector<double> y_nan = y;
  y_nan[5] = std::numeric_limits<double>::quiet_NaN();
  struct Bad {
    double mu, kappa;
    bool nan_y;
  };
  const double inf = std::numeric_limits<double>::infinity();
  for (const Bad& b :
       {Bad{0.25, -1.0, false}, Bad{0.25, inf, false}, Bad{inf, 7.8, false},
        Bad{0.25, 7.8, true}, Bad{inf, -1.0, false}, Bad{0.25, -1.0, true},
        Bad{-inf, 2.0, true}}) {
    char at[96];
    std::snprintf(at, sizeof at, "von_mises mu %g kappa %g%s", b.mu, b.kappa,
                  b.nan_y ? " y NaN" : "");
    std::string eb, eo;
    eval(p_off, b.mu, b.kappa, b.nan_y ? y_nan : y, &eb);
    eval(p_on, b.mu, b.kappa, b.nan_y ? y_nan : y, &eo);
    expect_true(std::string(at) + " throws", !eb.empty() && !eo.empty());
    if (eb != eo) {
      ++failures;
      std::printf("FAIL %s error: '%s' want '%s'\n", at, eo.c_str(),
                  eb.c_str());
    }
  }
}

void test_dyn_declare_extent_effect_once() {
  // Direct MIR (no stanc3 hoisting): an effectful extent helper that adds
  // 10*x to target and returns statically known 3 forces try_dyn_declare() to
  // fall back to static declaration. It must roll back emitted IR so the
  // effect executes exactly once (grad == 10.0, not 20.0).
  FunDef ext_fn;
  ext_fn.name = "extent_lp";
  ext_fn.arg_names = {"x"};
  ext_fn.arg_views = {kReal};
  ext_fn.arg_data_only = {false};
  ext_fn.results = {kInt};
  ext_fn.body = {target(mul(lit_real(10.0), var("x"))), ret(lit_int(3))};
  FunMap funs{{"extent_lp", &ext_fn}};
  const Expr call_ext =
      fun("extent_lp", {var("x")}, kInt, Expr::Lib::UserDefined);
  std::vector<Stmt> body = {
      decl("v", "SVector", {call_ext}),
      assign("v", fun("rep_vector", {lit_real(2.0), lit_int(3)}, kVec)),
      target(fun("sum", {var("v", kVec)}))};
  ModelPasses passes;
  passes.enabled = false;
  Island is = lower_model_body(body, {{"x", scalar_in()}}, {{"x", {1.5}}}, {},
                               &funs, passes);
  if (lowered("dyn_declare_extent_effect_once", is)) {
    const Run r = run(is, is.inputs(), {});
    close("dyn_declare_extent_effect_once lp", r.lp, 21.0);
    close("dyn_declare_extent_effect_once grad", grad_of(is, r, "x"), 10.0);
  }
}

void test_m3_shipped_pipeline_parity() {
  // Exercise the shipped lower_mir_model pipeline for:
  //   1) Fast Rule C: safe Select(i <= 3, log(p), log1m(p)) folds and matches
  //      value+grad, while alternating +/-1e308 Select stays finite 0.0 (not
  //      NaN);
  //   2) Directly nested For loops (outer For + inner For with TargetAdd);
  //   3) Check-only loop with failing CheckIndex (no TargetAdd inside loop)
  //      is preserved and throws at runtime.
  auto make_ternary = [](Expr c, Expr t, Expr f) {
    Expr e;
    e.kind = Expr::TernaryIf;
    e.data_only = c.data_only && t.data_only && f.data_only;
    e.unsized = kReal;
    e.args = {std::move(c), std::move(t), std::move(f)};
    return e;
  };
  auto count_kind = [](const Module& m, OpKind kind) {
    int n = 0;
    for (const Function& f : m.functions) {
      if (!f.body.valid()) continue;
      std::function<void(RegionId)> walk = [&](RegionId r) {
        for (OpId oi : m.region(r).ops) {
          const ir::Op op = m.op(oi);
          if (op.kind == kind) ++n;
          for (int k = 0; k < op.n_regions; ++k) walk(op.region_id(k));
        }
      };
      walk(f.body);
    }
    return n;
  };
  auto run_both = [&](const std::string& tag, const std::vector<Stmt>& body,
                      const std::map<std::string, OuterValue>& ext,
                      const std::map<std::string, std::vector<double>>& vals,
                      bool expect_throw, double want_lp = 0.0,
                      bool check_want = false,
                      bool assert_rule_c_fired = false) {
    ModelPasses p_off;
    p_off.enabled = false;
    ModelPasses p_on;
    p_on.enabled = true;
    bool saw_target_fold = false;
    p_on.after_stage = [&](const char* name, const Module&, uint32_t) {
      if (std::string(name) == "fold_loop_target_terms" ||
          std::string(name) == "fold_loop_target_terms_post_stdlib")
        saw_target_fold = true;
    };

    Island base = lower_model_body(body, ext, vals, {}, nullptr, p_off);
    Island opt = lower_model_body(body, ext, vals, {}, nullptr, p_on);
    if (!lowered((tag + " base").c_str(), base)) return;
    if (!lowered((tag + " opt").c_str(), opt)) return;

    if (assert_rule_c_fired) {
      expect_true((tag + " fired fold_loop_target_terms").c_str(),
                  saw_target_fold);
      expect_true((tag + " base has For").c_str(),
                  count_kind(*base.res.program->module, OpKind::For) >= 1);
      expect_true(
          (tag + " opt folded For+Select away").c_str(),
          count_kind(*opt.res.program->module, OpKind::For) == 0 &&
              count_kind(*opt.res.program->module, OpKind::Select) == 0);
    }

    if (expect_throw) {
      bool b_threw = false, o_threw = false;
      try {
        (void)run(base, base.inputs(), {});
      } catch (const std::exception&) {
        b_threw = true;
      }
      try {
        (void)run(opt, opt.inputs(), {});
      } catch (const std::exception&) {
        o_threw = true;
      }
      expect_true((tag + " base threw").c_str(), b_threw);
      expect_true((tag + " opt threw").c_str(), o_threw);
      return;
    }

    const Run rb = run(base, base.inputs(), {});
    const Run ro = run(opt, opt.inputs(), {});
    if (check_want) {
      close((tag + " opt lp vs want").c_str(), ro.lp, want_lp, 1e-12);
    } else {
      close((tag + " lp parity").c_str(), ro.lp, rb.lp, 1e-12);
    }
    expect_true((tag + " grad size").c_str(), ro.grad.size() == rb.grad.size());
    for (size_t k = 0; k < std::min(ro.grad.size(), rb.grad.size()); ++k) {
      close((tag + " grad parity").c_str(), ro.grad[k], rb.grad[k], 1e-12);
    }
  };

  // 1a) Fast Rule C safe Select(cond(i), log(p), log1m(p)) through the shipped
  //     pipeline: 3 independent data-conditioned branches exceed the recorder's
  //     shape budget so ifs_to_selects lowers them to Select and
  //     fold_loop_target_terms Rule C folds the entire loop away.
  {
    Expr c1 = cmp("Leq__", var("i", kInt, true), lit_int(3));
    Expr c2 = cmp("Leq__", var("i", kInt, true), lit_int(6));
    Expr c3 = cmp("Equals__",
                  fun("Modulo__", {var("i", kInt, true), lit_int(2)}, kInt),
                  lit_int(0));
    std::vector<Stmt> body = {
        decl("lp", "SReal"),
        assign("lp", fun("log", {var("p")})),
        decl("l1mp", "SReal"),
        assign("l1mp", fun("log1m", {var("p")})),
        for_("i", lit_int(1), lit_int(10),
             {decl("v1", "SReal"),
              if_(c1, {assign("v1", var("lp"))}, {assign("v1", var("l1mp"))}),
              decl("v2", "SReal"),
              if_(c2, {assign("v2", var("lp"))}, {assign("v2", var("l1mp"))}),
              decl("v3", "SReal"),
              if_(c3, {assign("v3", var("lp"))}, {assign("v3", var("l1mp"))}),
              target(add(add(var("v1"), var("v2")), var("v3")))}),
    };
    run_both("shipped Rule C safe", body, {{"p", scalar_in()}}, {{"p", {0.35}}},
             false, 0.0, false, true);
  }

  // 1b) Rule C unsafe alternating +/-1e308 Select -> stays finite 0.0.
  {
    Expr is_odd = cmp("Equals__",
                      fun("Modulo__", {var("i", kInt, true), lit_int(2)}, kInt),
                      lit_int(1));
    Expr sel = make_ternary(is_odd, var("x"), fun("PMinus__", {var("x")}));
    std::vector<Stmt> body = {for_("i", lit_int(1), lit_int(8), {target(sel)})};
    run_both("shipped Rule C +/-1e308", body, {{"x", scalar_in()}},
             {{"x", {1e308}}}, false, 0.0, true);
  }

  // 2) Directly nested For loops with TargetAdd.
  {
    std::vector<Stmt> body = {
        for_("i", lit_int(1), lit_int(3),
             {for_("j", lit_int(1), lit_int(4),
                   {target(fun("log", {var("p")}))}),
              target(fun("log1m", {var("p")}))}),
    };
    run_both("shipped nested For", body, {{"p", scalar_in()}}, {{"p", {0.4}}},
             false);
  }

  // 3) Failing CheckIndex inside a check-only loop (no TargetAdd inside loop).
  {
    OuterValue vv = vector_in(3);
    vv.active = false;
    vv.static_var = false;
    // Loop i = 1..4 reads v[i] into a local (triggers CheckIndex bound 3 at
    // i = 4) with NO TargetAdd inside the loop.
    std::vector<Stmt> body = {
        decl("acc", "SReal"),
        assign("acc", lit_real(0.0)),
        for_("i", lit_int(1), lit_int(4),
             {assign("acc", index(var("v", kVec, true),
                                  {single(var("i", kInt, true))}))}),
        target(var("x")),
    };
    run_both("shipped failing check-only CheckIndex", body,
             {{"x", scalar_in()}, {"v", vv}},
             {{"x", {1.0}}, {"v", {10.0, 20.0, 30.0}}}, true);
  }
}

#if defined(STANLI_EMBED_STANC) || defined(STANLI_HAS_TEST_STANC)
void test_audit_regressions_source() {
  // P1.1: void _lp UDF argument gradient propagates to parameters.
  {
    const std::string code = R"(
      functions {
        void add_quad_lp(real x) {
          target += -0.5 * x * x;
        }
      }
      parameters { real x; }
      model { add_quad_lp(x); }
    )";
    for (int native = 0; native <= 1; ++native) {
      const SourceRun r =
          run_source("p1_1_void_lp_udf", code, "{}", {2.0}, native != 0);
      close("p1_1 lp", r.lp, -2.0, 1e-10);
      if (r.grad.size() == 1) close("p1_1 grad", r.grad[0], -2.0, 1e-10);
    }
  }
  // P1.2: dynamic gp_exp_quad_cov with subnormal rho and coincident points.
  {
    const std::string code = R"(
      data { int N; array[N] real x; }
      parameters { real alpha; real rho; }
      model {
        matrix[N, N] K = gp_exp_quad_cov(x, alpha, rho);
        target += sum(K);
      }
    )";
    const std::string data = R"({"N":2,"x":[0.0,0.0]})";
    for (int native = 0; native <= 1; ++native) {
      const SourceRun r = run_source("p1_2_gp_subnormal_rho", code, data,
                                     {2.0, 1e-160}, native != 0);
      if (!std::isfinite(r.lp) || std::fabs(r.lp - 16.0) > 1e-10) {
        ++failures;
        std::printf("FAIL p1_2 lp native=%d got=%g err=%s\n", native, r.lp,
                    r.error.c_str());
      }
      if (r.grad.size() != 2 || !std::isfinite(r.grad[0]) ||
          !std::isfinite(r.grad[1])) {
        ++failures;
        std::printf("FAIL p1_2 grad non-finite native=%d\n", native);
      }
    }
    // Distinct tiny points with subnormal rho and active x & rho must retain
    // exact scaled-distance value and gradients (not underflow to 0).
    const std::string active_x_code = R"(
      parameters { vector[2] x; real rho; }
      model {
        array[2] real xa = {x[1], x[2]};
        matrix[2, 2] K = gp_exp_quad_cov(xa, 1.0, rho);
        target += K[1, 2];
      }
    )";
    for (int native = 0; native <= 1; ++native) {
      const SourceRun r =
          run_source("p1_2_gp_subnormal_active_x", active_x_code, "{}",
                     {0.0, 1e-160, 1e-160}, native != 0);
      const double want_k = std::exp(-0.5);
      const double want_g = want_k / 1e-160;
      close("p1_2 active_x K[1,2]", r.lp, want_k, 1e-12);
      if (r.grad.size() != 3) {
        ++failures;
        std::printf("FAIL p1_2 active_x grad size=%zu err=%s\n", r.grad.size(),
                    r.error.c_str());
      } else {
        close("p1_2 active_x d/dx1", r.grad[0], want_g, want_g * 1e-12);
        close("p1_2 active_x d/dx2", r.grad[1], -want_g, want_g * 1e-12);
        close("p1_2 active_x d/drho", r.grad[2], want_g, want_g * 1e-12);
      }
      // Sub-underflow d2_s with non-zero difference: x={0, 1e-322}, rho=1e-160.
      const SourceRun r_tiny =
          run_source("p1_2_gp_tiny_diff", active_x_code, "{}",
                     {0.0, 1e-322, 1e-160}, native != 0);
      const double want_tiny_g = (1e-322 / 1e-160) / 1e-160;
      if (r_tiny.grad.size() == 3) {
        close("p1_2 tiny_diff d/dx1", r_tiny.grad[0], want_tiny_g, 1e-6);
        close("p1_2 tiny_diff d/dx2", r_tiny.grad[1], -want_tiny_g, 1e-6);
      }
      // Multiply u*u before dividing by rho: x={0, 1e-311}, rho=1e-310.
      const std::string rho_only_code = R"(
        data { array[2] real xa; }
        parameters { real rho; }
        model {
          matrix[2, 2] K = gp_exp_quad_cov(xa, 1.0, rho);
          target += K[1, 2];
        }
      )";
      const SourceRun r_311 =
          run_source("p1_2_gp_rho_310", rho_only_code, R"({"xa":[0.0,1e-311]})",
                     {1e-310}, native != 0);
      const double want_311 = (std::exp(-0.005) * 0.01) / 1e-310;
      if (r_311.grad.size() == 1)
        close("p1_2 rho_310 d/drho", r_311.grad[0], want_311, want_311 * 1e-12);
      // Avoid underflow of factor * (u * u) at sigma=1e-100, x={0,1e-300},
      // rho=1e-200 (true d/drho = 1e-200).
      const std::string tiny_sigma_code = R"(
        data { array[2] real xa; }
        parameters { real rho; }
        model {
          matrix[2, 2] K = gp_exp_quad_cov(xa, 1e-100, rho);
          target += K[1, 2];
        }
      )";
      const SourceRun r_tiny_sig =
          run_source("p1_2_gp_tiny_sigma", tiny_sigma_code,
                     R"({"xa":[0.0,1e-300]})", {1e-200}, native != 0);
      const double want_tiny_sig = 1e-200;
      if (r_tiny_sig.grad.size() == 1)
        close("p1_2 tiny_sigma d/drho", r_tiny_sig.grad[0], want_tiny_sig,
              want_tiny_sig * 1e-12);
      // Tiny-rho forward early return still validates finiteness of x.
      const SourceRun r_inf = run_source(
          "p1_2_gp_inf_x", active_x_code, "{}",
          {0.0, std::numeric_limits<double>::infinity(), 1e-160}, native != 0);
      if (r_inf.error.empty()) {
        ++failures;
        std::printf("FAIL p1_2 inf_x did not reject native=%d\n", native);
      }
    }
  }
  // P1.3: dynamic log_softmax shifts before subtracting log_sum_exp.
  {
    const std::string code = R"(
      data { int N; vector[N] v; }
      parameters { real x; }
      model {
        vector[N] y = log_softmax(v + x);
        target += y[1] + y[2];
      }
    )";
    const std::string data = R"({"N":2,"v":[1e16,1e16]})";
    for (int native = 0; native <= 1; ++native) {
      const SourceRun r =
          run_source("p1_3_dyn_log_softmax", code, data, {0.0}, native != 0);
      close("p1_3 lp", r.lp, -2.0 * std::log(2.0), 1e-12);
    }
  }
  // B4: diag_matrix of a dynamic/bounded vector expression.
  {
    const std::string code = R"(
      functions {
        vector scale_v(vector v, real s) { return s * v; }
      }
      data { int N; vector[N] v; }
      parameters { real s; }
      model {
        matrix[N, N] D = diag_matrix(scale_v(v, s));
        target += trace(D);
      }
    )";
    const std::string data = R"({"N":3,"v":[1.0,2.0,3.0]})";
    for (int native = 0; native <= 1; ++native) {
      const SourceRun r =
          run_source("b4_diag_matrix_expr", code, data, {2.0}, native != 0);
      close("b4 lp", r.lp, 12.0, 1e-10);
      if (r.grad.size() == 1) close("b4 grad", r.grad[0], 6.0, 1e-10);
    }
  }
  // B6: dynamic dirichlet validates alpha before theta and handles tiny alpha.
  {
    const std::string code = R"(
      data { int N; vector[N] th; }
      parameters { vector[N] a; }
      model {
        target += dirichlet_lpdf(th | a);
      }
    )";
    const std::string bad_data = R"({"N":2,"th":[0.5,0.9]})";
    const SourceRun bad =
        run_source("b6_dirichlet_order", code, bad_data, {-1.0, 1.0}, false);
    if (bad.error.find("alpha") == std::string::npos &&
        bad.error.find("prior sample sizes") == std::string::npos) {
      ++failures;
      std::printf("FAIL b6 alpha-before-theta err=%s\n", bad.error.c_str());
    }
    const std::string ok_data = R"({"N":2,"th":[0.3,0.7]})";
    const double a = 1e-10;
    const double expected = std::lgamma(2.0 * a) - 2.0 * std::lgamma(a) +
                            (a - 1.0) * (std::log(0.3) + std::log(0.7));
    for (int native = 0; native <= 1; ++native) {
      const SourceRun ok = run_source("b6_dirichlet_tiny_alpha", code, ok_data,
                                      {a, a}, native != 0);
      close("b6 tiny alpha lp", ok.lp, expected, 1e-9);
    }
  }

  // Compensated coalesced scalar adjoints inside a retained loop (>= 256
  // trips): per-trip contributions +1e16, +1.0, -1e16 to the same scalar x
  // must preserve the +1.0 term via Knuth TwoSum (grad[0] == 300.0, not 0.0).
  {
    const int T = 300;
    const std::string code = R"(
      data { int T; vector[T] big; vector[T] mid; }
      parameters { real x; }
      model {
        for (t in 1:T) {
          real a = big[t] * x;
          real b = mid[t] * x;
          real c = -big[t] * x;
          target += a + b + c;
        }
      }
    )";
    std::string data = "{\"T\": " + std::to_string(T) + ", \"big\": [";
    for (int i = 0; i < T; ++i) data += (i ? "," : "") + std::string("1e16");
    data += "], \"mid\": [";
    for (int i = 0; i < T; ++i) data += (i ? "," : "") + std::string("1.0");
    data += "]}";
    for (int native = 0; native <= 1; ++native) {
      if (native && !jit_available()) break;
      const std::string tag =
          native ? "comp_scalar_adj (native)" : "comp_scalar_adj (interp)";
      const SourceRun r =
          run_source("comp_scalar_adj", code, data, {0.7}, native != 0);
      expect_true(tag + " runs: " + r.error, r.error.empty());
      expect_eq(tag + " engine", r.native, native != 0);
      expect_true(tag + " retains loop", r.loops >= 1);
      if (r.error.empty() && !r.grad.empty())
        close(tag + " grad[0]", r.grad[0], static_cast<double>(T), 1e-10);
    }
  }

  // Compensated retained-loop scalar adjoints with near-DBL_MAX cancellation
  // (a = -0x1.8p971, b = DBL_MAX, c = -fl(a + b)): in reverse order (p3 -> p2
  // -> p1), a + b is finite (0x1.ffffffffffffep1023) while (s - a) overflows;
  // sequential two_sum_error_safe must preserve the exact residual -0x1p970
  // (~-9.9792015476736e291) rather than losing it to overflow.
  {
    const int T = 260;
    const double a_val = -0x1.8p971;
    const double b_val = std::numeric_limits<double>::max();
    const double c_val = -(a_val + b_val);
    const std::string code = R"(
      data { int T; vector[T] av; vector[T] bv; vector[T] cv; }
      parameters { real x; }
      model {
        for (t in 1:T) {
          target += cv[t] * x;
          target += bv[t] * x;
          target += av[t] * x;
        }
      }
    )";
    char a_str[64], b_str[64], c_str[64];
    std::snprintf(a_str, sizeof(a_str), "%.17g", a_val);
    std::snprintf(b_str, sizeof(b_str), "%.17g", b_val);
    std::snprintf(c_str, sizeof(c_str), "%.17g", c_val);
    auto make_vec = [&](const char* last) {
      std::string out = "[";
      for (int i = 0; i < T; ++i) {
        if (i) out += ",";
        out += (i == T - 1) ? last : "0.0";
      }
      out += "]";
      return out;
    };
    const std::string data =
        "{\"T\": " + std::to_string(T) + ", \"av\": " + make_vec(a_str) +
        ", \"bv\": " + make_vec(b_str) + ", \"cv\": " + make_vec(c_str) + "}";
    const double want_grad = a_val + (b_val + c_val);  // -0x1p970
    for (int native = 0; native <= 1; ++native) {
      if (native && !jit_available()) break;
      const std::string tag = native ? "comp_scalar_near_max (native)"
                                     : "comp_scalar_near_max (interp)";
      const SourceRun r =
          run_source("comp_scalar_near_max", code, data, {0.0}, native != 0);
      expect_true(tag + " runs: " + r.error, r.error.empty());
      expect_eq(tag + " engine", r.native, native != 0);
      expect_true(tag + " retains loop", r.loops >= 1);
      if (r.error.empty() && !r.grad.empty())
        close(tag + " grad[0]", r.grad[0], want_grad, 1e-12);
    }
  }
}

void test_stage2b_lowering_contracts_source() {
  // 1. Evaluate-once call dispatch: effectful _lp UDF passed to diag_matrix,
  //    quad_form_diag, sum, and dot_product (both static and dynamic) must
  //    evaluate strictly once without recursive redispatch (Bug B4).
  {
    const std::string code = R"(
      functions {
        vector bump_lp(vector v, real s) {
          target += 10.0 * s;
          return s * v;
        }
      }
      data { int N; int k_in; vector[N] v; matrix[N, N] M; }
      parameters { real s; }
      model {
        int k = k_in;
        if (s > 1e9) k = 1;
        // Static arguments: diag_matrix + quad_form_diag + sum + dot_product.
        matrix[N, N] D_st = diag_matrix(bump_lp(v, s));
        matrix[N, N] Q_st = quad_form_diag(M, bump_lp(v, s));
        real s_st = sum(bump_lp(v, s));
        real dp_st = dot_product(bump_lp(v, s), v);
        // Dynamic arguments: diag_matrix + quad_form_diag + sum + dot_product.
        matrix[k, k] D_dy = diag_matrix(bump_lp(v[1:k], s));
        matrix[k, k] Q_dy = quad_form_diag(M[1:k, 1:k], bump_lp(v[1:k], s));
        real s_dy = sum(bump_lp(v[1:k], s));
        real dp_dy = dot_product(bump_lp(v[1:k], s), v[1:k]);
        target += trace(D_st) + trace(Q_st) + s_st + dp_st
                  + trace(D_dy) + trace(Q_dy) + s_dy + dp_dy;
      }
    )";
    // N=3, k=2, v=[1,2,3], M=I_3, s=2.0:
    // 8 calls to bump_lp -> 8 * 10 * s = 80*s
    // static: trace(D_st)=6s, trace(Q_st)=(1+4+9)s^2=14s^2, s_st=6s, dp_st=14s
    // dynamic (k=2): trace(D_dy)=3s, trace(Q_dy)=(1+4)s^2=5s^2, s_dy=3s,
    // dp_dy=5s total lp(s) = 19*s^2 + 117*s; at s=2: lp = 76 + 234 = 310, d/ds
    // = 76 + 117 = 193.
    const std::string data =
        R"({"N":3,"k_in":2,"v":[1.0,2.0,3.0],"M":[[1,0,0],[0,1,0],[0,0,1]]})";
    for (int native = 0; native <= 1; ++native) {
      if (native && !jit_available()) break;
      const SourceRun r =
          run_source("stage2b_call_arg_once", code, data, {2.0}, native != 0);
      expect_true("stage2b_call_arg_once runs: " + r.error, r.error.empty());
      close("stage2b_call_arg_once lp", r.lp, 310.0, 1e-10);
      expect_eq("stage2b_call_arg_once grad size", r.grad.size(), size_t{1});
      if (r.grad.size() == 1)
        close("stage2b_call_arg_once grad", r.grad[0], 193.0, 1e-10);
    }
  }

  // 2. LoweringTransaction RAII: nested speculative extent fallback inside a
  //    loop and branch preserves enclosing scope bindings cleanly (Bug B5).
  {
    const std::string code = R"(
      data { int N; int k_in; }
      parameters { real x; }
      model {
        real acc = 0;
        for (i in 1:N) {
          int m = i;
          if (x > 1e9) m = k_in;
          vector[m] buf = rep_vector(x + i, m);
          acc += sum(buf);
        }
        target += acc;
      }
    )";
    // N=3, x=1.5: i=1 -> 1*(2.5)=2.5, i=2 -> 2*(3.5)=7.0, i=3 -> 3*(4.5)=13.5
    // total = 23.0, d/dx = 1 + 2 + 3 = 6.0.
    const std::string data = R"({"N":3,"k_in":1})";
    for (int native = 0; native <= 1; ++native) {
      if (native && !jit_available()) break;
      const SourceRun r =
          run_source("stage2b_lowering_tx", code, data, {1.5}, native != 0);
      expect_true("stage2b_lowering_tx runs: " + r.error, r.error.empty());
      close("stage2b_lowering_tx lp", r.lp, 23.0, 1e-10);
      expect_eq("stage2b_lowering_tx grad size", r.grad.size(), size_t{1});
      if (r.grad.size() == 1)
        close("stage2b_lowering_tx grad", r.grad[0], 6.0, 1e-10);
    }
  }

  // 3. ReductionPlan dynamic parity:
  //    - cancellation-sensitive dynamic non-AD mean uses compensated OP_MEAN
  //    - dynamic dot_product, dot_self, and 1D var-array variance match static.
  {
    const std::string code = R"(
      data { int N; int k_in; vector[N] big; vector[N] w; }
      parameters { real s; array[N] real xa; vector[N] xv; }
      model {
        int k = k_in;
        if (s > 1e9) k = 2;
        real m_dyn = mean(big[1:k]);
        real dp_dyn = dot_product(xv[1:k], w[1:k]);
        real ds_dyn = dot_self(xv[1:k]);
        real var_dyn = variance(xa[1:k]);
        target += s * m_dyn + dp_dyn + ds_dyn + var_dyn;
      }
    )";
    // big=[1e16, 1.0, -1e16, 1.0] -> exact compensated mean = 0.5 (naive =
    // 0.25). w=[1, 2, 3, 4], s=3.0, xa=[1, 2, 4, 5], xv=[1, -1, 2, 0] m_dyn =
    // 0.5 -> s * m_dyn = 1.5, d/ds = 0.5 dp_dyn = 1 - 2 + 6 + 0 = 5.0 ds_dyn =
    // 1 + 1 + 4 + 0 = 6.0 xa mean = 3.0, diffs = [-2,-1,1,2], ss = 10, var =
    // 10/3 d(var)/d(xa) = 2*(xa - mean)/3 = [-4/3, -2/3, 2/3, 4/3]
    const std::string data =
        R"({"N":4,"k_in":4,"big":[1e16,1.0,-1e16,1.0],"w":[1.0,2.0,3.0,4.0]})";
    const std::vector<double> theta = {3.0, 1.0,  2.0, 4.0, 5.0,
                                       1.0, -1.0, 2.0, 0.0};
    const double want_lp = 1.5 + 5.0 + 6.0 + 10.0 / 3.0;
    for (int native = 0; native <= 1; ++native) {
      if (native && !jit_available()) break;
      const SourceRun r =
          run_source("stage2b_reduction_plan", code, data, theta, native != 0);
      expect_true("stage2b_reduction_plan runs: " + r.error, r.error.empty());
      close("stage2b_reduction_plan lp", r.lp, want_lp, 1e-10);
      expect_eq("stage2b_reduction_plan grad size", r.grad.size(), size_t{9});
      if (r.grad.size() == 9) {
        close("stage2b_reduction_plan d/ds (compensated mean)", r.grad[0], 0.5,
              1e-12);
        close("stage2b_reduction_plan d/dxa[1]", r.grad[1], -4.0 / 3.0, 1e-10);
        close("stage2b_reduction_plan d/dxa[4]", r.grad[4], 4.0 / 3.0, 1e-10);
        close("stage2b_reduction_plan d/dxv[1]", r.grad[5], 1.0 + 2.0, 1e-10);
        close("stage2b_reduction_plan d/dxv[3]", r.grad[7], 3.0 + 4.0, 1e-10);
      }
    }
  }

  // 4. Dynamic dirichlet and multinomial_logit lowered via stdlib
  // .stanfunctions:
  //    covers normal, empty (k=0), propto pruning, row_vector overload, and
  //    domain rejection on both interp & native.
  {
    const std::string code = R"(
      data { int N; int k_in; array[N] int ns; vector[N] alpha; }
      parameters { simplex[N] th; vector[N] beta; }
      model {
        int k = k_in;
        if (beta[1] > 1e9) k = 0;
        vector[k] ts = th[1:k] / sum(th[1:k]);
        target += multinomial_logit_lpmf(ns[1:k] | beta[1:k]);
        target += multinomial_logit_lupmf(ns[1:k] | beta[1:k]);
        target += dirichlet_lupdf(ts | alpha[1:k]);
        target += dirichlet_lpdf(ts' | alpha[1:k]');
      }
    )";
    const std::string data =
        R"({"N":3,"k_in":3,"ns":[2,0,1],"alpha":[1.5,2.5,3.5]})";
    // Constrained th = [0.2, 0.3, 0.5] -> use unconstrained simplex coords via
    // checking interp vs native parity and empty k=0 handling.
    const SourceRun ri = run_source("stage2b_dyn_stdlib_dist", code, data,
                                    {0.1, -0.2, 0.3, -0.4, 0.5}, false);
    expect_true("stage2b_dyn_stdlib_dist interp: " + ri.error,
                ri.error.empty());
    expect_eq("stage2b_dyn_stdlib_dist interp grad len", ri.grad.size(),
              size_t{5});
    if (jit_available()) {
      const SourceRun rn = run_source("stage2b_dyn_stdlib_dist", code, data,
                                      {0.1, -0.2, 0.3, -0.4, 0.5}, true);
      expect_true("stage2b_dyn_stdlib_dist native: " + rn.error,
                  rn.error.empty());
      close("stage2b_dyn_stdlib_dist lp parity", rn.lp, ri.lp, 1e-12);
      expect_eq("stage2b_dyn_stdlib_dist native grad len", rn.grad.size(),
                size_t{5});
      for (size_t i = 0; i < std::min(rn.grad.size(), ri.grad.size()); ++i)
        close("stage2b_dyn_stdlib_dist grad parity", rn.grad[i], ri.grad[i],
              1e-11);
    }
    // Empty k=0 dynamic multinomial_logit_lpmf returns 0.
    const std::string empty_mn = R"(
      data { int N; int k_in; array[N] int ns; }
      parameters { vector[N] beta; }
      model {
        int k = k_in;
        if (beta[1] > 1e9) k = 1;
        target += multinomial_logit_lpmf(ns[1:k] | beta[1:k])
                  - 0.5 * dot_self(beta);
      }
    )";
    for (int native = 0; native <= 1; ++native) {
      if (native && !jit_available()) break;
      const SourceRun re = run_source("stage2b_dyn_mn_empty", empty_mn,
                                      R"({"N":2,"k_in":0,"ns":[1,2]})",
                                      {1.0, -2.0}, native != 0);
      expect_true("stage2b_dyn_mn_empty runs: " + re.error, re.error.empty());
      close("stage2b_dyn_mn_empty lp", re.lp, -2.5, 1e-12);
      expect_eq("stage2b_dyn_mn_empty grad size", re.grad.size(), size_t{2});
    }
    // Negative count rejects in dynamic multinomial_logit_lpmf.
    const SourceRun rbad =
        run_source("stage2b_dyn_mn_neg", empty_mn,
                   R"({"N":2,"k_in":2,"ns":[-1,2]})", {1.0, -2.0}, false);
    expect_true("stage2b_dyn_mn_neg rejects", !rbad.error.empty());

    // Zero count with wide finite logits [1e308, -1e308] must not produce
    // 0 * (-inf) = NaN in dynamic or static multinomial_logit_lpmf.
    const std::string wide_mn = R"(
      data { int N; int k_in; array[N] int ns; }
      parameters { vector[N] beta; }
      model {
        int k = k_in;
        if (beta[1] < -1e309) k = 1;
        target += multinomial_logit_lpmf(ns[1:k] | beta[1:k]);
      }
    )";
    for (int native = 0; native <= 1; ++native) {
      if (native && !jit_available()) break;
      const SourceRun rw = run_source("stage2b_dyn_mn_wide_zero", wide_mn,
                                      R"({"N":2,"k_in":2,"ns":[1,0]})",
                                      {1e308, -1e308}, native != 0);
      expect_true("stage2b_dyn_mn_wide_zero runs: " + rw.error,
                  rw.error.empty());
      close("stage2b_dyn_mn_wide_zero lp", rw.lp, 0.0, 1e-12);
      expect_eq("stage2b_dyn_mn_wide_zero grad size", rw.grad.size(),
                size_t{2});
      if (rw.grad.size() == 2) {
        close("stage2b_dyn_mn_wide_zero grad[0]", rw.grad[0], 0.0, 1e-12);
        close("stage2b_dyn_mn_wide_zero grad[1]", rw.grad[1], 0.0, 1e-12);
      }
    }
  }
}

void test_dyn_fused_slice_matmul_and_fusion_source() {
  // 1. Active M[keep[1:n]] * beta and active y[keep[1:n]] for both n > 0 and
  //    n == 0, verified against analytical values/gradients on interp and JIT.
  {
    const std::string code = R"(
      data { int N; int P; array[N] int keep; int n_in; }
      parameters { matrix[N, P] M; vector[P] beta; vector[N] y; }
      model {
        int n = n_in;
        if (beta[1] > 1e9) n = 0;
        if (n > 0) {
          vector[n] mu = M[keep[1:n]] * beta;
          vector[n] ys = y[keep[1:n]];
          target += -0.5 * dot_self(ys - mu);
        } else {
          vector[n] mu = M[keep[1:n]] * beta;
          vector[n] ys = y[keep[1:n]];
          target += sum(mu) + sum(ys);
        }
      }
    )";
    // N=3, P=2, keep=[3, 1, 2], n=2 -> selects rows 3 (idx 2) and 1 (idx 0).
    // M = [[1, 2], [3, 4], [5, 6]], beta = [0.5, -1.0], y = [10, 20, 30]
    // row 3: 5*0.5 + 6*(-1) = -3.5, y[3]=30 -> diff = 33.5
    // row 1: 1*0.5 + 2*(-1) = -1.5, y[1]=10 -> diff = 11.5
    // lp = -0.5 * (33.5^2 + 11.5^2) = -0.5 * (1122.25 + 132.25) = -627.25
    const std::string data_pos = R"({"N":3,"P":2,"keep":[3,1,2],"n_in":2})";
    const std::vector<double> pt = {1, 3, 5, 2, 4, 6, 0.5, -1.0, 10, 20, 30};
    const double exp_lp = -627.25;
    // d/d(mu) = (y - mu) = [33.5, 11.5]
    const std::vector<double> exp_grad = {
        11.5 * 0.5,
        0.0,
        33.5 * 0.5,  // dM[:,0]
        11.5 * (-1.0),
        0.0,
        33.5 * (-1.0),            // dM[:,1]
        33.5 * 5.0 + 11.5 * 1.0,  // dbeta[0]
        33.5 * 6.0 + 11.5 * 2.0,  // dbeta[1]
        -11.5,
        0.0,
        -33.5  // dy
    };
    for (int native = 0; native <= 1; ++native) {
      if (native && !jit_available()) break;
      const SourceRun r =
          run_source("dyn_fused_active_pos", code, data_pos, pt, native != 0);
      expect_true("dyn_fused_active_pos runs: " + r.error, r.error.empty());
      close("dyn_fused_active_pos lp", r.lp, exp_lp, 1e-10);
      expect_eq("dyn_fused_active_pos grad size", r.grad.size(),
                exp_grad.size());
      for (size_t k = 0; k < std::min(r.grad.size(), exp_grad.size()); ++k)
        close("dyn_fused_active_pos grad", r.grad[k], exp_grad[k], 1e-9);
    }
    const std::string data_zero = R"({"N":3,"P":2,"keep":[3,1,2],"n_in":0})";
    for (int native = 0; native <= 1; ++native) {
      if (native && !jit_available()) break;
      const SourceRun r =
          run_source("dyn_fused_active_zero", code, data_zero, pt, native != 0);
      expect_true("dyn_fused_active_zero runs: " + r.error, r.error.empty());
      close("dyn_fused_active_zero lp", r.lp, 0.0, 1e-12);
      for (double g : r.grad)
        close("dyn_fused_active_zero grad", g, 0.0, 1e-12);
    }
  }

  // 2. OOB range upper bound and OOB index element reject in both interp & JIT.
  {
    const std::string code = R"(
      data { int N; int P; matrix[N, P] X; vector[N] y; array[N] int keep; int n_in; }
      parameters { vector[P] beta; }
      model {
        int n = n_in;
        if (beta[1] > 1e9) n = 1;
        vector[n] mu = X[keep[1:n]] * beta;
        vector[n] ys = y[keep[1:n]];
        target += dot_product(ys, mu);
      }
    )";
    const std::string data_oob_hi =
        R"({"N":3,"P":2,"X":[[1,2],[3,4],[5,6]],"y":[1,2,3],"keep":[1,2,3],"n_in":4})";
    const std::string data_oob_elem =
        R"({"N":3,"P":2,"X":[[1,2],[3,4],[5,6]],"y":[1,2,3],"keep":[1,99,2],"n_in":2})";
    for (int native = 0; native <= 1; ++native) {
      if (native && !jit_available()) break;
      const SourceRun r1 = run_source("dyn_fused_oob_hi", code, data_oob_hi,
                                      {0.5, -0.25}, native != 0);
      expect_true("dyn_fused_oob_hi rejects", !r1.error.empty());
      const SourceRun r2 = run_source("dyn_fused_oob_elem", code, data_oob_elem,
                                      {0.5, -0.25}, native != 0);
      expect_true("dyn_fused_oob_elem rejects", !r2.error.empty());
    }
  }

  // 3. Full segmented-threshold regression pattern (Win 1-6 fused end-to-end):
  //    verify interp == JIT == finite differences.
  {
    const std::string code = R"(
      data { int N; int P; matrix[N, P] X; vector[N] z; vector[N] y; }
      parameters { real alpha; vector[P] beta; real gamma; real tau; real<lower=0> sigma; }
      model {
        array[N] int keep_hi;
        array[N] int keep_lo;
        int nk = 0;
        int nlo = 0;
        for (i in 1:N) {
          if (z[i] > tau) {
            nk += 1;
            keep_hi[nk] = i;
          } else {
            nlo += 1;
            keep_lo[nlo] = i;
          }
        }
        if (nlo > 0) {
          vector[nlo] mu_lo = alpha + X[keep_lo[1:nlo]] * beta;
          target += normal_lpdf(y[keep_lo[1:nlo]] | mu_lo, sigma);
        }
        if (nk > 0) {
          vector[nk] z_hi = z[keep_hi[1:nk]];
          vector[nk] mu_hi = alpha + X[keep_hi[1:nk]] * beta + gamma * (z_hi - tau);
          target += normal_lpdf(y[keep_hi[1:nk]] | mu_hi, sigma);
        }
      }
    )";
    const std::string data =
        R"({"N":6,"P":2,"X":[[1,0.5],[0.2,-1],[-0.5,0.8],[1.1,0.3],[-0.9,-0.4],[0.4,1.2]],"z":[-1.2,-0.3,0.1,0.6,1.4,-0.8],"y":[0.1,-0.5,0.8,1.5,2.2,-0.4]})";
    const std::vector<double> pt = {0.2, 0.7, -0.4, 0.9, 0.0, -0.2};
    const SourceRun ri =
        run_source("dyn_seg_thresh_interp", code, data, pt, false);
    expect_true("dyn_seg_thresh_interp runs: " + ri.error, ri.error.empty());
    if (jit_available()) {
      const SourceRun rj =
          run_source("dyn_seg_thresh_jit", code, data, pt, true);
      expect_true("dyn_seg_thresh_jit runs: " + rj.error, rj.error.empty());
      close("dyn_seg_thresh lp interp==jit", ri.lp, rj.lp, 1e-11);
      expect_eq("dyn_seg_thresh grad size", ri.grad.size(), rj.grad.size());
      for (size_t k = 0; k < std::min(ri.grad.size(), rj.grad.size()); ++k)
        close("dyn_seg_thresh grad interp==jit", ri.grad[k], rj.grad[k], 1e-10);
    }
    const double eps = 1e-6;
    for (size_t k = 0; k < pt.size() && k < ri.grad.size(); ++k) {
      std::vector<double> pp = pt, pm = pt;
      pp[k] += eps;
      pm[k] -= eps;
      const double fd = (run_source("dyn_seg_fd_p", code, data, pp, false).lp -
                         run_source("dyn_seg_fd_m", code, data, pm, false).lp) /
                        (2.0 * eps);
      close("dyn_seg_thresh grad vs fd", ri.grad[k], fd, 1e-6);
    }
  }

  // 4. Multi-dim initialized dynamic declaration must still validate product
  //    overflow BEFORE running initializer side effects.
  {
    const std::string code = R"(
      functions {
        matrix bad_init(int n) {
          reject("INIT_SIDE_EFFECT");
          return rep_matrix(0.0, n, n);
        }
      }
      data { int k_in; }
      parameters { real x; }
      model {
        int k = k_in;
        if (x > 1e9) k = 1;
        matrix[k, k] M = bad_init(k);
        target += M[1, 1] * x;
      }
    )";
    const std::string data = R"({"k_in":2147483647})";
    for (int native = 0; native <= 1; ++native) {
      if (native && !jit_available()) break;
      std::string err;
      try {
        const SourceRun r = run_source("dyn_multidim_overflow_order", code,
                                       data, {0.5}, native != 0);
        err = r.error;
      } catch (const std::exception& e) {
        err = e.what();
      }
      expect_true("dyn_multidim_overflow_order rejects", !err.empty());
      expect_true("dyn_multidim_overflow_order rejects overflow: " + err,
                  err.find("overflow") != std::string::npos);
      expect_true(
          "dyn_multidim_overflow_order rejects BEFORE initializer: " + err,
          err.find("INIT_SIDE_EFFECT") == std::string::npos);
    }
  }
}
#endif

void test_laplace_ll_contracts() {
  // ll_fun(theta, k) = theta[k] (exercises runtime-int ToI32 cast & !is_int
  // activity mask inside ll_eta).
  FunDef ll;
  ll.name = "ll_idx";
  ll.arg_names = {"theta", "k"};
  ll.arg_views = {kVec, kInt};
  ll.results = {kReal};
  ll.body = {ret(index(var("theta", kVec), {single(var("k", kInt))}, kReal))};
  FunMap funs;

  // 1. Dynamic callback argument with rank == 0 must be refused.
  {
    std::vector<CallbackArg> args(1);
    args[0].is_dyn = true;
    args[0].rank = 0;
    const LaplaceLlResult res =
        compile_laplace_ll_programs(ll, funs, 3, args, {}, false);
    if (res.ok || res.why.find("dynamic") == std::string::npos) {
      ++failures;
      std::printf("FAIL LaplaceLl dyn invalid rank refusal: ok=%d why=%s\n",
                  res.ok, res.why.c_str());
    }
  }

  // 2. Runtime integer in ll_eta casts to I32 and stays inactive.
  {
    std::vector<CallbackArg> args(1);
    args[0].is_int = true;
    args[0].is_param = true;
    args[0].len = 1;
    const LaplaceLlResult res =
        compile_laplace_ll_programs(ll, funs, 3, args, {}, true);
    if (!res.ok) {
      ++failures;
      std::printf("FAIL LaplaceLl runtime int: %s\n", res.why.c_str());
    } else {
      StanLirRunner r(res.primal, false);
      const std::vector<double> in{10.0, 20.0, 30.0, 2.0};
      double lp = 0.0;
      std::vector<double> grad(4, -99.0);
      full_jacobian(r, in.data(), &lp, grad.data());
      close("LaplaceLl runtime int value", lp, 20.0);
      close("LaplaceLl runtime int g0", grad[0], 0.0);
      close("LaplaceLl runtime int g1", grad[1], 1.0);
      close("LaplaceLl runtime int g2", grad[2], 0.0);
      close("LaplaceLl runtime int gk", grad[3], 0.0);
    }
  }
}

int main() {
  const std::pair<const char*, void (*)()> cases[] = {
      {"if_else", test_if_else},
      {"reads_before_write", test_reads_before_write},
      {"special_functions", test_special_functions},
      {"lgamma_bits", test_lgamma_bits},
      {"densities", test_densities},
      {"transforms_extrema", test_transforms_extrema},
      {"more_review", test_more_review},
      {"loops", test_loops},
      {"model_loop_refusal", test_model_loop_refusal},
      {"model_loop_snapshot_unroll", test_model_loop_snapshot_unroll},
      {"model_rolled_discrete_outcomes", test_model_rolled_discrete_outcomes},
      {"model_rolled_discrete_outcome_edges",
       test_model_rolled_discrete_outcome_edges},
      {"model_loop_refusal_no_tls", test_model_loop_refusal_no_tls},
      {"break_continue", test_break_continue},
      {"function_return", test_function_return},
      {"target_messages", test_target_messages},
      {"indexing", test_indexing},
      {"chained_single_index", test_chained_single_index},
      {"kernels", test_kernels},
      {"checks_and_matrix_functions", test_checks_and_matrix_functions},
      {"more_checks_and_kernels", test_more_checks_and_kernels},
      {"dot_self_variant", test_dot_self_variant},
      {"static_var", test_static_var},
      {"refusals", test_refusals},
      {"ode_callback", test_ode_callback},
      {"dae_algebra_quadrature", test_dae_algebra_quadrature},
      {"nested_runner", test_nested_runner},
      {"callback_parity", test_callback_parity},
      {"fused_jacobian_loops", test_fused_jacobian_loops},
      {"fused_jacobian_single_sweep", test_fused_jacobian_single_sweep},
      {"direct_and_mask", test_direct_and_mask},
      {"reentrant_runners", test_reentrant_runners},
      {"values_compile_lazily", test_values_compile_lazily},
      {"kernel_call", test_kernel_call},
      {"runtime_range_kernels", test_runtime_range_kernels},
      {"int_loop_search", test_int_loop_search},
      {"ode_callback_div", test_ode_callback_div},
      {"ode_callback_erfc", test_ode_callback_erfc},
      {"checked_log1p_log1m", test_checked_log1p_log1m},
      {"runtime_range_dot", test_runtime_range_dot},
#if defined(STANLI_EMBED_STANC) || defined(STANLI_HAS_TEST_STANC)
      {"runtime_range_dot_source", test_runtime_range_dot_source},
      {"svd_single_factors_source", test_svd_single_factors_source},
      {"tuple_return_udf_source", test_tuple_return_udf_source},
      {"runtime_slice_mixed_bounds_source",
       test_runtime_slice_mixed_bounds_source},
      {"bounded_rowvec_vec_matmul_source",
       test_bounded_rowvec_vec_matmul_source},
      {"dyn_solver_callbacks_source", test_dyn_solver_callbacks_source},
      {"recursive_solver_hof_source", test_recursive_solver_hof_source},
      {"parity_builtins_source", test_parity_builtins_source},
      {"dyn_bspline_and_filter_regressions_source",
       test_dyn_bspline_and_filter_regressions_source},
      {"audit_regressions_source", test_audit_regressions_source},
      {"stage2b_lowering_contracts_source",
       test_stage2b_lowering_contracts_source},
      {"dyn_fused_slice_matmul_and_fusion_source",
       test_dyn_fused_slice_matmul_and_fusion_source},
#endif
      {"log_sum_exp_nan", test_log_sum_exp_nan},
      {"slice_assign_in_place", test_slice_assign_in_place},
      {"shifted_column_slice_insert", test_shifted_column_slice_insert},
      {"post_stdlib_target_fold", test_post_stdlib_target_fold},
      {"post_stdlib_unswitch_von_mises", test_post_stdlib_unswitch_von_mises},
      {"m3_shipped_pipeline_parity", test_m3_shipped_pipeline_parity},
      {"dyn_declare_extent_effect_once", test_dyn_declare_extent_effect_once},
      {"laplace_ll_contracts", test_laplace_ll_contracts},
  };
  for (const auto& c : cases) {
    const int before = failures;
    try {
      c.second();
    } catch (const std::exception& e) {
      ++failures;
      std::printf("FAIL %s threw: %s\n", c.first, e.what());
    }
    std::printf("%s %s\n", failures == before ? "ok" : "FAILED", c.first);
  }
  return finish("test_stanlir_lower");
}
