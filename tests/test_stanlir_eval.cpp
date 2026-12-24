// The MIR decoder over the eight schools fixture, and StanLIR lowering and
// evaluation semantics (FnCheck, broadcast, indexing, assignments, transforms,
// stdlib densities, rows/cols, and diagonal).
#include "portable_mir_writer.hpp"

#include <stanli/container_shape.hpp>
#include <stanli/mir.hpp>
#include <stanli/mir_decode.hpp>
#include <stanli/stanlir_lower_mir.hpp>
#include <stanli/stanlir_runner.hpp>

#include <stan/math.hpp>

#include <cmath>
#include <cstdio>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

static int failures = 0;
static void check(bool ok, const std::string& what) {
  if (!ok) {
    ++failures;
    std::printf("FAIL %s\n", what.c_str());
  }
}

namespace {

using stanli::DataMap;
using stanli::ViewKind;
using stanli::ir::EvalExprOptions;
using stanli::ir::EvalExprResult;
using stanli::ir::OuterValue;
using stanli::ir::PrepareDataOptions;
using stanli::ir::PrepareDataResult;
using stanli::ir::StanLirRunner;
using stanli::mir::Expr;
using stanli::mir::Stmt;
using stanli::mir::Transform;
using stanli::mir::UnsizedLeaf;

struct Binding {
  OuterValue view;
  std::vector<double> vals;  // graph order
};

OuterValue make_view(ViewKind kind, std::vector<int64_t> dims,
                     ViewKind leaf = ViewKind::Flat, bool is_int = false) {
  OuterValue v;
  v.kind = kind;
  v.leaf = leaf;
  v.is_int = is_int;
  v.active = false;
  v.static_var = false;
  if (kind == ViewKind::Flat) {
    v.len = 1;
  } else {
    v.len = stanli::checked_container_size(dims, "test_stanlir_eval");
    if (kind == ViewKind::Matrix && dims.size() == 2) {
      v.rows = dims[0];
      v.cols = dims[1];
    } else if (kind == ViewKind::Array) {
      v.dims = std::move(dims);
      if (leaf == ViewKind::Matrix && v.dims.size() >= 2) {
        v.rows = v.dims[v.dims.size() - 2];
        v.cols = v.dims[v.dims.size() - 1];
      }
    }
  }
  return v;
}

class MirEnv {
 public:
  std::map<std::string, Binding> vars;

  void set_scalar(const std::string& name, double x, bool is_int = false) {
    vars[name] = {make_view(ViewKind::Flat, {}, ViewKind::Flat, is_int), {x}};
  }
  void set_vec(const std::string& name, std::vector<double> vals) {
    const int64_t n = static_cast<int64_t>(vals.size());
    vars[name] = {make_view(ViewKind::Vector, {n}), std::move(vals)};
  }
  void set_rowvec(const std::string& name, std::vector<double> vals) {
    const int64_t n = static_cast<int64_t>(vals.size());
    vars[name] = {make_view(ViewKind::RowVector, {n}), std::move(vals)};
  }
  void set_mat(const std::string& name, std::vector<double> vals, int64_t rows,
               int64_t cols) {
    vars[name] = {make_view(ViewKind::Matrix, {rows, cols}), std::move(vals)};
  }
  void set_array(const std::string& name, std::vector<double> graph_vals,
                 std::vector<int64_t> dims, ViewKind leaf,
                 bool is_int = false) {
    vars[name] = {
        make_view(ViewKind::Array, std::move(dims), leaf, is_int),
        std::move(graph_vals),
    };
  }
  void set_int_array(const std::string& name, const std::vector<int>& ser_ints,
                     std::vector<int64_t> dims) {
    const size_t outer = dims.size();
    const auto g_ints =
        ser_ints.empty() ? std::vector<int>{}
                         : stanli::graph_container_order(ser_ints, dims, outer);
    std::vector<double> g_vals(g_ints.begin(), g_ints.end());
    set_array(name, std::move(g_vals), std::move(dims), ViewKind::Flat, true);
  }

  EvalExprResult eval(const Expr& e, bool propto = false,
                      bool refuse_propto = false) const {
    EvalExprOptions opts;
    opts.propto = propto;
    opts.refuse_propto = refuse_propto;
    opts.bind_data = [&](const std::string& name, OuterValue* view,
                         std::vector<double>* vals) {
      auto it = vars.find(name);
      if (it == vars.end()) return false;
      *view = it->second.view;
      *vals = it->second.vals;
      return true;
    };
    EvalExprResult res = stanli::ir::eval_mir_expr(e, opts);
    if (!res.ok) throw std::runtime_error(res.why);
    return res;
  }

  void run(
      const std::vector<Stmt>& body,
      std::function<bool(const std::string&, DataMap::Entry*)> read_data = {}) {
    PrepareDataOptions opts;
    opts.refuse_propto = false;
    opts.bind_data = [&](const std::string& name, OuterValue* view,
                         std::vector<double>* vals) {
      auto it = vars.find(name);
      if (it == vars.end()) return false;
      *view = it->second.view;
      *vals = it->second.vals;
      return true;
    };
    opts.read_data = std::move(read_data);
    PrepareDataResult res =
        stanli::ir::lower_mir_prepare_data(body, 0, body.size(), opts);
    if (!res.ok) throw std::runtime_error(res.why);
    std::vector<double> flat_out;
    if (res.needs_run && res.program) {
      flat_out.resize(static_cast<size_t>(res.program->n_outputs()));
      StanLirRunner runner(res.program, /*allow_native=*/false);
      runner.forward_values(nullptr,
                            flat_out.empty() ? nullptr : flat_out.data());
    }
    std::vector<int64_t> offsets;
    if (res.program) {
      int64_t pos = 0;
      for (const auto& o : res.program->outs) {
        offsets.push_back(pos);
        pos += o.len;
      }
    }
    for (const auto& out : res.outputs) {
      Binding b;
      b.view = out.view;
      if (out.known) {
        b.vals = out.known_values;
      } else if (out.output_index >= 0 && res.program) {
        const size_t idx = static_cast<size_t>(out.output_index);
        const int64_t off = offsets[idx];
        const int64_t len = res.program->outs[idx].len;
        b.vals.assign(flat_out.begin() + off, flat_out.begin() + off + len);
      }
      vars[out.name] = std::move(b);
    }
  }
};

// Helper: outer-array depth for a ViewKind/dims.
size_t outer_rank_of(const OuterValue& v) {
  if (v.kind != ViewKind::Array) return 0;
  const size_t leaf_rank =
      v.leaf == ViewKind::Matrix                                      ? 2
      : (v.leaf == ViewKind::Vector || v.leaf == ViewKind::RowVector) ? 1
                                                                      : 0;
  return v.dims.size() - leaf_rank;
}

std::vector<double> to_serialized(const OuterValue& view,
                                  const std::vector<double>& graph_vals) {
  if (view.kind != ViewKind::Array || graph_vals.empty()) return graph_vals;
  return stanli::serialized_container_order(graph_vals, view.dims,
                                            outer_rank_of(view));
}

}  // namespace

namespace mir_checks {

Expr var(std::string name, UnsizedLeaf leaf, uint8_t depth = 0) {
  Expr e;
  e.kind = Expr::Var;
  e.name = std::move(name);
  e.unsized = {depth, leaf};
  return e;
}

Expr real(double x) {
  Expr e;
  e.kind = Expr::LitReal;
  e.lit = x;
  e.unsized.leaf = UnsizedLeaf::Real;
  e.data_only = true;
  return e;
}

Stmt fn_check(Transform::Kind relation, Expr value, Expr bound,
              std::string name = "x") {
  Stmt s;
  s.kind = Stmt::NRFunApp;
  s.fn_name = "FnCheck";
  s.fn_lib = stanli::mir::Expr::Lib::Internal;
  s.check_var_name = std::move(name);
  Transform t;
  t.kind = relation;
  t.args.push_back(bound);
  s.check_transform = std::move(t);
  s.fn_args = {std::move(value), std::move(bound)};
  return s;
}

void run() {
  // Pairwise vector bounds are legal and inclusive. A later bad element must
  // reject with the same domain-error class as Stan Math.
  {
    MirEnv env;
    env.set_vec("x", {1.0, 3.0});
    env.set_vec("lo", {1.0, 2.0});
    const Stmt s = fn_check(Transform::Lower, var("x", UnsizedLeaf::Vector),
                            var("lo", UnsizedLeaf::Vector));
    bool accepted = true;
    try {
      env.run({s});
    } catch (const std::exception&) {
      accepted = false;
    }
    check(accepted, "conformable vector lower bound is accepted");

    env.set_vec("x", {1.0, 1.5});
    bool domain = false;
    try {
      env.run({s});
    } catch (const std::domain_error& e) {
      domain = std::string(e.what()).find("x") != std::string::npos;
    } catch (const std::exception&) {
    }
    check(domain, "later pairwise lower violation is a named domain error");
  }

  // Equal flat widths do not make logical shapes interchangeable.
  {
    MirEnv env;
    env.set_vec("x", {1.0, 2.0});
    env.set_rowvec("hi", {3.0, 3.0});
    const Stmt s = fn_check(Transform::Upper, var("x", UnsizedLeaf::Vector),
                            var("hi", UnsizedLeaf::RowVector));
    bool mismatch = false;
    try {
      env.run({s});
    } catch (const std::exception&) {
      mismatch = true;
    }
    check(mismatch, "vector and row-vector bounds do not alias");
  }
  {
    MirEnv env;
    env.set_mat("x", {1.0, 2.0}, 1, 2);
    env.set_mat("hi", {3.0, 3.0}, 2, 1);
    const Stmt s = fn_check(Transform::Upper, var("x", UnsizedLeaf::Matrix),
                            var("hi", UnsizedLeaf::Matrix));
    bool mismatch = false;
    try {
      env.run({s});
    } catch (const std::exception&) {
      mismatch = true;
    }
    check(mismatch, "matrix bounds require identical dimensions");
  }

  // A one-element vector remains a container. It may pair with another
  // vector, but it is not a scalar bound for a scalar value.
  {
    MirEnv env;
    env.set_vec("x", {1.0});
    env.set_vec("lo", {1.0});
    const Stmt vectors =
        fn_check(Transform::Lower, var("x", UnsizedLeaf::Vector),
                 var("lo", UnsizedLeaf::Vector));
    bool accepted = true;
    try {
      env.run({vectors});
    } catch (const std::exception&) {
      accepted = false;
    }
    check(accepted, "length-one vector bounds remain pairwise containers");

    env.set_scalar("s", 1.0);
    const Stmt scalar = fn_check(Transform::Lower, var("s", UnsizedLeaf::Real),
                                 var("lo", UnsizedLeaf::Vector), "s");
    bool mismatch = false;
    try {
      env.run({scalar});
    } catch (const std::exception&) {
      mismatch = true;
    }
    check(mismatch, "scalar value refuses a length-one container bound");
  }

  // Stan's checks compare with !(x >= b) / !(x <= b): NaN rejects when a
  // value is visited, while an empty container performs no comparisons.
  {
    MirEnv env;
    env.set_vec("x", {});
    const Stmt empty = fn_check(Transform::Lower, var("x", UnsizedLeaf::Vector),
                                real(std::numeric_limits<double>::quiet_NaN()));
    bool accepted = true;
    try {
      env.run({empty});
    } catch (const std::exception&) {
      accepted = false;
    }
    check(accepted, "empty container check is vacuous with a NaN bound");

    env.set_vec("x", {0.0});
    bool domain = false;
    try {
      env.run({empty});
    } catch (const std::domain_error&) {
      domain = true;
    }
    check(domain, "nonempty container rejects a NaN bound");
  }
}

}  // namespace mir_checks

static std::string slurp(const char* path) {
  std::ifstream f(path);
  std::ostringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

int main(int argc, char** argv) {
  using namespace stanli;
  const char* fix = argc > 1 ? argv[1] : "tests/fixtures/es.mir";
  const std::string text = slurp(fix);
  if (text.empty()) {
    std::printf("FAIL fixture missing: %s (run from repo root)\n", fix);
    return 1;
  }
  mir::Program p = stanli::decode_program(text);

  // data block
  check(p.input_vars.size() == 3, "3 input vars");
  check(p.input_vars[0].first == "J" && p.input_vars[0].second.base == "SInt",
        "J is SInt");
  check(p.input_vars[1].first == "y" &&
            p.input_vars[1].second.base == "SVector" &&
            p.input_vars[1].second.dims.size() == 1 &&
            p.input_vars[1].second.dims[0].kind == mir::Expr::Var &&
            p.input_vars[1].second.dims[0].name == "J",
        "y is SVector[J]");

  // log_prob: find param decls
  int n_read = 0, n_target = 0;
  const mir::Stmt* tau_decl = nullptr;
  const mir::Stmt* theta_assign = nullptr;
  std::function<void(const mir::Stmt&)> walk = [&](const mir::Stmt& s) {
    if (s.kind == mir::Stmt::Decl && s.read_transform) {
      ++n_read;
      if (s.decl_id == "tau") tau_decl = &s;
    }
    if (s.kind == mir::Stmt::Assignment && s.lhs == "theta") theta_assign = &s;
    if (s.kind == mir::Stmt::TargetPE) ++n_target;
    for (const auto& k : s.body) walk(k);
  };
  for (const auto& s : p.log_prob) walk(s);

  check(n_read == 3, "3 parameter reads");
  check(tau_decl != nullptr, "tau decl found");
  if (tau_decl) {
    check(tau_decl->read_transform->kind == mir::Transform::Lower,
          "tau lower transform");
    check(tau_decl->read_transform->args.size() == 1 &&
              tau_decl->read_transform->args[0].kind == mir::Expr::LitInt &&
              tau_decl->read_transform->args[0].lit_i == 0,
          "tau lower bound 0");
  }
  check(theta_assign != nullptr, "theta assignment found");
  if (theta_assign) {
    // Shipping O1 leaves `mu + tau * theta_tilde` unfused (partial evaluation
    // is off).
    const mir::Expr& r = theta_assign->rhs;
    check(r.kind == mir::Expr::FunApp && r.name == "Plus__",
          "theta rhs Plus__");
    check(r.args.size() == 2 && r.args[0].kind == mir::Expr::Var &&
              r.args[0].name == "mu" && !r.args[0].data_only,
          "mu var autodiff");
    check(r.args.size() == 2 && r.args[1].kind == mir::Expr::FunApp &&
              r.args[1].name == "Times__" && r.args[1].args.size() == 2 &&
              r.args[1].args[0].kind == mir::Expr::Var &&
              r.args[1].args[0].name == "tau" &&
              r.args[1].args[1].kind == mir::Expr::Var &&
              r.args[1].args[1].name == "theta_tilde",
          "theta rhs tau * theta_tilde");
  }
  check(n_target == 4, "4 TargetPE statements");

  // transform_inits: the inverse of the parameter reads above. Each parameter
  // is read by name from the caller's init context and written back free,
  // carrying the transform to invert -- tau's Lower 0 is the same transform
  // its FnReadParam constrains with. write_array's own FnWriteParam carries
  // none, so a transform here is what separates the two sections.
  std::vector<const mir::Stmt*> free_writes;
  std::vector<std::string> init_reads;
  std::function<void(const mir::Stmt&)> iwalk = [&](const mir::Stmt& s) {
    if (s.kind == mir::Stmt::NRFunApp && s.fn_name == "FnWriteParam")
      free_writes.push_back(&s);
    if (s.kind == mir::Stmt::NRFunApp && s.fn_name == "FnReadData" &&
        s.fn_args.size() == 3)
      init_reads.push_back(s.fn_args[2].lit_s);
    for (const auto& k : s.body) iwalk(k);
  };
  for (const auto& s : p.transform_inits) iwalk(s);

  check(free_writes.size() == 3, "3 free writes in transform_inits");
  check(init_reads.size() == 3 && init_reads[0] == "mu" &&
            init_reads[1] == "tau" && init_reads[2] == "theta_tilde",
        "transform_inits reads each parameter by name");
  if (free_writes.size() == 3) {
    check(free_writes[0]->write_transform &&
              free_writes[0]->write_transform->kind == mir::Transform::Identity,
          "mu inverts an identity transform");
    check(free_writes[1]->write_transform &&
              free_writes[1]->write_transform->kind == mir::Transform::Lower &&
              free_writes[1]->write_transform->args.size() == 1 &&
              free_writes[1]->write_transform->args[0].kind ==
                  mir::Expr::LitInt &&
              free_writes[1]->write_transform->args[0].lit_i == 0,
          "tau inverts its lower bound 0");
    check(free_writes[2]->write_transform &&
              free_writes[2]->write_transform->kind == mir::Transform::Identity,
          "theta_tilde inverts an identity transform");
    for (const mir::Stmt* w : free_writes)
      check(!w->check_transform, "a free write carries no check transform");
  }

  size_t gq_writes = 0;
  size_t gq_writes_with_transform = 0;
  std::function<void(const mir::Stmt&)> gwalk = [&](const mir::Stmt& s) {
    if (s.kind == mir::Stmt::NRFunApp && s.fn_name == "FnWriteParam") {
      ++gq_writes;
      if (s.write_transform) ++gq_writes_with_transform;
    }
    for (const auto& k : s.body) gwalk(k);
  };
  for (const auto& s : p.generate_quantities) gwalk(s);
  check(gq_writes > 0 && gq_writes_with_transform == 0,
        "write_array writes carry no transform to invert");

  // propto flags: all four tildes emit FnLpdf true
  int n_propto = 0;
  std::function<void(const mir::Expr&)> ewalk = [&](const mir::Expr& e) {
    if (e.kind == mir::Expr::FunApp && e.fn_propto) ++n_propto;
    for (const auto& a : e.args) ewalk(a);
  };
  std::function<void(const mir::Stmt&)> swalk = [&](const mir::Stmt& s) {
    if (s.kind == mir::Stmt::TargetPE) ewalk(s.target);
    for (const auto& k : s.body) swalk(k);
  };
  for (const auto& s : p.log_prob) swalk(s);
  check(n_propto == 4, "4 propto lpdf calls");

  // The open-ended `v[2:]` index decodes as an Upfrom node.
  {
    mir::Program upfrom_program =
        stanli::decode_program(slurp("tests/fixtures/slice_upfrom_o0.mir"));
    const mir::Expr* upfrom = stanli::portable_writer::find_expr(
        upfrom_program,
        [](const mir::Expr& e) { return e.kind == mir::Expr::IndexUpfrom; });
    check(upfrom && upfrom->args.size() == 1 &&
              upfrom->args[0].kind == mir::Expr::LitInt &&
              upfrom->args[0].lit_i == 2,
          "MIR decoder preserves an Upfrom index");
  }

  // A scalar broadcasts over the container's logical geometry, including a
  // zero-width vector. Flat width alone cannot identify the scalar when the
  // vector has zero or one element.
  {
    MirEnv env;
    env.set_vec("empty", {});
    env.set_vec("one", {3.0});

    mir::Expr scalar;
    scalar.kind = mir::Expr::LitReal;
    scalar.lit = 2.0;
    scalar.unsized.leaf = mir::UnsizedLeaf::Real;
    scalar.data_only = true;
    for (const std::string& name : {"Plus__", "Times__"}) {
      for (const std::string& variable : {"empty", "one"}) {
        mir::Expr vector;
        vector.kind = mir::Expr::Var;
        vector.name = variable;
        vector.unsized.leaf = mir::UnsizedLeaf::Vector;
        vector.data_only = true;
        for (bool scalar_first : {false, true}) {
          mir::Expr call;
          call.kind = mir::Expr::FunApp;
          call.name = name;
          call.unsized.leaf = mir::UnsizedLeaf::Vector;
          call.data_only = true;
          call.args = scalar_first ? std::vector<mir::Expr>{scalar, vector}
                                   : std::vector<mir::Expr>{vector, scalar};
          const EvalExprResult got = env.eval(call);
          const size_t want_size = variable == "empty" ? 0 : 1;
          check(got.values.size() == want_size &&
                    got.view.len == (int64_t)want_size,
                name + " scalar/vector geometry");
          if (want_size)
            check(got.values[0] == (name == "Plus__" ? 5.0 : 6.0),
                  name + " scalar/vector value");
        }
      }
    }
    for (const std::string& variable : {"empty", "one"}) {
      mir::Expr vector;
      vector.kind = mir::Expr::Var;
      vector.name = variable;
      vector.unsized.leaf = mir::UnsizedLeaf::Vector;
      vector.data_only = true;
      for (int container_arg = 0; container_arg < 3; ++container_arg) {
        mir::Expr call;
        call.kind = mir::Expr::FunApp;
        call.name = "fma";
        call.unsized.leaf = mir::UnsizedLeaf::Vector;
        call.data_only = true;
        call.args = {scalar, scalar, scalar};
        call.args[(size_t)container_arg] = vector;
        const EvalExprResult got = env.eval(call);
        const size_t want_size = variable == "empty" ? 0 : 1;
        check(got.values.size() == want_size &&
                  got.view.len == (int64_t)want_size,
              "fma scalar/vector geometry");
        if (want_size)
          check(got.values[0] == (container_arg == 2 ? 7.0 : 8.0),
                "fma scalar/vector value");
      }
    }

    // Two-argument log_sum_exp / log_diff_exp are elementwise with scalar
    // broadcast; only the one-argument log_sum_exp is a reduction.
    env.set_vec("three", {1.0, 2.0, 3.0});
    {
      mir::Expr three;
      three.kind = mir::Expr::Var;
      three.name = "three";
      three.unsized.leaf = mir::UnsizedLeaf::Vector;
      three.data_only = true;
      for (const std::string& name : {"log_sum_exp", "log_diff_exp"}) {
        for (bool scalar_first : {false, true}) {
          mir::Expr call;
          call.kind = mir::Expr::FunApp;
          call.name = name;
          call.unsized.leaf = mir::UnsizedLeaf::Vector;
          call.data_only = true;
          call.args = scalar_first ? std::vector<mir::Expr>{scalar, three}
                                   : std::vector<mir::Expr>{three, scalar};
          const EvalExprResult got = env.eval(call);
          bool ok = got.values.size() == 3 && got.view.len == 3;
          for (size_t i = 0; ok && i < 3; ++i) {
            const double x = (double)(i + 1), y = 2.0;
            const double lo = scalar_first ? y : x, hi = scalar_first ? x : y;
            const double want = name == "log_sum_exp"
                                    ? stan::math::log_sum_exp(lo, hi)
                                    : stan::math::log_diff_exp(lo, hi);
            ok = got.values[i] == want ||
                 (std::isnan(got.values[i]) && std::isnan(want));
          }
          check(ok, name + " broadcasts over the container operand");
        }
      }
      // The one-argument form stays the reduction it always was.
      mir::Expr reduce;
      reduce.kind = mir::Expr::FunApp;
      reduce.name = "log_sum_exp";
      reduce.unsized.leaf = mir::UnsizedLeaf::Real;
      reduce.data_only = true;
      reduce.args = {three};
      const EvalExprResult got = env.eval(reduce);
      check(got.values.size() == 1 &&
                std::abs(got.values[0] -
                         stan::math::log_sum_exp(
                             std::vector<double>{1.0, 2.0, 3.0})) < 1e-14,
            "one-argument log_sum_exp still reduces");
    }

    // Stan's bound transforms called as functions. Data evaluation runs with
    // `jacobian__ = false`, so the `_jacobian` direction is the constrained
    // value with no other effect. Bounds broadcast: shared or one per element.
    env.set_vec("bounds", {1.5, 2.5, 3.5});
    {
      const auto container = [](const std::string& name) {
        mir::Expr e;
        e.kind = mir::Expr::Var;
        e.name = name;
        e.unsized.leaf = mir::UnsizedLeaf::Vector;
        e.data_only = true;
        return e;
      };
      const mir::Expr three = container("three");
      const mir::Expr bounds = container("bounds");
      mir::Expr upper = scalar;
      upper.lit = 5.0;
      struct Case {
        const char* name;
        bool shared_bound;
        double (*want)(double, double, double);
      };
      const Case cases[] = {
          {"lower_bound_constrain", true,
           [](double x, double b, double) {
             return stan::math::lb_constrain(x, b);
           }},
          {"lower_bound_jacobian", false,
           [](double x, double b, double) {
             return stan::math::lb_constrain(x, b);
           }},
          {"upper_bound_constrain", false,
           [](double x, double b, double) {
             return stan::math::ub_constrain(x, b);
           }},
          {"upper_bound_unconstrain", false,
           [](double x, double b, double) {
             return stan::math::ub_free(x, b);
           }},
          {"lower_upper_bound_jacobian", true,
           [](double x, double, double) {
             return x == 1.0   ? 4.193175735890014637753478
                    : x == 2.0 ? 4.642391233933647332179187
                               : 4.857722380467299657363456;
           }},
          {"offset_multiplier_unconstrain", false,
           [](double x, double b, double c) {
             return stan::math::offset_multiplier_free(x, b, c);
           }},
      };
      for (const Case& c : cases) {
        const bool ternary = std::string(c.name).find("lower_upper") == 0 ||
                             std::string(c.name).find("offset_") == 0;
        mir::Expr call;
        call.kind = mir::Expr::FunApp;
        call.name = c.name;
        call.unsized.leaf = mir::UnsizedLeaf::Vector;
        call.data_only = true;
        call.args = {three, c.shared_bound ? scalar : bounds};
        if (ternary) call.args.push_back(upper);
        const EvalExprResult got = env.eval(call);
        bool ok = got.values.size() == 3 && got.view.len == 3;
        for (size_t i = 0; ok && i < 3; ++i) {
          const double b = c.shared_bound ? 2.0 : 1.5 + (double)i;
          ok = got.values[i] == c.want((double)(i + 1), b, 5.0);
        }
        check(ok,
              std::string(c.name) + " is elementwise with a broadcast bound");
      }
      mir::Expr call;
      call.kind = mir::Expr::FunApp;
      call.name = "lower_bound_jacobian";
      call.unsized.leaf = mir::UnsizedLeaf::Real;
      call.data_only = true;
      call.args = {scalar, scalar};
      const EvalExprResult got = env.eval(call);
      check(got.values.size() == 1 &&
                got.values[0] == stan::math::lb_constrain(2.0, 2.0),
            "a scalar bound transform stays one value");
    }

    auto variable = [](const std::string& name, mir::UnsizedLeaf type) {
      mir::Expr e;
      e.kind = mir::Expr::Var;
      e.name = name;
      e.unsized = {0, type};
      e.data_only = true;
      return e;
    };
    auto times = [&](const std::string& lhs, mir::UnsizedLeaf lhs_type,
                     const std::string& rhs, mir::UnsizedLeaf rhs_type,
                     mir::UnsizedLeaf result_type) {
      mir::Expr e;
      e.kind = mir::Expr::FunApp;
      e.name = "Times__";
      e.unsized = {0, result_type};
      e.data_only = true;
      e.args = {variable(lhs, lhs_type), variable(rhs, rhs_type)};
      return env.eval(e);
    };
    env.set_mat("m11", {2.0}, 1, 1);
    env.set_mat("m12", {3.0, 4.0}, 1, 2);
    EvalExprResult matrix =
        times("m11", mir::UnsizedLeaf::Matrix, "m12", mir::UnsizedLeaf::Matrix,
              mir::UnsizedLeaf::Matrix);
    check(matrix.view.rows == 1 && matrix.view.cols == 2 &&
              matrix.values == std::vector<double>({6.0, 8.0}),
          "Times__ width-one matrix product");
    env.set_rowvec("rv1", {2.0});
    env.set_vec("v1", {3.0});
    EvalExprResult dot =
        times("rv1", mir::UnsizedLeaf::RowVector, "v1",
              mir::UnsizedLeaf::Vector, mir::UnsizedLeaf::Real);
    check(dot.view.kind == ViewKind::Flat &&
              dot.values == std::vector<double>({6.0}),
          "Times__ width-one dot product");

    env.set_vec("v2", {4.0, 5.0});
    auto refuses_elementwise =
        [&](const std::string& name, const std::string& lhs,
            const std::string& rhs, mir::UnsizedLeaf type) {
          mir::Expr call;
          call.kind = mir::Expr::FunApp;
          call.name = name;
          call.unsized = {0, type};
          call.data_only = true;
          call.args = {variable(lhs, type), variable(rhs, type)};
          if (name == "fma") call.args.push_back(scalar);
          bool refused = false;
          try {
            (void)env.eval(call);
          } catch (const std::exception&) {
            refused = true;
          }
          return refused;
        };
    for (const std::string& name : {"Plus__", "fma"}) {
      check(refuses_elementwise(name, "one", "v2", mir::UnsizedLeaf::Vector),
            name + " refuses vector[1]/vector[2] broadcast");
    }

    env.set_mat("m23", {1, 2, 3, 4, 5, 6}, 2, 3);
    env.set_mat("m32", {1, 2, 3, 4, 5, 6}, 3, 2);
    env.set_mat("m03", {}, 0, 3);
    env.set_mat("m02", {}, 0, 2);
    for (const std::string& name : {"Plus__", "fma"}) {
      check(refuses_elementwise(name, "m23", "m32", mir::UnsizedLeaf::Matrix),
            name + " refuses equal-width unequal matrix shapes");
      check(refuses_elementwise(name, "m03", "m02", mir::UnsizedLeaf::Matrix),
            name + " refuses unequal zero-width matrix shapes");
    }

    // Standalone StanLIR function calls preserve scalar/container geometry and
    // route integer arguments from structural views.
    {
      mir::FunDef scale;
      scale.name = "scale";
      scale.arg_names = {"a", "x"};
      scale.arg_views = {{0, mir::UnsizedLeaf::Real},
                         {0, mir::UnsizedLeaf::Vector}};
      scale.results = {{0, mir::UnsizedLeaf::Vector}};
      mir::Stmt returned;
      returned.kind = mir::Stmt::Return;
      returned.has_init = true;
      returned.rhs.kind = mir::Expr::FunApp;
      returned.rhs.name = "Times__";
      returned.rhs.unsized = {0, mir::UnsizedLeaf::Vector};
      returned.rhs.args = {variable("a", mir::UnsizedLeaf::Real),
                           variable("x", mir::UnsizedLeaf::Vector)};
      scale.body = {returned};
      ir::CallbackArg a0, a1;
      a0.len = 1;
      a1.len = 2;
      a1.dims = {2};
      const auto r = ir::compile_standalone_function(
          scale, {{scale.name, &scale}}, {a0, a1}, false);
      check(r.ok, "standalone scalar-broadcast function compiles");
      if (r.ok) {
        StanLirRunner run(r.program);
        const std::vector<double> in{2.0, 3.0, 4.0};
        std::vector<double> scaled(2);
        run.forward_values(in.data(), scaled.data());
        check(scaled == std::vector<double>({6.0, 8.0}),
              "standalone call scalar formal broadcasts over vector");
      }
    }
    {
      mir::FunDef routed;
      routed.name = "routed";
      routed.arg_names = {"i", "x"};
      routed.arg_views = {{0, mir::UnsizedLeaf::Int},
                          {0, mir::UnsizedLeaf::Real}};
      routed.results = {{0, mir::UnsizedLeaf::Real}};
      mir::Stmt routed_return;
      routed_return.kind = mir::Stmt::Return;
      routed_return.has_init = true;
      routed_return.rhs.kind = mir::Expr::FunApp;
      routed_return.rhs.name = "Minus__";
      routed_return.rhs.unsized = {0, mir::UnsizedLeaf::Real};
      routed_return.rhs.args = {variable("i", mir::UnsizedLeaf::Int),
                                variable("x", mir::UnsizedLeaf::Real)};
      routed.body = {routed_return};
      ir::CallbackArg a0, a1;
      a0.is_int = true;
      a0.ints = {4};
      a0.len = 1;
      a1.len = 1;
      const auto r = ir::compile_standalone_function(
          routed, {{routed.name, &routed}}, {a0, a1}, false);
      check(r.ok, "standalone int/real routed function compiles");
      if (r.ok) {
        StanLirRunner run(r.program);
        const double x = 2.5;
        double out = 0.0;
        run.forward_values(&x, &out);
        check(out == 1.5,
              "standalone call routes integer arguments from structural views");
      }
    }
    {
      mir::FunDef reduce;
      reduce.name = "reduce";
      reduce.arg_names = {"x"};
      reduce.arg_views = {{0, mir::UnsizedLeaf::Vector}};
      reduce.results = {{0, mir::UnsizedLeaf::Real}};
      mir::Expr formal;
      formal.kind = mir::Expr::Var;
      formal.name = "x";
      formal.unsized.leaf = mir::UnsizedLeaf::Vector;
      formal.data_only = true;
      mir::Stmt reduced_return;
      reduced_return.kind = mir::Stmt::Return;
      reduced_return.has_init = true;
      reduced_return.rhs.kind = mir::Expr::FunApp;
      reduced_return.rhs.fn_lib = mir::Expr::Lib::StanLib;
      reduced_return.rhs.name = "prod";
      reduced_return.rhs.unsized.leaf = mir::UnsizedLeaf::Real;
      reduced_return.rhs.data_only = true;
      reduced_return.rhs.args = {formal};
      reduce.body = {reduced_return};
      ir::CallbackArg a0;
      a0.len = 5;
      a0.dims = {5};
      const auto r = ir::compile_standalone_function(
          reduce, {{reduce.name, &reduce}}, {a0}, false);
      check(r.ok, "standalone prod reduction compiles");
      if (r.ok) {
        StanLirRunner run(r.program);
        const std::vector<double> in{1e200, 1e-200, 1e200, 1e-200, 3.0};
        double reduced = 0.0;
        run.forward_values(in.data(), &reduced);
        check(reduced == 3.0,
              "standalone call vector formal retains scalar product grouping");
      }
    }

    // stanc may reconstruct a scalar data declaration through a flat
    // FnReadData assignment. The declaration still owns scalar geometry.
    {
      DataMap::Entry scale_data;
      scale_data.r = {2.0};
      MirEnv read_env;
      mir::Stmt scale_decl;
      scale_decl.kind = mir::Stmt::Decl;
      scale_decl.decl_id = "scale_data";
      scale_decl.decl_type.base = "SReal";
      mir::Stmt scale_read;
      scale_read.kind = mir::Stmt::NRFunApp;
      scale_read.fn_name = "FnReadData";
      scale_read.fn_lib = mir::Expr::Lib::Internal;
      mir::Expr dst_var = variable("scale_data", mir::UnsizedLeaf::Real);
      mir::Expr ctx_var = variable("context__", mir::UnsizedLeaf::Real);
      mir::Expr data_name;
      data_name.kind = mir::Expr::LitStr;
      data_name.lit_s = "scale_data";
      scale_read.fn_args = {dst_var, ctx_var, data_name};
      read_env.run({scale_decl, scale_read},
                   [&](const std::string& name, DataMap::Entry* out) {
                     if (name != "scale_data") return false;
                     *out = scale_data;
                     return true;
                   });
      check(read_env.vars.at("scale_data").view.kind == ViewKind::Flat &&
                read_env.vars.at("scale_data").vals == std::vector<double>{2.0},
            "flat data read preserves declared scalar geometry");
    }

    // An integer-valued literal is legal on the right-hand side of a real
    // declaration. Keep the destination's declared type so consumers see a
    // real vector, as in `vector[2] x; x = [0, 0]';`.
    {
      MirEnv promo_env;
      mir::Expr two;
      two.kind = mir::Expr::LitInt;
      two.lit_i = 2;
      two.unsized.leaf = mir::UnsizedLeaf::Int;
      two.data_only = true;
      mir::Stmt vector_decl;
      vector_decl.kind = mir::Stmt::Decl;
      vector_decl.decl_id = "x";
      vector_decl.decl_type.base = "SVector";
      vector_decl.decl_type.dims = {two};
      mir::Expr zero = two;
      zero.lit_i = 0;
      mir::Expr row_lit;
      row_lit.kind = mir::Expr::FunApp;
      row_lit.name = "FnMakeRowVec";
      row_lit.fn_lib = mir::Expr::Lib::Internal;
      row_lit.unsized.leaf = mir::UnsizedLeaf::RowVector;
      row_lit.data_only = true;
      row_lit.args = {zero, zero};
      mir::Expr col_lit;
      col_lit.kind = mir::Expr::FunApp;
      col_lit.name = "Transpose__";
      col_lit.fn_lib = mir::Expr::Lib::StanLib;
      col_lit.unsized.leaf = mir::UnsizedLeaf::Vector;
      col_lit.data_only = true;
      col_lit.args = {std::move(row_lit)};
      mir::Stmt vector_assign;
      vector_assign.kind = mir::Stmt::Assignment;
      vector_assign.lhs = "x";
      vector_assign.rhs = std::move(col_lit);
      promo_env.run({vector_decl, vector_assign});
      const Binding& promoted = promo_env.vars.at("x");
      check(!promoted.view.is_int && promoted.view.kind == ViewKind::Vector &&
                promoted.view.len == 2 &&
                promoted.vals == std::vector<double>({0.0, 0.0}),
            "integer literal assignment retains declared real vector type");
    }
  }

  // `jacobian +=` and a callable `_jacobian` transform add to the target when
  // include_jacobian is set, and are dropped when it is false.
  {
    mir::Stmt increment;
    increment.kind = mir::Stmt::TargetPE;
    increment.jacobian = true;
    increment.target = mir_checks::real(1.5);
    mir::Expr call;
    call.kind = mir::Expr::FunApp;
    call.name = "lower_bound_jacobian";
    call.fn_lib = mir::Expr::Lib::StanLib;
    call.fn_suffix = mir::FnSuffix::Jacobian;
    call.unsized.leaf = mir::UnsizedLeaf::Real;
    call.args = {mir_checks::real(0.5), mir_checks::real(0.0)};
    mir::Stmt add;
    add.kind = mir::Stmt::TargetPE;
    add.target = call;

    ir::ModelLowerOptions with_opts;
    with_opts.include_jacobian = true;
    const auto with_res =
        ir::lower_mir_model({increment, add}, with_opts, ir::ModelPasses{});
    check(with_res.ok && with_res.jacobian_terms,
          "jacobian += and _jacobian lower with jacobian_terms flagged");
    if (with_res.ok) {
      StanLirRunner run(with_res.program);
      const double lp = run.forward_values(nullptr, nullptr);
      check(
          std::abs(lp - (std::exp(0.5) + 2.0)) < 1e-15,
          "jacobian += and a _jacobian transform add to target with Jacobian");
    }
    ir::ModelLowerOptions without_opts;
    without_opts.include_jacobian = false;
    const auto without_res =
        ir::lower_mir_model({increment, add}, without_opts, ir::ModelPasses{});
    check(without_res.ok && without_res.jacobian_terms,
          "without include_jacobian, model still lowers cleanly");
    if (without_res.ok) {
      StanLirRunner run(without_res.program);
      const double lp = run.forward_values(nullptr, nullptr);
      check(std::abs(lp - std::exp(0.5)) < 1e-15,
            "without include_jacobian only the target value accumulates");
    }
  }

  // A partial list of leading scalar indices removes exactly those array
  // dimensions and keeps the remaining container geometry (`array[4,5]
  // matrix[2,3] x; x[i,j]`).
  {
    MirEnv env;
    std::vector<double> x_ser;
    for (int col = 1; col <= 3; ++col)
      for (int row = 1; row <= 2; ++row)
        for (int b = 1; b <= 5; ++b)
          for (int a = 1; a <= 4; ++a)
            x_ser.push_back(1000.0 * a + 100.0 * b + 10.0 * row + col);
    env.set_array("x", graph_container_order(x_ser, {4, 5, 2, 3}, 2),
                  {4, 5, 2, 3}, ViewKind::Matrix);

    auto indexed = [](const std::vector<long>& indices, mir::UnsizedView view) {
      mir::Expr base;
      base.kind = mir::Expr::Var;
      base.name = "x";
      base.unsized = {2, mir::UnsizedLeaf::Matrix};
      base.data_only = true;

      mir::Expr e;
      e.kind = mir::Expr::Indexed;
      e.args.push_back(std::move(base));
      for (long value : indices) {
        mir::Expr literal;
        literal.kind = mir::Expr::LitInt;
        literal.lit_i = value;
        literal.unsized.leaf = mir::UnsizedLeaf::Int;
        literal.data_only = true;
        mir::Expr index;
        index.kind = stanli::mir::Expr::IndexSingle;
        index.args.push_back(std::move(literal));
        e.args.push_back(std::move(index));
      }
      e.unsized = view;
      e.data_only = true;
      return e;
    };

    const EvalExprResult outer =
        env.eval(indexed({2}, {1, mir::UnsizedLeaf::Matrix}));
    std::vector<double> outer_values;
    for (int col = 1; col <= 3; ++col)
      for (int row = 1; row <= 2; ++row)
        for (int b = 1; b <= 5; ++b)
          outer_values.push_back(2000.0 + 100.0 * b + 10.0 * row + col);
    check(outer.view.dims == std::vector<int64_t>({5, 2, 3}) &&
              to_serialized(outer.view, outer.values) == outer_values,
          "one leading index preserves array[5] matrix[2,3]");

    const EvalExprResult matrix =
        env.eval(indexed({2, 3}, {0, mir::UnsizedLeaf::Matrix}));
    check(matrix.view.rows == 2 && matrix.view.cols == 3 &&
              matrix.values ==
                  std::vector<double>({2311, 2321, 2312, 2322, 2313, 2323}),
          "two leading indices return the selected matrix column-major");

    auto integer = [](long value) {
      mir::Expr e;
      e.kind = mir::Expr::LitInt;
      e.lit_i = value;
      e.unsized.leaf = mir::UnsizedLeaf::Int;
      e.data_only = true;
      return e;
    };
    auto single = [&](long value) {
      mir::Expr e;
      e.kind = stanli::mir::Expr::IndexSingle;
      e.args = {integer(value)};
      return e;
    };
    auto between = [&](long lo, long hi) {
      mir::Expr e;
      e.kind = stanli::mir::Expr::IndexBetween;
      e.args = {integer(lo), integer(hi)};
      return e;
    };
    auto all = [] {
      mir::Expr e;
      e.kind = stanli::mir::Expr::IndexAll;
      return e;
    };
    auto multi = [](const std::string& name) {
      mir::Expr positions;
      positions.kind = mir::Expr::Var;
      positions.name = name;
      positions.unsized = {1, mir::UnsizedLeaf::Int};
      positions.data_only = true;
      mir::Expr e;
      e.kind = stanli::mir::Expr::IndexMulti;
      e.args = {std::move(positions)};
      return e;
    };
    auto upfrom = [&](long lo) {
      mir::Expr e;
      e.kind = stanli::mir::Expr::IndexUpfrom;
      e.args = {integer(lo)};
      return e;
    };

    auto int_array = [&](std::vector<mir::Expr> values, uint8_t depth) {
      mir::Expr e;
      e.kind = mir::Expr::FunApp;
      e.fn_lib = mir::Expr::Lib::Internal;
      e.name = "FnMakeArray";
      e.unsized = {depth, mir::UnsizedLeaf::Int};
      e.data_only = true;
      e.args = std::move(values);
      return e;
    };
    const EvalExprResult nested_int_literal =
        env.eval(int_array({int_array({integer(1), integer(2)}, 1),
                            int_array({integer(3), integer(4)}, 1)},
                           2));
    check(
        nested_int_literal.view.is_int &&
            nested_int_literal.view.dims == std::vector<int64_t>({2, 2}) &&
            to_serialized(nested_int_literal.view, nested_int_literal.values) ==
                std::vector<double>({1, 3, 2, 4}),
        "nested integer literals retain shape and integer provenance");

    auto reverse = [](mir::Expr value, mir::UnsizedView view) {
      mir::Expr e;
      e.kind = mir::Expr::FunApp;
      e.fn_lib = mir::Expr::Lib::StanLib;
      e.name = "reverse";
      e.unsized = view;
      e.data_only = true;
      e.args = {std::move(value)};
      return e;
    };
    mir::Expr vector;
    vector.kind = mir::Expr::Var;
    vector.name = "reverse_vector";
    vector.unsized = {0, mir::UnsizedLeaf::Vector};
    vector.data_only = true;
    env.set_vec(vector.name, {1, 2, 3});
    const EvalExprResult reversed_vector =
        env.eval(reverse(std::move(vector), {0, mir::UnsizedLeaf::Vector}));
    check(reversed_vector.view.len == 3 &&
              reversed_vector.values == std::vector<double>({3, 2, 1}),
          "reverse flips a vector's complete buffer");

    const EvalExprResult reversed_nested_ints =
        env.eval(reverse(int_array({int_array({integer(1), integer(2)}, 1),
                                    int_array({integer(3), integer(4)}, 1)},
                                   2),
                         {2, mir::UnsizedLeaf::Int}));
    check(reversed_nested_ints.view.is_int &&
              reversed_nested_ints.view.dims == std::vector<int64_t>({2, 2}) &&
              to_serialized(reversed_nested_ints.view,
                            reversed_nested_ints.values) ==
                  std::vector<double>({3, 1, 4, 2}),
          "reverse flips only the outer array dimension and keeps ints");

    mir::Expr empty_array;
    empty_array.kind = mir::Expr::Var;
    empty_array.name = "empty_reverse_array";
    empty_array.unsized = {1, mir::UnsizedLeaf::Vector};
    empty_array.data_only = true;
    env.set_array(empty_array.name, {}, {0, 3}, ViewKind::Vector);
    const EvalExprResult reversed_empty = env.eval(
        reverse(std::move(empty_array), {1, mir::UnsizedLeaf::Vector}));
    check(reversed_empty.values.empty() &&
              reversed_empty.view.dims == std::vector<int64_t>({0, 3}),
          "reverse preserves empty array geometry");

    auto call = [](std::string name, std::vector<mir::Expr> args,
                   mir::UnsizedView view = {0, mir::UnsizedLeaf::Real}) {
      mir::Expr e;
      e.kind = mir::Expr::FunApp;
      e.fn_lib = mir::Expr::Lib::StanLib;
      e.name = std::move(name);
      e.args = std::move(args);
      e.unsized = view;
      e.data_only = true;
      return e;
    };
    {
      const EvalExprResult chosen = env.eval(
          call("choose", {integer(8), integer(3)}, {0, mir::UnsizedLeaf::Int}));
      check(chosen.view.is_int && chosen.values.size() == 1 &&
                chosen.values[0] == 56.0,
            "shared integer builtin in StanLIR");
    }
    mir::Expr matrix_arg;
    matrix_arg.kind = mir::Expr::Var;
    matrix_arg.name = "container_matrix";
    matrix_arg.unsized = {0, mir::UnsizedLeaf::Matrix};
    matrix_arg.data_only = true;
    const std::vector<double> mat_vals{1, 4, 2, 5, 3, 6};
    env.set_mat(matrix_arg.name, mat_vals, 2, 3);
    const Eigen::MatrixXd reference =
        Eigen::Map<const Eigen::MatrixXd>(mat_vals.data(), 2, 3);
    for (int row : {0, 1, 2, 3})
      for (int col : {0, 1, 3, 4})
        for (int nr : {0, 1, 2, 3})
          for (int nc : {0, 1, 2}) {
            bool expected = true, accepted = true;
            Eigen::MatrixXd want;
            EvalExprResult got;
            try {
              want = stan::math::block(reference, row, col, nr, nc);
            } catch (const std::exception&) {
              expected = false;
            }
            try {
              got = env.eval(call("block",
                                  {matrix_arg, integer(row), integer(col),
                                   integer(nr), integer(nc)},
                                  {0, mir::UnsizedLeaf::Matrix}));
            } catch (const std::exception&) {
              accepted = false;
            }
            check(accepted == expected,
                  "block acceptance " + std::to_string(row) + "," +
                      std::to_string(col) + "," + std::to_string(nr) + "," +
                      std::to_string(nc));
            if (accepted && expected)
              check(
                  got.view.rows == nr && got.view.cols == nc &&
                      got.values == std::vector<double>(
                                        want.data(), want.data() + want.size()),
                  "block element order");
          }
    const auto ones =
        env.eval(call("ones_array", {integer(3)}, {1, mir::UnsizedLeaf::Real}));
    check(!ones.view.is_int && ones.values == std::vector<double>({1, 1, 1}),
          "ones_array has real provenance");
    for (const auto& [name, view] :
         std::vector<std::pair<std::string, mir::UnsizedView>>{
             {"zeros_vector", {0, mir::UnsizedLeaf::Vector}},
             {"zeros_row_vector", {0, mir::UnsizedLeaf::RowVector}},
             {"ones_vector", {0, mir::UnsizedLeaf::Vector}},
             {"ones_row_vector", {0, mir::UnsizedLeaf::RowVector}},
             {"zeros_int_array", {1, mir::UnsizedLeaf::Int}},
             {"ones_array", {1, mir::UnsizedLeaf::Real}},
             {"identity_matrix", {0, mir::UnsizedLeaf::Matrix}}}) {
      bool rejected = false;
      try {
        (void)env.eval(call(name, {integer(-1)}, view));
      } catch (const std::domain_error&) {
        rejected = true;
      } catch (const std::exception&) {
      }
      check(rejected, name + " rejects a negative size with domain_error");
    }
    bool rejected = false;
    try {
      (void)env.eval(call("rep_array",
                          {int_array({}, 1), integer(-2), integer(-3)},
                          {3, mir::UnsizedLeaf::Int}));
    } catch (const std::domain_error&) {
      rejected = true;
    }
    check(rejected, "rep_array validates every extent for empty elements");

    // Five mixed-index reads over `array[5] matrix[3, 4]`.
    std::vector<double> indexing_ser;
    for (int col = 1; col <= 4; ++col)
      for (int row = 1; row <= 3; ++row)
        for (int outer_ix = 1; outer_ix <= 5; ++outer_ix)
          indexing_ser.push_back(100.0 * outer_ix + 10.0 * row + col);
    env.set_array("indexing", graph_container_order(indexing_ser, {5, 3, 4}, 1),
                  {5, 3, 4}, ViewKind::Matrix);
    env.set_int_array("gather_indices", {2, 3, 1}, {3});
    auto mixed = [](std::vector<mir::Expr> indices, mir::UnsizedView view) {
      mir::Expr base;
      base.kind = mir::Expr::Var;
      base.name = "indexing";
      base.unsized = {1, mir::UnsizedLeaf::Matrix};
      base.data_only = true;
      mir::Expr e;
      e.kind = mir::Expr::Indexed;
      e.args.push_back(std::move(base));
      for (auto& index : indices) e.args.push_back(std::move(index));
      e.unsized = view;
      e.data_only = true;
      return e;
    };
    const auto cell = [](int outer_ix, int row, int col) {
      return 100.0 * outer_ix + 10.0 * row + col;
    };

    const EvalExprResult gathered =
        env.eval(mixed({multi("gather_indices"), multi("gather_indices")},
                       {1, mir::UnsizedLeaf::Matrix}));
    std::vector<double> gathered_want;
    for (int col = 1; col <= 4; ++col)
      for (int row : {2, 3, 1})
        for (int outer_ix : {2, 3, 1})
          gathered_want.push_back(cell(outer_ix, row, col));
    check(gathered.view.dims == std::vector<int64_t>({3, 3, 4}) &&
              to_serialized(gathered.view, gathered.values) == gathered_want,
          "N-D Multi/Multi read preserves gather order and matrix columns");

    const EvalExprResult all_gathered = env.eval(
        mixed({all(), multi("gather_indices")}, {1, mir::UnsizedLeaf::Matrix}));
    std::vector<double> all_gathered_want;
    for (int col = 1; col <= 4; ++col)
      for (int row : {2, 3, 1})
        for (int outer_ix = 1; outer_ix <= 5; ++outer_ix)
          all_gathered_want.push_back(cell(outer_ix, row, col));
    check(all_gathered.view.dims == std::vector<int64_t>({5, 3, 4}) &&
              to_serialized(all_gathered.view, all_gathered.values) ==
                  all_gathered_want,
          "N-D All/Multi read keeps the outer array extent");

    const EvalExprResult gathered_all_gathered = env.eval(
        mixed({multi("gather_indices"), all(), multi("gather_indices")},
              {1, mir::UnsizedLeaf::Matrix}));
    std::vector<double> gathered_all_gathered_want;
    for (int col : {2, 3, 1})
      for (int row = 1; row <= 3; ++row)
        for (int outer_ix : {2, 3, 1})
          gathered_all_gathered_want.push_back(cell(outer_ix, row, col));
    check(gathered_all_gathered.view.dims == std::vector<int64_t>({3, 3, 3}) &&
              to_serialized(gathered_all_gathered.view,
                            gathered_all_gathered.values) ==
                  gathered_all_gathered_want,
          "N-D Multi/All/Multi read gathers nonadjacent dimensions");

    const EvalExprResult ranged = env.eval(
        mixed({between(1, 3), single(1)}, {1, mir::UnsizedLeaf::RowVector}));
    std::vector<double> ranged_want;
    for (int col = 1; col <= 4; ++col)
      for (int outer_ix = 1; outer_ix <= 3; ++outer_ix)
        ranged_want.push_back(cell(outer_ix, 1, col));
    check(ranged.view.dims == std::vector<int64_t>({3, 4}) &&
              to_serialized(ranged.view, ranged.values) == ranged_want,
          "N-D Between/Single read leaves the trailing row-vector axis");

    const EvalExprResult tail = env.eval(mixed(
        {upfrom(4), between(2, 3), single(1)}, {1, mir::UnsizedLeaf::Vector}));
    std::vector<double> tail_want;
    for (int row = 2; row <= 3; ++row)
      for (int outer_ix = 4; outer_ix <= 5; ++outer_ix)
        tail_want.push_back(cell(outer_ix, row, 1));
    check(tail.view.dims == std::vector<int64_t>({2, 2}) &&
              to_serialized(tail.view, tail.values) == tail_want,
          "N-D Upfrom/Between/Single read drops the scalar column axis");

    // Partial leading-Single assignment writes the trailing int container.
    std::vector<int> partial_init;
    for (int value = 1; value <= 24; ++value) partial_init.push_back(value);
    env.set_int_array("partial_ints", partial_init, {3, 2, 4});
    env.set_int_array("partial_replacement", {901, 902, 903, 904}, {4});
    mir::Stmt partial_write;
    partial_write.kind = mir::Stmt::Assignment;
    partial_write.lhs = "partial_ints";
    partial_write.lhs_idx = {single(2), single(1)};
    partial_write.rhs.kind = mir::Expr::Var;
    partial_write.rhs.name = "partial_replacement";
    partial_write.rhs.unsized = {1, mir::UnsizedLeaf::Int};
    partial_write.rhs.data_only = true;
    env.run({partial_write});
    std::vector<double> partial_want;
    for (int value = 1; value <= 24; ++value) partial_want.push_back(value);
    for (size_t k = 0; k < 4; ++k) partial_want[1 + 6 * k] = 901.0 + (double)k;
    const Binding& partial_written = env.vars.at("partial_ints");
    check(
        partial_written.view.is_int &&
            partial_written.view.dims == std::vector<int64_t>({3, 2, 4}) &&
            to_serialized(partial_written.view, partial_written.vals) ==
                partial_want,
        "partial leading-Single assignment writes the trailing int container");

    auto assignment_refused = [&](const mir::Stmt& assignment) {
      try {
        env.run({assignment});
      } catch (const std::exception&) {
        return true;
      }
      return false;
    };

    // One-dimensional All on the LHS replaces the complete value while
    // retaining the destination's geometry and integer provenance.
    auto full_write = [&](const std::string& lhs, const std::string& rhs,
                          mir::UnsizedView view) {
      mir::Stmt assignment;
      assignment.kind = mir::Stmt::Assignment;
      assignment.lhs = lhs;
      assignment.lhs_idx = {all()};
      assignment.rhs.kind = mir::Expr::Var;
      assignment.rhs.name = rhs;
      assignment.rhs.unsized = view;
      assignment.rhs.data_only = true;
      return assignment;
    };

    env.set_vec("span_vector", {0, 0, 0});
    env.set_vec("span_vector_rhs", {1, 2, 3});
    env.run({full_write("span_vector", "span_vector_rhs",
                        {0, mir::UnsizedLeaf::Vector})});
    check(env.vars.at("span_vector").view.len == 3 &&
              env.vars.at("span_vector").vals == std::vector<double>({1, 2, 3}),
          "full-span vector assignment");

    env.set_rowvec("span_row", {0, 0, 0});
    env.set_rowvec("span_row_rhs", {4, 5, 6});
    env.run({full_write("span_row", "span_row_rhs",
                        {0, mir::UnsizedLeaf::RowVector})});
    check(env.vars.at("span_row").view.len == 3 &&
              env.vars.at("span_row").vals == std::vector<double>({4, 5, 6}),
          "full-span row-vector assignment");

    env.set_int_array("span_ints", {0, 0, 0}, {3});
    env.set_int_array("span_ints_rhs", {7, 8, 9}, {3});
    env.run(
        {full_write("span_ints", "span_ints_rhs", {1, mir::UnsizedLeaf::Int})});
    const Binding& full_ints = env.vars.at("span_ints");
    check(full_ints.view.is_int &&
              full_ints.view.dims == std::vector<int64_t>({3}) &&
              full_ints.vals == std::vector<double>({7, 8, 9}),
          "full-span int-array assignment retains provenance");

    env.set_array("span_nested", {0, 0, 0, 0}, {2, 2}, ViewKind::Vector);
    env.set_array("span_nested_rhs", {11, 12, 21, 22}, {2, 2},
                  ViewKind::Vector);
    env.run({full_write("span_nested", "span_nested_rhs",
                        {1, mir::UnsizedLeaf::Vector})});
    check(
        env.vars.at("span_nested").view.dims == std::vector<int64_t>({2, 2}) &&
            env.vars.at("span_nested").vals ==
                std::vector<double>({11, 12, 21, 22}),
        "full-span array-container assignment");

    env.set_vec("span_short", {0, 0, 0});
    env.set_vec("span_short_rhs", {1, 2});
    check(assignment_refused(full_write("span_short", "span_short_rhs",
                                        {0, mir::UnsizedLeaf::Vector})),
          "full-span assignment checks storage length");
    env.set_array("span_shape", {0, 0, 0, 0}, {2, 2}, ViewKind::Vector);
    env.set_vec("span_shape_rhs", {1, 2, 3, 4});
    check(assignment_refused(full_write("span_shape", "span_shape_rhs",
                                        {0, mir::UnsizedLeaf::Vector})),
          "full-span assignment checks logical shape");

    // Matrix column assignment remains distinct from full-span.
    env.set_mat("span_matrix", {1, 2, 3, 4}, 2, 2);
    env.set_vec("span_column", {9, 8});
    mir::Stmt column_write =
        full_write("span_matrix", "span_column", {0, mir::UnsizedLeaf::Vector});
    column_write.lhs_idx = {all(), single(2)};
    env.run({column_write});
    check(env.vars.at("span_matrix").vals == std::vector<double>({1, 2, 9, 8}),
          "matrix column assignment remains distinct from full-span");

    mir::Stmt out_of_bounds = partial_write;
    out_of_bounds.lhs_idx = {single(4), single(1)};
    check(assignment_refused(out_of_bounds),
          "partial leading-Single assignment checks each fixed index");
    env.set_int_array("short_replacement", {7, 8, 9}, {3});
    mir::Stmt wrong_size = partial_write;
    wrong_size.rhs.name = "short_replacement";
    check(assignment_refused(wrong_size),
          "partial leading-Single assignment checks trailing size");

    // Row-range assignment into 2D int array.
    env.set_int_array("ints", {1, 4, 2, 5, 3, 6}, {2, 3});
    env.set_int_array("replacement", {9, 8}, {2});
    mir::Stmt row_write;
    row_write.kind = mir::Stmt::Assignment;
    row_write.lhs = "ints";
    row_write.lhs_idx = {single(1), between(1, 2)};
    row_write.rhs.kind = mir::Expr::Var;
    row_write.rhs.name = "replacement";
    row_write.rhs.unsized = {1, mir::UnsizedLeaf::Int};
    row_write.rhs.data_only = true;
    env.run({row_write});
    const Binding& written = env.vars.at("ints");
    check(written.view.is_int &&
              written.view.dims == std::vector<int64_t>({2, 3}) &&
              to_serialized(written.view, written.vals) ==
                  std::vector<double>({9, 4, 8, 5, 3, 6}),
          "int array row-range assignment writes strided cells");
    env.set_int_array("full_row", {7, 8, 9}, {3});
    mir::Stmt row_all_write = row_write;
    row_all_write.lhs_idx = {single(2), all()};
    row_all_write.rhs.name = "full_row";
    env.run({row_all_write});
    const Binding& row_all = env.vars.at("ints");
    check(to_serialized(row_all.view, row_all.vals) ==
              std::vector<double>({9, 7, 8, 8, 3, 9}),
          "explicit row-All assignment writes strided cells");

    // Multi-index assignment scatters in order with last duplicate winning.
    env.set_vec("scatter_target", {10, 20, 30, 40, 50});
    env.set_int_array("scatter_indices", {4, 1, 4}, {3});
    env.set_vec("scatter_rhs", {7, 8, 9});
    mir::Stmt scatter_write;
    scatter_write.kind = mir::Stmt::Assignment;
    scatter_write.lhs = "scatter_target";
    scatter_write.lhs_idx = {multi("scatter_indices")};
    scatter_write.rhs.kind = mir::Expr::Var;
    scatter_write.rhs.name = "scatter_rhs";
    scatter_write.rhs.unsized = {0, mir::UnsizedLeaf::Vector};
    scatter_write.rhs.data_only = true;
    env.run({scatter_write});
    check(env.vars.at("scatter_target").view.len == 5 &&
              env.vars.at("scatter_target").vals ==
                  std::vector<double>({8, 20, 30, 9, 50}),
          "multi-index assignment scatters in order with last duplicate win");

    env.set_int_array("int_scatter_target", {10, 20, 30, 40, 50}, {5});
    env.set_int_array("int_scatter_rhs", {7, 8, 9}, {3});
    mir::Stmt int_scatter_write = scatter_write;
    int_scatter_write.lhs = "int_scatter_target";
    int_scatter_write.lhs_idx = {multi("scatter_indices")};
    int_scatter_write.rhs.name = "int_scatter_rhs";
    int_scatter_write.rhs.unsized = {1, mir::UnsizedLeaf::Int};
    env.run({int_scatter_write});
    const Binding& int_scattered = env.vars.at("int_scatter_target");
    check(int_scattered.view.is_int &&
              int_scattered.vals == std::vector<double>({8, 20, 30, 9, 50}),
          "multi-index assignment keeps integer destination provenance");

    env.set_int_array("matrix_scatter_target", {11, 21, 31, 12, 22, 32},
                      {3, 2});
    env.set_int_array("matrix_scatter_indices", {3, 1}, {2});
    env.set_int_array("matrix_scatter_rhs", {90, 80, 70, 60}, {2, 2});
    mir::Stmt matrix_scatter_write = scatter_write;
    matrix_scatter_write.lhs = "matrix_scatter_target";
    matrix_scatter_write.lhs_idx = {multi("matrix_scatter_indices"),
                                    between(1, 2)};
    matrix_scatter_write.rhs.name = "matrix_scatter_rhs";
    matrix_scatter_write.rhs.unsized = {2, mir::UnsizedLeaf::Int};
    env.run({matrix_scatter_write});
    const Binding& matrix_scattered = env.vars.at("matrix_scatter_target");
    check(to_serialized(matrix_scattered.view, matrix_scattered.vals) ==
              std::vector<double>({80, 21, 90, 60, 22, 70}),
          "multi-index assignment preserves multidimensional layout");

    env.set_vec("short_scatter_rhs", {1, 2});
    mir::Stmt short_scatter = scatter_write;
    short_scatter.rhs.name = "short_scatter_rhs";
    check(assignment_refused(short_scatter),
          "multi-index assignment checks RHS cardinality");
    env.set_scalar("scalar_scatter_rhs", 6.0);
    mir::Stmt scalar_scatter = scatter_write;
    scalar_scatter.rhs.name = "scalar_scatter_rhs";
    scalar_scatter.rhs.unsized = {0, mir::UnsizedLeaf::Real};
    check(assignment_refused(scalar_scatter),
          "multi-index assignment rejects scalar RHS");

    mir::Expr nan_value;
    nan_value.kind = mir::Expr::LitReal;
    nan_value.lit = std::numeric_limits<double>::quiet_NaN();
    nan_value.unsized = {0, mir::UnsizedLeaf::Real};
    nan_value.data_only = true;
    mir::Expr is_nan;
    is_nan.kind = mir::Expr::FunApp;
    is_nan.fn_lib = mir::Expr::Lib::StanLib;
    is_nan.name = "is_nan";
    is_nan.unsized = {0, mir::UnsizedLeaf::Int};
    is_nan.data_only = true;
    is_nan.args = {nan_value};
    const EvalExprResult nan_result = env.eval(is_nan);
    is_nan.args[0].lit = 1.0;
    const EvalExprResult finite_result = env.eval(is_nan);
    check(nan_result.view.is_int &&
              nan_result.values == std::vector<double>{1} &&
              finite_result.view.is_int &&
              finite_result.values == std::vector<double>{0},
          "is_nan StanLIR semantics");

    // EltPow__ broadcasts scalar exponent/base over a container.
    env.set_vec("powers", {2, 3, 4});
    mir::Expr power_values;
    power_values.kind = mir::Expr::Var;
    power_values.name = "powers";
    power_values.unsized.leaf = mir::UnsizedLeaf::Vector;
    power_values.data_only = true;
    mir::Expr elt_pow;
    elt_pow.kind = mir::Expr::FunApp;
    elt_pow.name = "EltPow__";
    elt_pow.unsized.leaf = mir::UnsizedLeaf::Vector;
    elt_pow.data_only = true;
    elt_pow.args = {power_values, integer(2)};
    const EvalExprResult bases = env.eval(elt_pow);
    elt_pow.args = {integer(2), power_values};
    const EvalExprResult exponents = env.eval(elt_pow);
    check(
        bases.view.len == 3 && bases.values == std::vector<double>({4, 9, 16}),
        "EltPow__ broadcasts a scalar exponent over a container");
    check(exponents.view.len == 3 &&
              exponents.values == std::vector<double>({4, 8, 16}),
          "EltPow__ broadcasts a scalar base over a container");

    // Zero-index Indexed returns the whole value.
    env.set_vec("whole_value_vector", {5, 6, 7});
    mir::Expr whole_value_base;
    whole_value_base.kind = mir::Expr::Var;
    whole_value_base.name = "whole_value_vector";
    whole_value_base.unsized = {0, mir::UnsizedLeaf::Vector};
    whole_value_base.data_only = true;
    mir::Expr whole_value_indexed;
    whole_value_indexed.kind = mir::Expr::Indexed;
    whole_value_indexed.args = {whole_value_base};
    whole_value_indexed.unsized = {0, mir::UnsizedLeaf::Vector};
    whole_value_indexed.data_only = true;
    const EvalExprResult whole_value = env.eval(whole_value_indexed);
    check(whole_value.view.len == 3 &&
              whole_value.values == std::vector<double>({5, 6, 7}),
          "zero-index Indexed returns the whole value");

    env.set_int_array("column_int_target", {1, 2, 3, 4, 5, 6}, {2, 3});
    mir::Stmt column_int_write;
    column_int_write.kind = mir::Stmt::Assignment;
    column_int_write.lhs = "column_int_target";
    column_int_write.lhs_idx = {all(), single(2)};
    column_int_write.rhs = int_array({integer(90), integer(80)}, 1);
    env.run({column_int_write});
    const Binding& column_int_written = env.vars.at("column_int_target");
    check(column_int_written.view.is_int &&
              to_serialized(column_int_written.view, column_int_written.vals) ==
                  std::vector<double>({1, 2, 90, 80, 5, 6}),
          "column write into an integer array updates values");

    mir::Stmt column_int_out_of_bounds = column_int_write;
    column_int_out_of_bounds.lhs_idx = {all(), single(4)};
    check(assignment_refused(column_int_out_of_bounds),
          "column write into an integer array checks the column index");
  }

  // multi_normal_cholesky_lpdf on array[N] vector[K], propto, vectorized
  // locations, and empty observation array.
  {
    auto variable = [](const std::string& name, uint8_t depth,
                       mir::UnsizedLeaf leaf) {
      mir::Expr expression;
      expression.kind = mir::Expr::Var;
      expression.name = name;
      expression.unsized = {depth, leaf};
      expression.data_only = true;
      return expression;
    };
    mir::Expr density;
    density.kind = mir::Expr::FunApp;
    density.fn_lib = mir::Expr::Lib::StanLib;
    density.name = "multi_normal_cholesky_lpdf";
    density.unsized = {0, mir::UnsizedLeaf::Real};
    density.data_only = true;
    density.args = {variable("y", 1, mir::UnsizedLeaf::Vector),
                    variable("mu", 0, mir::UnsizedLeaf::Vector),
                    variable("L", 0, mir::UnsizedLeaf::Matrix)};

    std::vector<Eigen::VectorXd> ys(2, Eigen::VectorXd(2));
    ys[0] << 1.0, 2.0;
    ys[1] << 3.0, 4.0;
    Eigen::VectorXd mu(2);
    mu << 0.4, -0.7;
    std::vector<Eigen::VectorXd> mus(2, Eigen::VectorXd(2));
    mus[0] << 0.4, -0.7;
    mus[1] << -0.2, 0.9;
    Eigen::MatrixXd L(2, 2);
    L << 1.4, 0.0, 0.3, 0.8;
    const double want =
        stan::math::multi_normal_cholesky_lpdf<false>(ys, mu, L);

    MirEnv env;
    env.set_array("y", {1.0, 2.0, 3.0, 4.0}, {2, 2}, ViewKind::Vector);
    env.set_vec("mu", {0.4, -0.7});
    env.set_mat("L", {1.4, 0.3, 0.0, 0.8}, 2, 2);
    const EvalExprResult got = env.eval(density);
    check(got.values.size() == 1 &&
              std::abs(got.values[0] - want) <= 1e-14 * (1.0 + std::abs(want)),
          "multi-normal Cholesky value and array layout");
    density.fn_propto = true;
    const EvalExprResult got_propto = env.eval(density, /*propto=*/true);
    const double want_propto =
        stan::math::multi_normal_cholesky_lpdf<true>(ys, mu, L);
    check(got_propto.values.size() == 1 && got_propto.values[0] == want_propto,
          "multi-normal Cholesky propto value");
    density.fn_propto = false;

    mir::Expr vectorized_density = density;
    vectorized_density.args[1] =
        variable("mu_many", 1, mir::UnsizedLeaf::Vector);
    env.set_array("mu_many", {0.4, -0.7, -0.2, 0.9}, {2, 2}, ViewKind::Vector);
    const EvalExprResult vectorized = env.eval(vectorized_density);
    const double vectorized_want =
        stan::math::multi_normal_cholesky_lpdf<false>(ys, mus, L);
    check(vectorized.values.size() == 1 &&
              std::abs(vectorized.values[0] - vectorized_want) <=
                  1e-14 * (1.0 + std::abs(vectorized_want)),
          "multi-normal Cholesky vectorized locations");

    env.set_array("y", {}, {0, 2}, ViewKind::Vector);
    const EvalExprResult empty_result = env.eval(density);
    check(empty_result.values.size() == 1 && empty_result.values[0] == 0.0,
          "multi-normal Cholesky empty observation array");
  }

  // Two-integer-group density via StanLIR.
  {
    auto integer = [](int value) {
      mir::Expr e;
      e.kind = mir::Expr::LitInt;
      e.lit_i = value;
      e.unsized = {0, mir::UnsizedLeaf::Int};
      e.data_only = true;
      return e;
    };
    mir::Expr alpha;
    alpha.kind = mir::Expr::Var;
    alpha.name = "alpha";
    alpha.unsized = {0, mir::UnsizedLeaf::Real};
    alpha.data_only = true;
    mir::Expr beta;
    beta.kind = mir::Expr::LitReal;
    beta.lit = 2.2;
    beta.unsized = {0, mir::UnsizedLeaf::Real};
    beta.data_only = true;
    mir::Expr density;
    density.kind = mir::Expr::FunApp;
    density.fn_lib = mir::Expr::Lib::StanLib;
    density.name = "beta_binomial_lpmf";
    density.unsized = {0, mir::UnsizedLeaf::Real};
    density.data_only = true;
    density.args = {integer(1), integer(4), alpha, beta};

    MirEnv env;
    env.set_scalar("alpha", 1.7);
    const EvalExprResult got = env.eval(density);
    const double want = stan::math::beta_binomial_lpmf<false>(1, 4, 1.7, 2.2);
    check(got.values.size() == 1 &&
              std::abs(got.values[0] - want) <= 1e-14 * (1.0 + std::abs(want)),
          "shared density value in StanLIR");
  }

  // Scalar and vectorized stdlib densities: check messages, support guards,
  // propto term pruning for data vs parameter arguments, and stanli_idx().
  {
    auto real = [](double value) {
      mir::Expr e;
      e.kind = mir::Expr::LitReal;
      e.lit = value;
      e.unsized = {0, mir::UnsizedLeaf::Real};
      e.data_only = true;
      return e;
    };
    auto call = [](const char* name, std::vector<mir::Expr> args, bool propto) {
      mir::Expr e;
      e.kind = mir::Expr::FunApp;
      e.fn_lib = mir::Expr::Lib::StanLib;
      e.name = name;
      e.unsized = {0, mir::UnsizedLeaf::Real};
      e.fn_propto = propto;
      e.args = std::move(args);
      return e;
    };
    MirEnv env;

    std::string got_msg, want_msg;
    try {
      (void)env.eval(call("normal_lpdf", {real(0), real(0), real(-1)}, false));
    } catch (const std::domain_error& e) {
      got_msg = e.what();
    }
    try {
      stan::math::normal_lpdf<false>(0.0, 0.0, -1.0);
    } catch (const std::domain_error& e) {
      want_msg = e.what();
    }
    check(!want_msg.empty() && got_msg == want_msg,
          "stdlib density check message in StanLIR: '" + got_msg + "'");

    const EvalExprResult outside =
        env.eval(call("lognormal_lpdf", {real(0), real(0), real(1)}, false));
    check(outside.values.size() == 1 && outside.values[0] == -INFINITY &&
              stan::math::lognormal_lpdf<false>(0.0, 0.0, 1.0) == -INFINITY,
          "stdlib density support guard in StanLIR");

    // propto with an active parameter `mu` vs data-only arguments via
    // lower_mir_model.
    const double full = stan::math::normal_lpdf<false>(0.3, 0.2, 1.5);
    using stan::math::var;
    const double kept = stan::math::normal_lpdf<true>(0.3, var(0.2), 1.5).val();
    auto eval_normal_model = [&](bool propto, bool mu_is_param) {
      mir::Stmt decl_mu;
      decl_mu.kind = mir::Stmt::Decl;
      decl_mu.decl_id = "mu";
      decl_mu.decl_type = mir::SizedType{"SReal", {}, "", ""};
      decl_mu.read_transform = mir::Transform{};
      mir::Expr mu;
      mu.kind = mir::Expr::Var;
      mu.name = "mu";
      mu.unsized = {0, mir::UnsizedLeaf::Real};
      mu.data_only = !mu_is_param;
      mir::Stmt add;
      add.kind = mir::Stmt::TargetPE;
      add.target =
          call("normal_lpdf",
               {real(0.3), mu_is_param ? mu : real(0.2), real(1.5)}, propto);
      ir::ModelLowerOptions opts;
      opts.propto = true;
      opts.params_len = 1;
      opts.read_param = [](const mir::Stmt&, ir::ParamRead* out) {
        out->offset = 0;
        out->raw_len = 1;
        out->con.kind = ViewKind::Flat;
        out->con.len = 1;
        out->con.active = true;
        out->con.static_var = true;
        return true;
      };
      const auto res =
          ir::lower_mir_model({decl_mu, add}, opts, ir::ModelPasses{});
      if (!res.ok) throw std::runtime_error(res.why);
      StanLirRunner runner(res.program);
      const double p_mu = 0.2;
      double out_mu = 0.0;
      return runner.forward_values(&p_mu, &out_mu);
    };
    const double a = eval_normal_model(false, true);
    const double b = eval_normal_model(true, true);
    const double c = eval_normal_model(true, false);
    check(std::abs(a - full) <= 1e-15, "stdlib density without propto");
    check(std::abs(b - kept) <= 1e-15 && kept != full,
          "stdlib density propto drops data terms");
    check(c == 0.0, "stdlib density propto of data only is 0");

    // Vectorized scalar stdlib density/LPMF/CDF dispatch including stanli_idx()
    // 1-based indexing in check error messages.
    env.set_vec("y_vec", {0.1, -0.4, 1.2});
    env.set_vec("sig_bad", {1.0, -2.0, 1.0});
    env.set_int_array("y_bin", {0, 1, 1}, {3});
    env.set_vec("alpha_vec", {-0.5, 0.25, 1.1});

    auto vec_var = [](std::string name, mir::UnsizedLeaf leaf,
                      uint8_t depth = 0) {
      mir::Expr e;
      e.kind = mir::Expr::Var;
      e.name = std::move(name);
      e.unsized = {depth, leaf};
      e.data_only = true;
      return e;
    };
    const EvalExprResult vn = env.eval(
        call("normal_lpdf",
             {vec_var("y_vec", mir::UnsizedLeaf::Vector), real(0.2), real(1.5)},
             false));
    const Eigen::Vector3d y_eig(0.1, -0.4, 1.2);
    const double want_vn = stan::math::normal_lpdf<false>(y_eig, 0.2, 1.5);
    check(vn.values.size() == 1 && std::abs(vn.values[0] - want_vn) <= 1e-14,
          "vectorized normal_lpdf via stdlib_mir.inc in StanLIR");

    const EvalExprResult vb =
        env.eval(call("bernoulli_logit_lpmf",
                      {vec_var("y_bin", mir::UnsizedLeaf::Int, 1),
                       vec_var("alpha_vec", mir::UnsizedLeaf::Vector)},
                      false));
    const std::vector<int> y_std = {0, 1, 1};
    const Eigen::Vector3d a_eig(-0.5, 0.25, 1.1);
    const double want_vb =
        stan::math::bernoulli_logit_lpmf<false>(y_std, a_eig);
    check(vb.values.size() == 1 && std::abs(vb.values[0] - want_vb) <= 1e-14,
          "vectorized bernoulli_logit_lpmf via stdlib_mir.inc in StanLIR");

    const EvalExprResult vc =
        env.eval(call("std_normal_lcdf",
                      {vec_var("y_vec", mir::UnsizedLeaf::Vector)}, false));
    const double want_vc = stan::math::std_normal_lcdf(y_eig);
    check(vc.values.size() == 1 && std::abs(vc.values[0] - want_vc) <= 1e-14,
          "vectorized std_normal_lcdf via stdlib_mir.inc in StanLIR");

    std::string vec_got, vec_want;
    try {
      (void)env.eval(
          call("normal_lpdf",
               {vec_var("y_vec", mir::UnsizedLeaf::Vector), real(0.2),
                vec_var("sig_bad", mir::UnsizedLeaf::Vector)},
               false));
    } catch (const std::domain_error& e) {
      vec_got = e.what();
    }
    try {
      Eigen::Vector3d sb(1.0, -2.0, 1.0);
      stan::math::normal_lpdf<false>(y_eig, 0.2, sb);
    } catch (const std::domain_error& e) {
      vec_want = e.what();
    }
    check(!vec_want.empty() && vec_got == vec_want,
          "vectorized stdlib check stanli_idx() message: " + vec_got);
  }

  // rows()/cols() answer from the MIR type, not from the storage rank.
  {
    MirEnv env;
    env.set_vec("v3", {1.0, 2.0, 3.0});
    env.set_rowvec("rv3", {1.0, 2.0, 3.0});
    env.set_mat("m23", {1.0, 2.0, 3.0, 4.0, 5.0, 6.0}, 2, 3);
    auto query = [&](const std::string& name, const std::string& arg,
                     mir::UnsizedLeaf arg_type) {
      mir::Expr a;
      a.kind = mir::Expr::Var;
      a.name = arg;
      a.unsized = {0, arg_type};
      a.data_only = true;
      mir::Expr call;
      call.kind = mir::Expr::FunApp;
      call.name = name;
      call.unsized = {0, mir::UnsizedLeaf::Int};
      call.data_only = true;
      call.args = {a};
      const EvalExprResult got = env.eval(call);
      return got.view.is_int && got.values.size() == 1 ? (long)got.values[0]
                                                       : -1;
    };
    check(query("rows", "v3", mir::UnsizedLeaf::Vector) == 3 &&
              query("cols", "v3", mir::UnsizedLeaf::Vector) == 1,
          "vector[3] is 3 rows by 1 col");
    check(query("rows", "rv3", mir::UnsizedLeaf::RowVector) == 1 &&
              query("cols", "rv3", mir::UnsizedLeaf::RowVector) == 3,
          "row_vector[3] is 1 row by 3 cols");
    check(query("rows", "m23", mir::UnsizedLeaf::Matrix) == 2 &&
              query("cols", "m23", mir::UnsizedLeaf::Matrix) == 3,
          "matrix[2, 3] is 2 rows by 3 cols");
    check(query("rows", "rv3", mir::UnsizedLeaf::RowVector) * 10 +
                  query("cols", "rv3", mir::UnsizedLeaf::RowVector) ==
              13,
          "row_vector shape query reaches transformed data as 13");
    for (const std::string& name : {"size", "num_elements"})
      check(query(name, "rv3", mir::UnsizedLeaf::RowVector) == 3 &&
                query(name, "v3", mir::UnsizedLeaf::Vector) == 3,
            name + " counts elements of either vector kind");
  }

  // diagonal() over tall, wide, empty matrices and rejection of non-matrix.
  {
    MirEnv env;
    env.set_mat("tall", {1, 2, 3, 4, 5, 6}, 3, 2);
    env.set_mat("wide", {1, 2, 3, 4, 5, 6}, 2, 3);
    env.set_mat("empty", {}, 0, 3);
    env.set_vec("vector", {1, 2});
    auto call = [&](const std::string& name) {
      mir::Expr argument;
      argument.kind = mir::Expr::Var;
      argument.name = name;
      argument.unsized = {0, name == "vector" ? mir::UnsizedLeaf::Vector
                                              : mir::UnsizedLeaf::Matrix};
      argument.data_only = true;
      mir::Expr expression;
      expression.kind = mir::Expr::FunApp;
      expression.name = "diagonal";
      expression.unsized = {0, mir::UnsizedLeaf::Vector};
      expression.data_only = true;
      expression.args = {argument};
      return env.eval(expression);
    };
    const EvalExprResult tall = call("tall"), wide = call("wide"),
                         empty = call("empty");
    check(tall.view.len == 2 && tall.values == std::vector<double>({1, 5}),
          "diagonal extracts tall rectangular matrix");
    check(wide.view.len == 2 && wide.values == std::vector<double>({1, 4}),
          "diagonal extracts wide rectangular matrix");
    check(empty.view.len == 0 && empty.values.empty(),
          "diagonal preserves empty vector shape");
    bool refused_vector = false;
    try {
      (void)call("vector");
    } catch (const std::exception&) {
      refused_vector = true;
    }
    check(refused_vector, "diagonal rejects a non-matrix argument");
  }

  mir_checks::run();

  if (failures == 0) std::printf("test_stanlir_eval OK\n");
  return failures == 0 ? 0 : 1;
}
