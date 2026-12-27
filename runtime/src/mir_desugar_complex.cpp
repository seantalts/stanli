#include "mir_desugar_complex.hpp"

#include "mir_reader_internal.hpp"
#include "mir_tuples.hpp"

#include <stanli/compile.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace stanli {
namespace mir {
namespace desugar_complex_detail {

constexpr double kHalfPi = 1.57079632679489661923132169163975144;
constexpr double kLog10 = 2.30258509299404568401799145468436421;

std::string re_name(const std::string& name) { return name + ".real"; }
std::string im_name(const std::string& name) { return name + ".imag"; }

UnsizedLeaf to_real_leaf(UnsizedLeaf leaf) {
  switch (leaf) {
    case UnsizedLeaf::Complex:
      return UnsizedLeaf::Real;
    case UnsizedLeaf::ComplexVector:
      return UnsizedLeaf::Vector;
    case UnsizedLeaf::ComplexRowVector:
      return UnsizedLeaf::RowVector;
    case UnsizedLeaf::ComplexMatrix:
      return UnsizedLeaf::Matrix;
    default:
      return leaf;
  }
}

UnsizedView to_real_view(UnsizedView view) {
  view.leaf = to_real_leaf(view.leaf);
  return view;
}

std::string to_real_base(const std::string& base) {
  if (base == "SComplex") return "SReal";
  if (base == "SComplexVector") return "SVector";
  if (base == "SComplexRowVector") return "SRowVector";
  if (base == "SComplexMatrix") return "SMatrix";
  return base;
}

SizedType to_real_sized(SizedType type) {
  if (type.base == "SArray") {
    type.elem_base = to_real_base(type.elem_base);
  } else if (!type.base.empty()) {
    type.base = to_real_base(type.base);
  }
  type.unsized = to_real_view(type.unsized);
  return type;
}

bool is_complex_sized(const SizedType& type) {
  return is_complex(type) ||
         (type.base.empty() && is_complex_view(type.unsized));
}

bool is_complex_expr(const Expr& e) { return is_complex_view(e.unsized); }

bool expr_uses_complex(const Expr& e) {
  if (is_complex_expr(e)) return true;
  if (e.kind == Expr::FunApp && e.fn_lib == Expr::Lib::StanLib &&
      e.name == "to_complex")
    return true;
  for (const Expr& a : e.args)
    if (expr_uses_complex(a)) return true;
  return false;
}

bool stmt_uses_complex(const Stmt& s) {
  if (s.kind == Stmt::Decl && is_complex_sized(s.decl_type)) return true;
  bool found = false;
  for_each_expr(s, [&](const Expr& e) {
    if (!found && expr_uses_complex(e)) found = true;
  });
  if (found) return true;
  for (const Stmt& child : s.body)
    if (stmt_uses_complex(child)) return true;
  return false;
}

bool program_uses_complex(const Program& p) {
  for (const auto& [name, type] : p.input_vars)
    if (is_complex_sized(type)) return true;
  for (const OutputVar& out : p.output_vars)
    if (is_complex_sized(out.type)) return true;
  for (const FunDef& f : p.fun_defs) {
    for (const UnsizedView& v : f.arg_views)
      if (is_complex_view(v)) return true;
    for (const UnsizedView& v : f.results)
      if (is_complex_view(v)) return true;
    for (const Stmt& s : f.body)
      if (stmt_uses_complex(s)) return true;
  }
  for (const auto* body : {&p.prepare_data, &p.log_prob, &p.generate_quantities,
                           &p.transform_inits})
    for (const Stmt& s : *body)
      if (stmt_uses_complex(s)) return true;
  return false;
}

// ---- Real MIR builders ---------------------------------------------------

Expr mk_real(double v) {
  Expr e;
  e.kind = Expr::LitReal;
  e.lit = v;
  e.data_only = true;
  e.unsized = {0, UnsizedLeaf::Real};
  return e;
}

Expr mk_int(long v) {
  Expr e;
  e.kind = Expr::LitInt;
  e.lit_i = v;
  e.lit = static_cast<double>(v);
  e.data_only = true;
  e.unsized = {0, UnsizedLeaf::Int};
  return e;
}

Expr mk_str(std::string s) {
  Expr e;
  e.kind = Expr::LitStr;
  e.lit_s = std::move(s);
  e.data_only = true;
  return e;
}

Expr mk_var(std::string name, UnsizedView view, bool data_only) {
  Expr e;
  e.kind = Expr::Var;
  e.name = std::move(name);
  e.unsized = view;
  e.data_only = data_only;
  return e;
}

bool all_data(const std::vector<Expr>& args) {
  for (const Expr& a : args)
    if (!a.data_only) return false;
  return true;
}

Expr mk_call(std::string name, std::vector<Expr> args, UnsizedView view,
             Expr::Lib lib = Expr::Lib::StanLib) {
  Expr e;
  e.kind = Expr::FunApp;
  e.fn_lib = lib;
  e.name = std::move(name);
  e.data_only = all_data(args);
  e.unsized = view;
  e.args = std::move(args);
  return e;
}

Expr mk_unary(const char* name, Expr a, UnsizedView view) {
  return mk_call(name, {std::move(a)}, view);
}

Expr mk_bin(const char* name, Expr a, Expr b, UnsizedView view) {
  return mk_call(name, {std::move(a), std::move(b)}, view);
}

Expr mk_idx_single(Expr i) {
  Expr idx;
  idx.kind = Expr::IndexSingle;
  idx.data_only = i.data_only;
  idx.args.push_back(std::move(i));
  return idx;
}

Expr mk_indexed(Expr base, std::vector<Expr> indices, UnsizedView view) {
  Expr e;
  e.kind = Expr::Indexed;
  e.data_only = base.data_only;
  e.unsized = view;
  e.args.reserve(1 + indices.size());
  e.args.push_back(std::move(base));
  for (Expr& idx : indices) e.args.push_back(std::move(idx));
  return e;
}

Expr mk_ternary(Expr cond, Expr t, Expr f, UnsizedView view) {
  Expr e;
  e.kind = Expr::TernaryIf;
  e.data_only = cond.data_only && t.data_only && f.data_only;
  e.unsized = view;
  e.args = {std::move(cond), std::move(t), std::move(f)};
  return e;
}

Expr mk_and(Expr a, Expr b) {
  Expr e;
  e.kind = Expr::EAnd;
  e.data_only = a.data_only && b.data_only;
  e.unsized = {0, UnsizedLeaf::Int};
  e.args = {std::move(a), std::move(b)};
  return e;
}

Expr mk_or(Expr a, Expr b) {
  Expr e;
  e.kind = Expr::EOr;
  e.data_only = a.data_only && b.data_only;
  e.unsized = {0, UnsizedLeaf::Int};
  e.args = {std::move(a), std::move(b)};
  return e;
}

Stmt mk_decl_unsized(std::string id, UnsizedView view, bool data_only,
                     std::optional<Expr> init = std::nullopt) {
  Stmt s;
  s.kind = Stmt::Decl;
  s.decl_id = std::move(id);
  s.decl_type = detail::unsized_declaration(view, "");
  s.decl_data_only = data_only;
  if (init) {
    s.has_init = true;
    s.init = std::move(*init);
  }
  return s;
}

Stmt mk_decl_sized(std::string id, SizedType type, bool data_only) {
  Stmt s;
  s.kind = Stmt::Decl;
  s.decl_id = std::move(id);
  s.decl_type = std::move(type);
  s.decl_data_only = data_only;
  return s;
}

Stmt mk_assign(std::string lhs, std::vector<Expr> idx, Expr rhs) {
  Stmt s;
  s.kind = Stmt::Assignment;
  s.lhs = std::move(lhs);
  s.lhs_idx = std::move(idx);
  s.rhs = std::move(rhs);
  return s;
}

Stmt mk_for(std::string var, Expr lo, Expr hi, std::vector<Stmt> body) {
  Stmt block;
  block.kind = Stmt::Block;
  block.body = std::move(body);
  Stmt f;
  f.kind = Stmt::For;
  f.loopvar = std::move(var);
  f.lower = std::move(lo);
  f.upper = std::move(hi);
  f.body.push_back(std::move(block));
  return f;
}

Stmt mk_if(Expr cond, std::vector<Stmt> then_body,
           std::vector<Stmt> else_body = {}) {
  Stmt s;
  s.kind = Stmt::IfElse;
  s.cond = std::move(cond);
  Stmt tb;
  tb.kind = Stmt::Block;
  tb.body = std::move(then_body);
  s.body.push_back(std::move(tb));
  if (!else_body.empty()) {
    Stmt eb;
    eb.kind = Stmt::Block;
    eb.body = std::move(else_body);
    s.body.push_back(std::move(eb));
  }
  return s;
}

Stmt mk_write_param(Expr value, std::optional<Transform> write_transform = {}) {
  Stmt s;
  s.kind = Stmt::NRFunApp;
  s.fn_lib = Expr::Lib::Internal;
  s.fn_name = "FnWriteParam";
  s.write_transform = std::move(write_transform);
  s.fn_args.push_back(std::move(value));
  return s;
}

constexpr UnsizedView kRealScalar{0, UnsizedLeaf::Real};
constexpr UnsizedView kIntScalar{0, UnsizedLeaf::Int};

bool is_scalar_real_or_int(const Expr& e) {
  return e.unsized.depth == 0 &&
         (e.unsized.leaf == UnsizedLeaf::Real ||
          e.unsized.leaf == UnsizedLeaf::Int);
}

bool is_eigen_real_view(const UnsizedView& v) {
  return v.depth == 0 && (v.leaf == UnsizedLeaf::Vector ||
                          v.leaf == UnsizedLeaf::RowVector ||
                          v.leaf == UnsizedLeaf::Matrix);
}

bool is_cheap_leaf(const Expr& e) {
  return e.kind == Expr::Var || e.kind == Expr::LitReal ||
         e.kind == Expr::LitInt;
}

// Convert scalar int expression to real so temporary decls match SReal.
Expr promote_int_to_real(Expr e) {
  if (e.unsized.depth == 0 && e.unsized.leaf == UnsizedLeaf::Int) {
    if (e.kind == Expr::LitInt) return mk_real(static_cast<double>(e.lit_i));
    return mk_bin("Plus__", std::move(e), mk_real(0.0), kRealScalar);
  }
  return e;
}

// Shape extents (1-based `dims(x)[k]` or `rows`/`cols`) for any real expr `x`.
std::vector<Expr> expr_extents(const Expr& x) {
  std::vector<Expr> dims;
  if (x.unsized.depth == 0) {
    if (x.unsized.leaf == UnsizedLeaf::Vector) {
      dims.push_back(mk_unary("rows", x, kIntScalar));
    } else if (x.unsized.leaf == UnsizedLeaf::RowVector) {
      dims.push_back(mk_unary("cols", x, kIntScalar));
    } else if (x.unsized.leaf == UnsizedLeaf::Matrix) {
      dims.push_back(mk_unary("rows", x, kIntScalar));
      dims.push_back(mk_unary("cols", x, kIntScalar));
    }
    return dims;
  }
  size_t leaf_rank = 0;
  if (x.unsized.leaf == UnsizedLeaf::Vector ||
      x.unsized.leaf == UnsizedLeaf::RowVector)
    leaf_rank = 1;
  else if (x.unsized.leaf == UnsizedLeaf::Matrix)
    leaf_rank = 2;
  const size_t total = static_cast<size_t>(x.unsized.depth) + leaf_rank;
  Expr d = mk_unary("dims", x, UnsizedView{1, UnsizedLeaf::Int});
  for (size_t k = 0; k < total; ++k)
    dims.push_back(
        mk_indexed(d, {mk_idx_single(mk_int(static_cast<long>(k + 1)))},
                   kIntScalar));
  return dims;
}

SizedType sized_type_for(UnsizedView real_view, std::vector<Expr> dims) {
  SizedType t;
  const auto leaf_name = [](UnsizedLeaf leaf) -> std::string {
    switch (leaf) {
      case UnsizedLeaf::Int:
        return "SInt";
      case UnsizedLeaf::Real:
        return "SReal";
      case UnsizedLeaf::Vector:
        return "SVector";
      case UnsizedLeaf::RowVector:
        return "SRowVector";
      case UnsizedLeaf::Matrix:
        return "SMatrix";
      default:
        return "";
    }
  };
  if (real_view.depth == 0) {
    t.base = leaf_name(real_view.leaf);
  } else {
    t.base = "SArray";
    t.elem_base = leaf_name(real_view.leaf);
  }
  t.dims = std::move(dims);
  return t;
}

Expr broadcast_scalar(const Expr& scalar, UnsizedView target_view,
                      const Expr& shape_donor) {
  Expr s = promote_int_to_real(scalar);
  if (target_view.depth == 0) {
    if (target_view.leaf == UnsizedLeaf::Real) return s;
    if (target_view.leaf == UnsizedLeaf::Vector)
      return mk_call("rep_vector",
                     {std::move(s), mk_unary("rows", shape_donor, kIntScalar)},
                     target_view);
    if (target_view.leaf == UnsizedLeaf::RowVector)
      return mk_call("rep_row_vector",
                     {std::move(s), mk_unary("cols", shape_donor, kIntScalar)},
                     target_view);
    if (target_view.leaf == UnsizedLeaf::Matrix)
      return mk_call("rep_matrix",
                     {std::move(s), mk_unary("rows", shape_donor, kIntScalar),
                      mk_unary("cols", shape_donor, kIntScalar)},
                     target_view);
  }
  std::vector<Expr> dims = expr_extents(shape_donor);
  const size_t array_dims = target_view.depth;
  Expr leaf_val = std::move(s);
  if (target_view.leaf == UnsizedLeaf::Vector) {
    leaf_val = mk_call("rep_vector", {std::move(leaf_val), dims[array_dims]},
                       UnsizedView{0, UnsizedLeaf::Vector});
  } else if (target_view.leaf == UnsizedLeaf::RowVector) {
    leaf_val =
        mk_call("rep_row_vector", {std::move(leaf_val), dims[array_dims]},
                UnsizedView{0, UnsizedLeaf::RowVector});
  } else if (target_view.leaf == UnsizedLeaf::Matrix) {
    leaf_val = mk_call("rep_matrix",
                       {std::move(leaf_val), dims[array_dims],
                        dims[array_dims + 1]},
                       UnsizedView{0, UnsizedLeaf::Matrix});
  }
  std::vector<Expr> args;
  args.push_back(std::move(leaf_val));
  for (size_t k = 0; k < array_dims; ++k) args.push_back(dims[k]);
  return mk_call("rep_array", std::move(args), target_view);
}

Expr zero_like(const Expr& donor) {
  return broadcast_scalar(mk_real(0.0), to_real_view(donor.unsized), donor);
}

// Componentwise StanLib functions: apply identically to `.re` and `.im`
// (passing any non-complex extra arguments unchanged).
bool is_componentwise_complex_fn(std::string_view name) {
  static constexpr std::string_view kFns[] = {
      "Transpose__", "rep_vector", "rep_row_vector", "rep_matrix",
      "rep_array",   "diag_matrix", "diagonal",      "append_row",
      "append_col",  "append_array", "head",         "tail",
      "segment",     "reverse",     "row",           "col",
      "sub_row",     "sub_col",     "block",         "to_vector",
      "to_row_vector", "to_matrix", "to_array_1d",   "to_array_2d",
      "sum",         "cumulative_sum", "mean",       "trace",
  };
  for (std::string_view fn : kFns)
    if (name == fn) return true;
  return false;
}

bool is_bilinear_complex_fn(std::string_view name) {
  return name == "rows_dot_product" || name == "columns_dot_product" ||
         name == "diag_pre_multiply" || name == "diag_post_multiply";
}

struct Pair {
  Expr re;
  Expr im;
};

struct FunRewriteInfo {
  std::string orig_key;
  std::string new_overload;
  std::vector<bool> arg_is_complex;
  std::vector<bool> res_is_complex;
  bool any_complex = false;
};

enum class Section { PrepareData, LogProb, WriteArray, TransformInits, Function };

class Desugarer {
 public:
  explicit Desugarer(Program& prog) : prog_(prog) {}

  void run() {
    plan_functions();
    rewrite_functions();
    rewrite_interface_and_sections();
  }

 private:
  std::string fresh(const char* prefix) {
    return std::string("cx.") + prefix + std::to_string(next_id_++);
  }

  Expr bind_temp(const Expr& e, std::vector<Stmt>& out) {
    if (is_cheap_leaf(e)) return e;
    std::string id = fresh("t");
    UnsizedView v = e.unsized;
    Expr init = e;
    if (v.depth == 0 && v.leaf == UnsizedLeaf::Unknown)
      throw CompileError("complex desugaring met an untyped expression");
    out.push_back(mk_decl_unsized(id, v, init.data_only, std::move(init)));
    return mk_var(std::move(id), v, e.data_only);
  }

  Pair bind_pair(const Pair& p, std::vector<Stmt>& out) {
    return {bind_temp(p.re, out), bind_temp(p.im, out)};
  }

  // ---- Scalar complex math formulas (all verified to ~1e-15 vs std::complex)

  Pair scalar_mul(const Pair& a, const Pair& b, std::vector<Stmt>& out) {
    Pair ab = bind_pair(a, out);
    Pair bb = bind_pair(b, out);
    Expr re = mk_bin("Minus__",
                     mk_bin("Times__", ab.re, bb.re, kRealScalar),
                     mk_bin("Times__", ab.im, bb.im, kRealScalar), kRealScalar);
    Expr im = mk_bin("Plus__",
                     mk_bin("Times__", ab.re, bb.im, kRealScalar),
                     mk_bin("Times__", ab.im, bb.re, kRealScalar), kRealScalar);
    return {std::move(re), std::move(im)};
  }

  // Numerically stable Smith's formula (overflow-free, exact derivatives).
  Pair scalar_div(const Pair& num, const Pair& den, std::vector<Stmt>& out) {
    Pair n = bind_pair(num, out);
    Pair d = bind_pair(den, out);
    const bool data_only = n.re.data_only && n.im.data_only && d.re.data_only &&
                           d.im.data_only;
    std::string out_re = fresh("dr");
    std::string out_im = fresh("di");
    out.push_back(mk_decl_unsized(out_re, kRealScalar, data_only));
    out.push_back(mk_decl_unsized(out_im, kRealScalar, data_only));

    Expr cond = mk_bin("Geq__", mk_unary("abs", d.re, kRealScalar),
                       mk_unary("abs", d.im, kRealScalar), kIntScalar);

    // Branch 1: |c| >= |d|
    std::vector<Stmt> b1;
    Expr r1 = bind_temp(mk_bin("Divide__", d.im, d.re, kRealScalar), b1);
    Expr den1 = bind_temp(
        mk_bin("Plus__", d.re, mk_bin("Times__", d.im, r1, kRealScalar),
               kRealScalar),
        b1);
    b1.push_back(mk_assign(
        out_re, {},
        mk_bin("Divide__",
               mk_bin("Plus__", n.re, mk_bin("Times__", n.im, r1, kRealScalar),
                      kRealScalar),
               den1, kRealScalar)));
    b1.push_back(mk_assign(
        out_im, {},
        mk_bin("Divide__",
               mk_bin("Minus__", n.im, mk_bin("Times__", n.re, r1, kRealScalar),
                      kRealScalar),
               den1, kRealScalar)));

    // Branch 2: |c| < |d|
    std::vector<Stmt> b2;
    Expr r2 = bind_temp(mk_bin("Divide__", d.re, d.im, kRealScalar), b2);
    Expr den2 = bind_temp(
        mk_bin("Plus__", d.im, mk_bin("Times__", d.re, r2, kRealScalar),
               kRealScalar),
        b2);
    b2.push_back(mk_assign(
        out_re, {},
        mk_bin("Divide__",
               mk_bin("Plus__", mk_bin("Times__", n.re, r2, kRealScalar), n.im,
                      kRealScalar),
               den2, kRealScalar)));
    b2.push_back(mk_assign(
        out_im, {},
        mk_bin("Divide__",
               mk_bin("Minus__", mk_bin("Times__", n.im, r2, kRealScalar), n.re,
                      kRealScalar),
               den2, kRealScalar)));

    out.push_back(mk_if(std::move(cond), std::move(b1), std::move(b2)));
    return {mk_var(out_re, kRealScalar, data_only),
            mk_var(out_im, kRealScalar, data_only)};
  }

  Pair scalar_exp(const Pair& z, std::vector<Stmt>& out) {
    Pair p = bind_pair(z, out);
    Expr r = bind_temp(mk_unary("exp", p.re, kRealScalar), out);
    return {mk_bin("Times__", r, mk_unary("cos", p.im, kRealScalar),
                   kRealScalar),
            mk_bin("Times__", r, mk_unary("sin", p.im, kRealScalar),
                   kRealScalar)};
  }

  Pair scalar_log(const Pair& z, std::vector<Stmt>& out) {
    Pair p = bind_pair(z, out);
    Expr re = mk_unary("log", mk_bin("hypot", p.re, p.im, kRealScalar),
                       kRealScalar);
    Expr im = mk_bin("atan2", p.im, p.re, kRealScalar);
    return {std::move(re), std::move(im)};
  }

  // Principal sqrt with explicit branch-cut sign predicate for x < 0.
  Pair scalar_sqrt_branch(const Pair& z, Expr neg_branch,
                          std::vector<Stmt>& out) {
    Pair p = bind_pair(z, out);
    const bool data_only = p.re.data_only && p.im.data_only;
    Expr r = bind_temp(mk_bin("hypot", p.re, p.im, kRealScalar), out);
    std::string out_re = fresh("sr");
    std::string out_im = fresh("si");
    out.push_back(mk_decl_unsized(out_re, kRealScalar, data_only));
    out.push_back(mk_decl_unsized(out_im, kRealScalar, data_only));

    std::vector<Stmt> b_pos;
    Expr u = bind_temp(
        mk_unary("sqrt",
                 mk_bin("Times__", mk_real(0.5),
                        mk_bin("Plus__", r, p.re, kRealScalar), kRealScalar),
                 kRealScalar),
        b_pos);
    b_pos.push_back(mk_assign(out_re, {}, u));
    b_pos.push_back(mk_assign(
        out_im, {},
        mk_ternary(mk_bin("Equals__", u, mk_real(0.0), kIntScalar),
                   mk_real(0.0),
                   mk_bin("Divide__",
                          mk_bin("Times__", mk_real(0.5), p.im, kRealScalar), u,
                          kRealScalar),
                   kRealScalar)));

    std::vector<Stmt> b_neg;
    Expr v_abs = bind_temp(
        mk_unary("sqrt",
                 mk_bin("Times__", mk_real(0.5),
                        mk_bin("Minus__", r, p.re, kRealScalar), kRealScalar),
                 kRealScalar),
        b_neg);
    Expr v = bind_temp(
        mk_ternary(std::move(neg_branch), mk_unary("PMinus__", v_abs, kRealScalar),
                   v_abs, kRealScalar),
        b_neg);
    b_neg.push_back(mk_assign(
        out_re, {},
        mk_ternary(mk_bin("Equals__", v_abs, mk_real(0.0), kIntScalar),
                   mk_real(0.0),
                   mk_bin("Divide__",
                          mk_bin("Times__", mk_real(0.5), p.im, kRealScalar), v,
                          kRealScalar),
                   kRealScalar)));
    b_neg.push_back(mk_assign(out_im, {}, v));

    out.push_back(mk_if(mk_bin("Geq__", p.re, mk_real(0.0), kIntScalar),
                        std::move(b_pos), std::move(b_neg)));
    return {mk_var(out_re, kRealScalar, data_only),
            mk_var(out_im, kRealScalar, data_only)};
  }

  Pair scalar_sqrt(const Pair& z, std::vector<Stmt>& out) {
    Pair p = bind_pair(z, out);
    return scalar_sqrt_branch(p, mk_bin("Less__", p.im, mk_real(0.0), kIntScalar),
                              out);
  }

  Pair scalar_pow(const Pair& base, const Pair& expo, std::vector<Stmt>& out) {
    Pair a = bind_pair(base, out);
    Pair b = bind_pair(expo, out);
    const bool data_only = a.re.data_only && a.im.data_only && b.re.data_only &&
                           b.im.data_only;
    std::string out_re = fresh("pr");
    std::string out_im = fresh("pi");
    out.push_back(mk_decl_unsized(out_re, kRealScalar, data_only));
    out.push_back(mk_decl_unsized(out_im, kRealScalar, data_only));

    Expr a_zero = mk_and(mk_bin("Equals__", a.re, mk_real(0.0), kIntScalar),
                         mk_bin("Equals__", a.im, mk_real(0.0), kIntScalar));
    Expr b_zero = mk_and(mk_bin("Equals__", b.re, mk_real(0.0), kIntScalar),
                         mk_bin("Equals__", b.im, mk_real(0.0), kIntScalar));
    std::vector<Stmt> b_z;
    b_z.push_back(
        mk_assign(out_re, {},
                  mk_ternary(b_zero, mk_real(1.0), mk_real(0.0), kRealScalar)));
    b_z.push_back(mk_assign(out_im, {}, mk_real(0.0)));

    std::vector<Stmt> b_nz;
    Pair lnz = scalar_log(a, b_nz);
    Pair prod = scalar_mul(b, lnz, b_nz);
    Pair res = scalar_exp(prod, b_nz);
    b_nz.push_back(mk_assign(out_re, {}, res.re));
    b_nz.push_back(mk_assign(out_im, {}, res.im));

    out.push_back(mk_if(std::move(a_zero), std::move(b_z), std::move(b_nz)));
    return {mk_var(out_re, kRealScalar, data_only),
            mk_var(out_im, kRealScalar, data_only)};
  }

  Pair scalar_sin(const Pair& z, std::vector<Stmt>& out) {
    Pair p = bind_pair(z, out);
    return {mk_bin("Times__", mk_unary("sin", p.re, kRealScalar),
                   mk_unary("cosh", p.im, kRealScalar), kRealScalar),
            mk_bin("Times__", mk_unary("cos", p.re, kRealScalar),
                   mk_unary("sinh", p.im, kRealScalar), kRealScalar)};
  }

  Pair scalar_cos(const Pair& z, std::vector<Stmt>& out) {
    Pair p = bind_pair(z, out);
    return {mk_bin("Times__", mk_unary("cos", p.re, kRealScalar),
                   mk_unary("cosh", p.im, kRealScalar), kRealScalar),
            mk_unary("PMinus__",
                     mk_bin("Times__", mk_unary("sin", p.re, kRealScalar),
                            mk_unary("sinh", p.im, kRealScalar), kRealScalar),
                     kRealScalar)};
  }

  Pair scalar_tan(const Pair& z, std::vector<Stmt>& out) {
    Pair p = bind_pair(z, out);
    Expr sx = bind_temp(mk_unary("sin", p.re, kRealScalar), out);
    Expr cx = bind_temp(mk_unary("cos", p.re, kRealScalar), out);
    Expr ty = bind_temp(mk_unary("tanh", p.im, kRealScalar), out);
    return scalar_div(
        {sx, mk_bin("Times__", cx, ty, kRealScalar)},
        {cx, mk_unary("PMinus__", mk_bin("Times__", sx, ty, kRealScalar),
                      kRealScalar)},
        out);
  }

  Pair scalar_sinh(const Pair& z, std::vector<Stmt>& out) {
    Pair p = bind_pair(z, out);
    return {mk_bin("Times__", mk_unary("sinh", p.re, kRealScalar),
                   mk_unary("cos", p.im, kRealScalar), kRealScalar),
            mk_bin("Times__", mk_unary("cosh", p.re, kRealScalar),
                   mk_unary("sin", p.im, kRealScalar), kRealScalar)};
  }

  Pair scalar_cosh(const Pair& z, std::vector<Stmt>& out) {
    Pair p = bind_pair(z, out);
    return {mk_bin("Times__", mk_unary("cosh", p.re, kRealScalar),
                   mk_unary("cos", p.im, kRealScalar), kRealScalar),
            mk_bin("Times__", mk_unary("sinh", p.re, kRealScalar),
                   mk_unary("sin", p.im, kRealScalar), kRealScalar)};
  }

  Pair scalar_tanh(const Pair& z, std::vector<Stmt>& out) {
    Pair p = bind_pair(z, out);
    Expr tx = bind_temp(mk_unary("tanh", p.re, kRealScalar), out);
    Expr sy = bind_temp(mk_unary("sin", p.im, kRealScalar), out);
    Expr cy = bind_temp(mk_unary("cos", p.im, kRealScalar), out);
    return scalar_div({mk_bin("Times__", tx, cy, kRealScalar), sy},
                      {cy, mk_bin("Times__", tx, sy, kRealScalar)}, out);
  }

  Pair scalar_asinh(const Pair& z, std::vector<Stmt>& out) {
    Pair p = bind_pair(z, out);
    Expr flip = bind_temp(mk_bin("Less__", p.re, mk_real(0.0), kIntScalar), out);
    Expr ax = bind_temp(
        mk_ternary(flip, mk_unary("PMinus__", p.re, kRealScalar), p.re,
                   kRealScalar),
        out);
    Expr ay = bind_temp(
        mk_ternary(flip, mk_unary("PMinus__", p.im, kRealScalar), p.im,
                   kRealScalar),
        out);
    Expr z2_re = mk_bin(
        "Plus__",
        mk_bin("Minus__", mk_bin("Times__", ax, ax, kRealScalar),
               mk_bin("Times__", ay, ay, kRealScalar), kRealScalar),
        mk_real(1.0), kRealScalar);
    Expr z2_im = mk_bin("Times__", mk_real(2.0),
                        mk_bin("Times__", ax, ay, kRealScalar), kRealScalar);
    Pair s = scalar_sqrt_branch(
        {std::move(z2_re), std::move(z2_im)},
        mk_bin("Less__", ay, mk_real(0.0), kIntScalar), out);
    Pair w = bind_pair(
        scalar_log({mk_bin("Plus__", ax, s.re, kRealScalar),
                    mk_bin("Plus__", ay, s.im, kRealScalar)},
                   out),
        out);
    return {mk_ternary(flip, mk_unary("PMinus__", w.re, kRealScalar), w.re,
                       kRealScalar),
            mk_ternary(flip, mk_unary("PMinus__", w.im, kRealScalar), w.im,
                       kRealScalar)};
  }

  // asin(z) = i * asinh(-i * z): matches C99 Annex G across all 4 quadrants
  // and branch cuts.
  Pair scalar_asin(const Pair& z, std::vector<Stmt>& out) {
    Pair p = bind_pair(z, out);
    Pair w = scalar_asinh({p.im, mk_unary("PMinus__", p.re, kRealScalar)}, out);
    return {mk_unary("PMinus__", w.im, kRealScalar), w.re};
  }

  Pair scalar_acos(const Pair& z, std::vector<Stmt>& out) {
    Pair a = scalar_asin(z, out);
    return {mk_bin("Minus__", mk_real(kHalfPi), a.re, kRealScalar),
            mk_unary("PMinus__", a.im, kRealScalar)};
  }

  Pair scalar_acosh(const Pair& z, std::vector<Stmt>& out) {
    Pair p = bind_pair(z, out);
    Expr neg_y = mk_bin("Less__", p.im, mk_real(0.0), kIntScalar);
    Pair s1 = scalar_sqrt_branch(
        {mk_bin("Plus__", p.re, mk_real(1.0), kRealScalar), p.im}, neg_y, out);
    Pair s2 = scalar_sqrt_branch(
        {mk_bin("Minus__", p.re, mk_real(1.0), kRealScalar), p.im}, neg_y, out);
    Pair prod = scalar_mul(s1, s2, out);
    return scalar_log({mk_bin("Plus__", p.re, prod.re, kRealScalar),
                       mk_bin("Plus__", p.im, prod.im, kRealScalar)},
                      out);
  }

  Pair scalar_atanh(const Pair& z, std::vector<Stmt>& out) {
    Pair p = bind_pair(z, out);
    Pair a = scalar_log(
        {mk_bin("Plus__", mk_real(1.0), p.re, kRealScalar), p.im}, out);
    Pair b = scalar_log(
        {mk_bin("Minus__", mk_real(1.0), p.re, kRealScalar),
         mk_unary("PMinus__", p.im, kRealScalar)},
        out);
    return {mk_bin("Times__", mk_real(0.5),
                   mk_bin("Minus__", a.re, b.re, kRealScalar), kRealScalar),
            mk_bin("Times__", mk_real(0.5),
                   mk_bin("Minus__", a.im, b.im, kRealScalar), kRealScalar)};
  }

  // atan(z) = i * atanh(-i * z)
  Pair scalar_atan(const Pair& z, std::vector<Stmt>& out) {
    Pair p = bind_pair(z, out);
    Pair w = scalar_atanh({p.im, mk_unary("PMinus__", p.re, kRealScalar)}, out);
    return {mk_unary("PMinus__", w.im, kRealScalar), w.re};
  }

  Pair scalar_proj(const Pair& z, std::vector<Stmt>& out) {
    Pair p = bind_pair(z, out);
    Expr inf = mk_or(mk_unary("is_inf", p.re, kIntScalar),
                     mk_unary("is_inf", p.im, kIntScalar));
    Expr pos_inf = mk_call("positive_infinity", {}, kRealScalar);
    Expr im_inf = mk_ternary(mk_bin("Less__", p.im, mk_real(0.0), kIntScalar),
                             mk_real(-0.0), mk_real(0.0), kRealScalar);
    return {mk_ternary(inf, std::move(pos_inf), p.re, kRealScalar),
            mk_ternary(inf, std::move(im_inf), p.im, kRealScalar)};
  }

  Pair scalar_unary_math(std::string_view fn, const Pair& z,
                         std::vector<Stmt>& out) {
    if (fn == "exp") return scalar_exp(z, out);
    if (fn == "log") return scalar_log(z, out);
    if (fn == "log10") {
      Pair l = scalar_log(z, out);
      return {mk_bin("Divide__", l.re, mk_real(kLog10), kRealScalar),
              mk_bin("Divide__", l.im, mk_real(kLog10), kRealScalar)};
    }
    if (fn == "sqrt") return scalar_sqrt(z, out);
    if (fn == "sin") return scalar_sin(z, out);
    if (fn == "cos") return scalar_cos(z, out);
    if (fn == "tan") return scalar_tan(z, out);
    if (fn == "sinh") return scalar_sinh(z, out);
    if (fn == "cosh") return scalar_cosh(z, out);
    if (fn == "tanh") return scalar_tanh(z, out);
    if (fn == "asin") return scalar_asin(z, out);
    if (fn == "acos") return scalar_acos(z, out);
    if (fn == "atan") return scalar_atan(z, out);
    if (fn == "asinh") return scalar_asinh(z, out);
    if (fn == "acosh") return scalar_acosh(z, out);
    if (fn == "atanh") return scalar_atanh(z, out);
    if (fn == "proj") return scalar_proj(z, out);
    if (fn == "conj") return {z.re, mk_unary("PMinus__", z.im, kRealScalar)};
    if (fn == "PMinus__")
      return {mk_unary("PMinus__", z.re, kRealScalar),
              mk_unary("PMinus__", z.im, kRealScalar)};
    throw CompileError("complex function '" + std::string(fn) +
                       "' is not supported yet");
  }

  // ---- Generic elementwise container lifting -------------------------------

  // Emit nested loops over `dims` (from outer to inner), invoking `emit_leaf`
  // with the vector of IndexSingle descriptors.
  template <typename LeafFn>
  void emit_index_loops(const std::vector<Expr>& dims, size_t d,
                        std::vector<Expr>& idx, std::vector<Stmt>& out,
                        LeafFn&& emit_leaf) {
    if (d == dims.size()) {
      emit_leaf(idx, out);
      return;
    }
    std::string iv = fresh("i");
    idx.push_back(mk_idx_single(mk_var(iv, kIntScalar, true)));
    std::vector<Stmt> body;
    emit_index_loops(dims, d + 1, idx, body, emit_leaf);
    idx.pop_back();
    out.push_back(mk_for(std::move(iv), mk_int(1), dims[d], std::move(body)));
  }

  // Index a real container or pass a real scalar through unchanged.
  Expr elem_at(const Expr& x, const std::vector<Expr>& idx) {
    if (x.unsized.depth == 0 && (x.unsized.leaf == UnsizedLeaf::Real ||
                                 x.unsized.leaf == UnsizedLeaf::Int))
      return x;
    return mk_indexed(x, idx, kRealScalar);
  }

  template <typename ScalarFn>
  Pair lift_unary_complex(UnsizedView real_view, const Pair& z,
                          std::vector<Stmt>& out, ScalarFn&& fn) {
    if (real_view.depth == 0 && real_view.leaf == UnsizedLeaf::Real)
      return fn(z, out);
    Pair p = bind_pair(z, out);
    const bool data_only = p.re.data_only && p.im.data_only;
    std::vector<Expr> dims = expr_extents(p.re);
    std::string r_id = fresh("cr");
    std::string i_id = fresh("ci");
    out.push_back(mk_decl_sized(r_id, sized_type_for(real_view, dims), data_only));
    out.push_back(mk_decl_sized(i_id, sized_type_for(real_view, dims), data_only));
    std::vector<Expr> idx;
    emit_index_loops(dims, 0, idx, out,
                     [&](const std::vector<Expr>& cur, std::vector<Stmt>& body) {
                       Pair res =
                           fn(Pair{elem_at(p.re, cur), elem_at(p.im, cur)}, body);
                       body.push_back(mk_assign(r_id, cur, std::move(res.re)));
                       body.push_back(mk_assign(i_id, cur, std::move(res.im)));
                     });
    return {mk_var(std::move(r_id), real_view, data_only),
            mk_var(std::move(i_id), real_view, data_only)};
  }

  template <typename ScalarFn>
  Expr lift_unary_to_real(UnsizedView real_view, const Pair& z,
                          std::vector<Stmt>& out, ScalarFn&& fn) {
    if (real_view.depth == 0 && real_view.leaf == UnsizedLeaf::Real)
      return fn(z, out);
    Pair p = bind_pair(z, out);
    const bool data_only = p.re.data_only && p.im.data_only;
    std::vector<Expr> dims = expr_extents(p.re);
    std::string r_id = fresh("rr");
    out.push_back(mk_decl_sized(r_id, sized_type_for(real_view, dims), data_only));
    std::vector<Expr> idx;
    emit_index_loops(dims, 0, idx, out,
                     [&](const std::vector<Expr>& cur, std::vector<Stmt>& body) {
                       Expr res =
                           fn(Pair{elem_at(p.re, cur), elem_at(p.im, cur)}, body);
                       body.push_back(mk_assign(r_id, cur, std::move(res)));
                     });
    return mk_var(std::move(r_id), real_view, data_only);
  }

  template <typename ScalarFn>
  Pair lift_binary_complex(UnsizedView real_view, const Pair& a, const Pair& b,
                           std::vector<Stmt>& out, ScalarFn&& fn) {
    if (real_view.depth == 0 && real_view.leaf == UnsizedLeaf::Real)
      return fn(a, b, out);
    Pair ab = bind_pair(a, out);
    Pair bb = bind_pair(b, out);
    const bool data_only = ab.re.data_only && ab.im.data_only &&
                           bb.re.data_only && bb.im.data_only;
    const Expr& donor =
        (ab.re.unsized.depth > 0 || ab.re.unsized.leaf != UnsizedLeaf::Real)
            ? ab.re
            : bb.re;
    std::vector<Expr> dims = expr_extents(donor);
    std::string r_id = fresh("br");
    std::string i_id = fresh("bi");
    out.push_back(mk_decl_sized(r_id, sized_type_for(real_view, dims), data_only));
    out.push_back(mk_decl_sized(i_id, sized_type_for(real_view, dims), data_only));
    std::vector<Expr> idx;
    emit_index_loops(
        dims, 0, idx, out,
        [&](const std::vector<Expr>& cur, std::vector<Stmt>& body) {
          Pair res = fn(Pair{elem_at(ab.re, cur), elem_at(ab.im, cur)},
                        Pair{elem_at(bb.re, cur), elem_at(bb.im, cur)}, body);
          body.push_back(mk_assign(r_id, cur, std::move(res.re)));
          body.push_back(mk_assign(i_id, cur, std::move(res.im)));
        });
    return {mk_var(std::move(r_id), real_view, data_only),
            mk_var(std::move(i_id), real_view, data_only)};
  }

  // ---- Vectorized real fast-paths for Eigen complex containers -------------

  // Fast vectorized unary trig/exp/hyperbolic on Eigen containers (Vector,
  // RowVector, Matrix): emits pure real elementwise MIR directly!
  std::optional<Pair> try_eigen_unary_math(std::string_view fn,
                                           UnsizedView real_view, const Pair& z,
                                           std::vector<Stmt>& out) {
    if (!is_eigen_real_view(real_view)) return std::nullopt;
    if (fn == "conj") return Pair{z.re, mk_unary("PMinus__", z.im, real_view)};
    if (fn == "PMinus__")
      return Pair{mk_unary("PMinus__", z.re, real_view),
                  mk_unary("PMinus__", z.im, real_view)};
    if (fn == "exp") {
      Pair p = bind_pair(z, out);
      Expr r = bind_temp(mk_unary("exp", p.re, real_view), out);
      return Pair{
          mk_bin("EltTimes__", r, mk_unary("cos", p.im, real_view), real_view),
          mk_bin("EltTimes__", r, mk_unary("sin", p.im, real_view), real_view)};
    }
    if (fn == "sin") {
      Pair p = bind_pair(z, out);
      return Pair{mk_bin("EltTimes__", mk_unary("sin", p.re, real_view),
                         mk_unary("cosh", p.im, real_view), real_view),
                  mk_bin("EltTimes__", mk_unary("cos", p.re, real_view),
                         mk_unary("sinh", p.im, real_view), real_view)};
    }
    if (fn == "cos") {
      Pair p = bind_pair(z, out);
      return Pair{
          mk_bin("EltTimes__", mk_unary("cos", p.re, real_view),
                 mk_unary("cosh", p.im, real_view), real_view),
          mk_unary("PMinus__",
                   mk_bin("EltTimes__", mk_unary("sin", p.re, real_view),
                          mk_unary("sinh", p.im, real_view), real_view),
                   real_view)};
    }
    if (fn == "sinh") {
      Pair p = bind_pair(z, out);
      return Pair{mk_bin("EltTimes__", mk_unary("sinh", p.re, real_view),
                         mk_unary("cos", p.im, real_view), real_view),
                  mk_bin("EltTimes__", mk_unary("cosh", p.re, real_view),
                         mk_unary("sin", p.im, real_view), real_view)};
    }
    if (fn == "cosh") {
      Pair p = bind_pair(z, out);
      return Pair{mk_bin("EltTimes__", mk_unary("cosh", p.re, real_view),
                         mk_unary("cos", p.im, real_view), real_view),
                  mk_bin("EltTimes__", mk_unary("sinh", p.re, real_view),
                         mk_unary("sin", p.im, real_view), real_view)};
    }
    return std::nullopt;
  }

  // ---- Index descriptor rewriting ------------------------------------------

  Expr desugar_index(const Expr& idx, std::vector<Stmt>& out) {
    Expr r = idx;
    for (Expr& a : r.args) a = desugar_real_expr(a, out);
    return r;
  }

  Expr bind_index(const Expr& idx, std::vector<Stmt>& out) {
    Expr r = idx;
    for (Expr& a : r.args) a = bind_temp(a, out);
    return r;
  }

  // ---- User function call helpers ------------------------------------------

  std::vector<Expr> expand_udf_args(const std::vector<Expr>& args,
                                    std::vector<Stmt>& out) {
    std::vector<Expr> expanded;
    expanded.reserve(args.size() * 2);
    for (const Expr& a : args) {
      if (is_complex_expr(a)) {
        Pair p = desugar_complex_expr(a, out);
        expanded.push_back(std::move(p.re));
        expanded.push_back(std::move(p.im));
      } else {
        expanded.push_back(desugar_real_expr(a, out));
      }
    }
    return expanded;
  }

  std::string remapped_overload(const std::string& name,
                                const std::string& orig_overload) const {
    const auto it = fun_info_.find(function_key(name, orig_overload));
    return it == fun_info_.end() ? orig_overload : it->second.new_overload;
  }

  // ---- Expression desugaring: complex -> Pair ------------------------------

  Pair desugar_complex_expr(const Expr& e, std::vector<Stmt>& out) {
    if (!is_complex_expr(e)) {
      Expr r = promote_int_to_real(desugar_real_expr(e, out));
      Expr rb = bind_temp(r, out);
      return {rb, zero_like(rb)};
    }
    const UnsizedView real_view = to_real_view(e.unsized);
    switch (e.kind) {
      case Expr::Var:
        return {mk_var(re_name(e.name), real_view, e.data_only),
                mk_var(im_name(e.name), real_view, e.data_only)};

      case Expr::Indexed: {
        Pair base = desugar_complex_expr(e.args[0], out);
        std::vector<Expr> idxs;
        idxs.reserve(e.args.size() - 1);
        for (size_t k = 1; k < e.args.size(); ++k)
          idxs.push_back(bind_index(desugar_index(e.args[k], out), out));
        return {mk_indexed(std::move(base.re), idxs, real_view),
                mk_indexed(std::move(base.im), std::move(idxs), real_view)};
      }

      case Expr::TernaryIf: {
        Expr cond = desugar_real_expr(e.args[0], out);
        std::vector<Stmt> t_body, f_body;
        Pair t = desugar_complex_expr(e.args[1], t_body);
        Pair f = desugar_complex_expr(e.args[2], f_body);
        if (t_body.empty() && f_body.empty()) {
          Expr cb = bind_temp(cond, out);
          return {mk_ternary(cb, std::move(t.re), std::move(f.re), real_view),
                  mk_ternary(cb, std::move(t.im), std::move(f.im), real_view)};
        }
        std::string r_id = fresh("tr");
        std::string i_id = fresh("ti");
        out.push_back(mk_decl_unsized(r_id, real_view, e.data_only));
        out.push_back(mk_decl_unsized(i_id, real_view, e.data_only));
        t_body.push_back(mk_assign(r_id, {}, std::move(t.re)));
        t_body.push_back(mk_assign(i_id, {}, std::move(t.im)));
        f_body.push_back(mk_assign(r_id, {}, std::move(f.re)));
        f_body.push_back(mk_assign(i_id, {}, std::move(f.im)));
        out.push_back(
            mk_if(std::move(cond), std::move(t_body), std::move(f_body)));
        return {mk_var(std::move(r_id), real_view, e.data_only),
                mk_var(std::move(i_id), real_view, e.data_only)};
      }

      case Expr::FunApp:
        return desugar_complex_call(e, real_view, out);

      default:
        throw CompileError("unsupported complex expression: " + e.raw);
    }
  }

  Pair desugar_complex_call(const Expr& e, UnsizedView real_view,
                            std::vector<Stmt>& out) {
    // 1. User-defined function returning complex: call via MultiAssign.
    if (e.fn_lib == Expr::Lib::UserDefined) {
      std::vector<Expr> args = expand_udf_args(e.args, out);
      Expr call;
      call.kind = Expr::FunApp;
      call.fn_lib = Expr::Lib::UserDefined;
      call.name = e.name;
      call.fn_suffix = e.fn_suffix;
      call.fn_propto = e.fn_propto;
      call.fn_overload = remapped_overload(e.name, e.fn_overload);
      call.data_only = e.data_only;
      call.args = std::move(args);

      std::string r_id = fresh("ur");
      std::string i_id = fresh("ui");
      out.push_back(mk_decl_unsized(r_id, real_view, e.data_only));
      out.push_back(mk_decl_unsized(i_id, real_view, e.data_only));
      Stmt ma;
      ma.kind = Stmt::MultiAssign;
      ma.rhs = std::move(call);
      ma.fn_args.push_back(mk_var(r_id, real_view, e.data_only));
      ma.fn_args.push_back(mk_var(i_id, real_view, e.data_only));
      out.push_back(std::move(ma));
      return {mk_var(std::move(r_id), real_view, e.data_only),
              mk_var(std::move(i_id), real_view, e.data_only)};
    }

    // 2. Compiler internal builders.
    if (e.fn_lib == Expr::Lib::Internal) {
      if (e.name == "FnMakeArray" || e.name == "FnMakeRowVec") {
        std::vector<Expr> re_args, im_args;
        re_args.reserve(e.args.size());
        im_args.reserve(e.args.size());
        for (const Expr& a : e.args) {
          Pair p = desugar_complex_expr(a, out);
          re_args.push_back(std::move(p.re));
          im_args.push_back(std::move(p.im));
        }
        return {mk_call(e.name, std::move(re_args), real_view,
                        Expr::Lib::Internal),
                mk_call(e.name, std::move(im_args), real_view,
                        Expr::Lib::Internal)};
      }
      if ((e.name == "FnDeepCopy" || e.name == "FnToRef") &&
          e.args.size() == 1) {
        return desugar_complex_expr(e.args[0], out);
      }
      throw CompileError("unsupported internal complex call: " + e.name);
    }

    // 3. StanLib constructors & polar.
    const std::string& fn = e.name;
    if (fn == "to_complex") {
      if (e.args.empty()) return {mk_real(0.0), mk_real(0.0)};
      if (e.args.size() == 1) {
        if (is_complex_expr(e.args[0]))
          return desugar_complex_expr(e.args[0], out);
        Expr r = promote_int_to_real(desugar_real_expr(e.args[0], out));
        Expr rb = bind_temp(r, out);
        return {rb, zero_like(rb)};
      }
      if (e.args.size() == 2) {
        Expr r = promote_int_to_real(desugar_real_expr(e.args[0], out));
        Expr i = promote_int_to_real(desugar_real_expr(e.args[1], out));
        if (is_scalar_real_or_int(r) && !is_scalar_real_or_int(i)) {
          Expr ib = bind_temp(i, out);
          return {broadcast_scalar(r, real_view, ib), ib};
        }
        if (!is_scalar_real_or_int(r) && is_scalar_real_or_int(i)) {
          Expr rb = bind_temp(r, out);
          return {rb, broadcast_scalar(i, real_view, rb)};
        }
        return {std::move(r), std::move(i)};
      }
    }
    if (fn == "polar" && e.args.size() == 2) {
      Expr r = bind_temp(promote_int_to_real(desugar_real_expr(e.args[0], out)),
                         out);
      Expr th = bind_temp(
          promote_int_to_real(desugar_real_expr(e.args[1], out)), out);
      return {mk_bin("Times__", r, mk_unary("cos", th, kRealScalar),
                     kRealScalar),
              mk_bin("Times__", r, mk_unary("sin", th, kRealScalar),
                     kRealScalar)};
    }

    // 4. Unary operators.
    if (fn == "PPlus__" && e.args.size() == 1)
      return desugar_complex_expr(e.args[0], out);

    // 5. Binary +, -.
    if ((fn == "Plus__" || fn == "Minus__") && e.args.size() == 2) {
      Pair a = desugar_complex_expr(e.args[0], out);
      Pair b = desugar_complex_expr(e.args[1], out);
      return {mk_bin(fn.c_str(), std::move(a.re), std::move(b.re), real_view),
              mk_bin(fn.c_str(), std::move(a.im), std::move(b.im), real_view)};
    }

    // 6. Multiply (`Times__` for scalar/matmul/scalar*mat, `EltTimes__` for .*).
    // Note: in Stan Math, `multiply(complex_row_vector, complex_vector)`
    // delegates to `dot_product` (Eigen `.dot()`), which conjugates the LHS.
    if ((fn == "Times__" || fn == "EltTimes__") && e.args.size() == 2) {
      Pair a = bind_pair(desugar_complex_expr(e.args[0], out), out);
      Pair b = bind_pair(desugar_complex_expr(e.args[1], out), out);
      const char* mul = fn.c_str();
      const bool hermitian_rv_v =
          fn == "Times__" &&
          a.re.unsized.depth == 0 && a.re.unsized.leaf == UnsizedLeaf::RowVector &&
          b.re.unsized.depth == 0 && b.re.unsized.leaf == UnsizedLeaf::Vector;
      Expr re = mk_bin(hermitian_rv_v ? "Plus__" : "Minus__",
                       mk_bin(mul, a.re, b.re, real_view),
                       mk_bin(mul, a.im, b.im, real_view), real_view);
      Expr im = mk_bin(hermitian_rv_v ? "Minus__" : "Plus__",
                       mk_bin(mul, a.re, b.im, real_view),
                       mk_bin(mul, a.im, b.re, real_view), real_view);
      return {std::move(re), std::move(im)};
    }

    // 7. Division (`Divide__`, `EltDivide__`).
    if ((fn == "Divide__" || fn == "EltDivide__") && e.args.size() == 2) {
      Pair a = desugar_complex_expr(e.args[0], out);
      Pair b = desugar_complex_expr(e.args[1], out);
      // Container / scalar: compute 1/b once via Smith's formula, then scale.
      if (b.re.unsized.depth == 0 && b.re.unsized.leaf == UnsizedLeaf::Real &&
          !(real_view.depth == 0 && real_view.leaf == UnsizedLeaf::Real)) {
        Pair inv = bind_pair(
            scalar_div({mk_real(1.0), mk_real(0.0)}, b, out), out);
        Pair ab = bind_pair(a, out);
        Expr re = mk_bin("Minus__", mk_bin("Times__", ab.re, inv.re, real_view),
                         mk_bin("Times__", ab.im, inv.im, real_view),
                         real_view);
        Expr im = mk_bin("Plus__", mk_bin("Times__", ab.re, inv.im, real_view),
                         mk_bin("Times__", ab.im, inv.re, real_view),
                         real_view);
        return {std::move(re), std::move(im)};
      }
      return lift_binary_complex(
          real_view, a, b, out,
          [this](const Pair& x, const Pair& y, std::vector<Stmt>& body) {
            return scalar_div(x, y, body);
          });
    }

    // 8. Power (`Pow__`, `pow`).
    if ((fn == "Pow__" || fn == "pow") && e.args.size() == 2) {
      Pair a = desugar_complex_expr(e.args[0], out);
      Pair b = desugar_complex_expr(e.args[1], out);
      return lift_binary_complex(
          real_view, a, b, out,
          [this](const Pair& x, const Pair& y, std::vector<Stmt>& body) {
            return scalar_pow(x, y, body);
          });
    }

    // 9. Componentwise structural/linear functions (table-driven).
    if (is_componentwise_complex_fn(fn)) {
      std::vector<Expr> re_args, im_args;
      re_args.reserve(e.args.size());
      im_args.reserve(e.args.size());
      for (const Expr& a : e.args) {
        if (is_complex_expr(a)) {
          Pair p = desugar_complex_expr(a, out);
          re_args.push_back(std::move(p.re));
          im_args.push_back(std::move(p.im));
        } else {
          Expr r = bind_temp(desugar_real_expr(a, out), out);
          re_args.push_back(r);
          im_args.push_back(std::move(r));
        }
      }
      return {mk_call(fn, std::move(re_args), real_view),
              mk_call(fn, std::move(im_args), real_view)};
    }

    // 10. Complex dot_product (Eigen Hermitian: sum conj(a_i) * b_i) and
    // bilinear linear algebra (`rows_dot_product`, `columns_dot_product`, ...).
    if (fn == "dot_product" && e.args.size() == 2) {
      Pair a = bind_pair(desugar_complex_expr(e.args[0], out), out);
      Pair b = bind_pair(desugar_complex_expr(e.args[1], out), out);
      Expr re = mk_bin("Plus__", mk_call(fn, {a.re, b.re}, real_view),
                       mk_call(fn, {a.im, b.im}, real_view), real_view);
      Expr im = mk_bin("Minus__", mk_call(fn, {a.re, b.im}, real_view),
                       mk_call(fn, {a.im, b.re}, real_view), real_view);
      return {std::move(re), std::move(im)};
    }
    if (is_bilinear_complex_fn(fn) && e.args.size() == 2) {
      Pair a = bind_pair(desugar_complex_expr(e.args[0], out), out);
      Pair b = bind_pair(desugar_complex_expr(e.args[1], out), out);
      Expr re = mk_bin("Minus__", mk_call(fn, {a.re, b.re}, real_view),
                       mk_call(fn, {a.im, b.im}, real_view), real_view);
      Expr im = mk_bin("Plus__", mk_call(fn, {a.re, b.im}, real_view),
                       mk_call(fn, {a.im, b.re}, real_view), real_view);
      return {std::move(re), std::move(im)};
    }

    // 11. Complex `prod(x)` reduction.
    if (fn == "prod" && e.args.size() == 1) {
      Pair x = bind_pair(desugar_complex_expr(e.args[0], out), out);
      const bool data_only = x.re.data_only && x.im.data_only;
      std::string acc_r = fresh("pr");
      std::string acc_i = fresh("pi");
      out.push_back(mk_decl_unsized(acc_r, kRealScalar, data_only, mk_real(1.0)));
      out.push_back(mk_decl_unsized(acc_i, kRealScalar, data_only, mk_real(0.0)));
      std::vector<Expr> dims = expr_extents(x.re);
      std::vector<Expr> idx;
      emit_index_loops(
          dims, 0, idx, out,
          [&](const std::vector<Expr>& cur, std::vector<Stmt>& body) {
            Pair cur_acc{mk_var(acc_r, kRealScalar, data_only),
                         mk_var(acc_i, kRealScalar, data_only)};
            Pair next = scalar_mul(
                cur_acc, Pair{elem_at(x.re, cur), elem_at(x.im, cur)}, body);
            Pair nb = bind_pair(next, body);
            body.push_back(mk_assign(acc_r, {}, std::move(nb.re)));
            body.push_back(mk_assign(acc_i, {}, std::move(nb.im)));
          });
      return {mk_var(std::move(acc_r), kRealScalar, data_only),
              mk_var(std::move(acc_i), kRealScalar, data_only)};
    }

    // 12. Unary elementary math + conj + proj + unary minus.
    if (e.args.size() == 1) {
      static constexpr std::string_view kUnary[] = {
          "exp",   "log",   "log10", "sqrt", "sin",   "cos",   "tan",
          "sinh",  "cosh",  "tanh",  "asin", "acos",  "atan",  "asinh",
          "acosh", "atanh", "proj",  "conj", "PMinus__",
      };
      bool known = false;
      for (std::string_view k : kUnary)
        if (fn == k) known = true;
      if (known) {
        Pair z = desugar_complex_expr(e.args[0], out);
        if (auto fast = try_eigen_unary_math(fn, real_view, z, out))
          return std::move(*fast);
        return lift_unary_complex(
            real_view, z, out,
            [this, fn](const Pair& s, std::vector<Stmt>& body) {
              return scalar_unary_math(fn, s, body);
            });
      }
    }

    throw CompileError("complex function '" + fn + "' is not supported yet");
  }

  // ---- Expression desugaring: real/int/bool -> Expr ------------------------

  Expr desugar_real_expr(const Expr& e, std::vector<Stmt>& out) {
    if (is_complex_expr(e))
      throw CompileError(
          "internal: complex expression appeared in real context: " + e.raw);
    switch (e.kind) {
      case Expr::Var:
      case Expr::LitInt:
      case Expr::LitReal:
      case Expr::LitStr:
      case Expr::Unsupported:
        return e;

      case Expr::Indexed: {
        Expr r = e;
        r.args[0] = desugar_real_expr(e.args[0], out);
        for (size_t k = 1; k < e.args.size(); ++k)
          r.args[k] = desugar_index(e.args[k], out);
        return r;
      }

      case Expr::TernaryIf: {
        Expr cond = desugar_real_expr(e.args[0], out);
        std::vector<Stmt> t_body, f_body;
        Expr t = desugar_real_expr(e.args[1], t_body);
        Expr f = desugar_real_expr(e.args[2], f_body);
        if (t_body.empty() && f_body.empty())
          return mk_ternary(std::move(cond), std::move(t), std::move(f),
                            e.unsized);
        std::string id = fresh("tr");
        out.push_back(mk_decl_unsized(id, e.unsized, e.data_only));
        t_body.push_back(mk_assign(id, {}, std::move(t)));
        f_body.push_back(mk_assign(id, {}, std::move(f)));
        out.push_back(
            mk_if(std::move(cond), std::move(t_body), std::move(f_body)));
        return mk_var(std::move(id), e.unsized, e.data_only);
      }

      case Expr::EAnd:
      case Expr::EOr: {
        Expr lhs = desugar_real_expr(e.args[0], out);
        std::vector<Stmt> rhs_body;
        Expr rhs = desugar_real_expr(e.args[1], rhs_body);
        if (rhs_body.empty()) {
          return e.kind == Expr::EAnd ? mk_and(std::move(lhs), std::move(rhs))
                                      : mk_or(std::move(lhs), std::move(rhs));
        }
        // Preserve short-circuit evaluation when RHS needed prelude statements.
        std::string id = fresh("sc");
        const bool is_and = e.kind == Expr::EAnd;
        out.push_back(mk_decl_unsized(id, kIntScalar, e.data_only,
                                      mk_int(is_and ? 0 : 1)));
        rhs_body.push_back(mk_assign(id, {}, std::move(rhs)));
        Expr guard =
            is_and ? std::move(lhs) : mk_unary("PNot__", std::move(lhs), kIntScalar);
        out.push_back(mk_if(std::move(guard), std::move(rhs_body)));
        return mk_var(std::move(id), kIntScalar, e.data_only);
      }

      case Expr::FunApp:
        return desugar_real_call(e, out);

      default:
        return e;
    }
  }

  Expr desugar_real_call(const Expr& e, std::vector<Stmt>& out) {
    bool any_complex_arg = false;
    for (const Expr& a : e.args)
      if (is_complex_expr(a)) any_complex_arg = true;

    if (e.fn_lib == Expr::Lib::UserDefined) {
      Expr r = e;
      r.args = expand_udf_args(e.args, out);
      r.fn_overload = remapped_overload(e.name, e.fn_overload);
      return r;
    }

    if (!any_complex_arg) {
      Expr r = e;
      for (Expr& a : r.args) a = desugar_real_expr(a, out);
      return r;
    }

    const std::string& fn = e.name;
    // Projections
    if (fn == "get_real" && e.args.size() == 1)
      return desugar_complex_expr(e.args[0], out).re;
    if (fn == "get_imag" && e.args.size() == 1)
      return desugar_complex_expr(e.args[0], out).im;

    // Real-valued norms & argument
    if (fn == "abs" && e.args.size() == 1) {
      Pair z = desugar_complex_expr(e.args[0], out);
      return lift_unary_to_real(
          e.unsized, z, out, [](const Pair& s, std::vector<Stmt>&) {
            return mk_bin("hypot", s.re, s.im, kRealScalar);
          });
    }
    if (fn == "norm" && e.args.size() == 1) {
      Pair z = desugar_complex_expr(e.args[0], out);
      if (is_eigen_real_view(e.unsized)) {
        Pair p = bind_pair(z, out);
        return mk_bin("Plus__", mk_unary("square", p.re, e.unsized),
                      mk_unary("square", p.im, e.unsized), e.unsized);
      }
      return lift_unary_to_real(
          e.unsized, z, out, [this](const Pair& s, std::vector<Stmt>& body) {
            Pair p = bind_pair(s, body);
            return mk_bin("Plus__", mk_bin("Times__", p.re, p.re, kRealScalar),
                          mk_bin("Times__", p.im, p.im, kRealScalar),
                          kRealScalar);
          });
    }
    if (fn == "arg" && e.args.size() == 1) {
      Pair z = desugar_complex_expr(e.args[0], out);
      return lift_unary_to_real(
          e.unsized, z, out, [](const Pair& s, std::vector<Stmt>&) {
            return mk_bin("atan2", s.im, s.re, kRealScalar);
          });
    }

    // Equality / inequality
    if ((fn == "Equals__" || fn == "NEquals__") && e.args.size() == 2) {
      Pair a = desugar_complex_expr(e.args[0], out);
      Pair b = desugar_complex_expr(e.args[1], out);
      Expr c_re = mk_bin(fn.c_str(), std::move(a.re), std::move(b.re), kIntScalar);
      Expr c_im = mk_bin(fn.c_str(), std::move(a.im), std::move(b.im), kIntScalar);
      return fn == "Equals__" ? mk_and(std::move(c_re), std::move(c_im))
                              : mk_or(std::move(c_re), std::move(c_im));
    }

    // Shape queries on complex containers
    if ((fn == "rows" || fn == "cols" || fn == "size" || fn == "FnLength" ||
         fn == "num_elements" || fn == "dims") &&
        e.args.size() == 1) {
      Pair z = desugar_complex_expr(e.args[0], out);
      return mk_call(fn, {std::move(z.re)}, e.unsized, e.fn_lib);
    }

    throw CompileError("complex function '" + fn + "' is not supported yet");
  }

  // ---- Statement desugaring ------------------------------------------------

  // Emit interleaved FnWriteParam writes for a complex expression `p`.
  // In WriteArray: first-index-fastest (column-major matrices) to match CmdStan
  // CSV order. In TransformInits: outer-array row-major, inner-matrix
  // column-major to match CmdStan's deserializer order.
  void emit_complex_write_param(const Pair& p, UnsizedView real_view,
                                const std::optional<Transform>& write_transform,
                                bool transform_inits, std::vector<Stmt>& out) {
    if (real_view.depth == 0 && real_view.leaf == UnsizedLeaf::Real) {
      out.push_back(mk_write_param(p.re, write_transform));
      out.push_back(mk_write_param(p.im, write_transform));
      return;
    }
    std::vector<Expr> dims = expr_extents(p.re);
    const bool has_matrix = real_view.leaf == UnsizedLeaf::Matrix;
    const size_t array_dims = real_view.depth;
    // Build loop order over dimensions (outer loop first).
    std::vector<size_t> order;
    order.reserve(dims.size());
    if (transform_inits) {
      // Deserializer order: outer array dims 0..array_dims-1, then matrix col
      // before row (or vector dim).
      for (size_t d = 0; d < array_dims; ++d) order.push_back(d);
      if (has_matrix) {
        order.push_back(array_dims + 1);
        order.push_back(array_dims);
      } else if (array_dims < dims.size()) {
        order.push_back(array_dims);
      }
    } else {
      // CSV order: last dimension outermost, first dimension innermost.
      for (size_t d = dims.size(); d-- > 0;) order.push_back(d);
    }

    std::vector<Expr> idx(dims.size());
    auto build = [&](auto& self, size_t step, std::vector<Stmt>& body) -> void {
      if (step == order.size()) {
        body.push_back(
            mk_write_param(mk_indexed(p.re, idx, kRealScalar), write_transform));
        body.push_back(
            mk_write_param(mk_indexed(p.im, idx, kRealScalar), write_transform));
        return;
      }
      const size_t dim_i = order[step];
      std::string iv = fresh("w");
      idx[dim_i] = mk_idx_single(mk_var(iv, kIntScalar, true));
      std::vector<Stmt> inner;
      self(self, step + 1, inner);
      body.push_back(
          mk_for(std::move(iv), mk_int(1), dims[dim_i], std::move(inner)));
    };
    build(build, 0, out);
  }

  void desugar_sized_type_dims(SizedType& t, std::vector<Stmt>& out) {
    for (Expr& d : t.dims) d = desugar_real_expr(d, out);
  }

  void desugar_transform(std::optional<Transform>& tr, std::vector<Stmt>& out) {
    if (!tr) return;
    for (Expr& a : tr->args) a = desugar_real_expr(a, out);
  }

  void desugar_stmts(const std::vector<Stmt>& stmts, Section sec,
                     std::set<std::string>& complex_vars,
                     std::vector<Stmt>& out) {
    for (const Stmt& s : stmts) desugar_stmt(s, sec, complex_vars, out);
  }

  void desugar_stmt(const Stmt& s, Section sec,
                    std::set<std::string>& complex_vars,
                    std::vector<Stmt>& out) {
    switch (s.kind) {
      case Stmt::Decl: {
        if (is_complex_sized(s.decl_type)) {
          if (s.read_transform &&
              s.read_transform->kind != Transform::Identity)
            throw CompileError(
                "constrained complex parameters are not supported");
          SizedType rt = to_real_sized(s.decl_type);
          desugar_sized_type_dims(rt, out);
          std::vector<Expr> rdims = s.read_dims;
          for (Expr& d : rdims) d = desugar_real_expr(d, out);
          std::optional<Pair> init_pair;
          if (s.has_init && !s.read_transform &&
              s.init.kind != Expr::Unsupported)
            init_pair = desugar_complex_expr(s.init, out);

          Stmt d_re;
          d_re.kind = Stmt::Decl;
          d_re.decl_id = re_name(s.decl_id);
          d_re.decl_type = rt;
          d_re.decl_data_only = s.decl_data_only;
          d_re.read_transform = s.read_transform;
          d_re.read_dims = rdims;
          d_re.raw = s.raw;
          if (init_pair) {
            d_re.has_init = true;
            d_re.init = std::move(init_pair->re);
          }

          Stmt d_im;
          d_im.kind = Stmt::Decl;
          d_im.decl_id = im_name(s.decl_id);
          d_im.decl_type = std::move(rt);
          d_im.decl_data_only = s.decl_data_only;
          d_im.read_transform = s.read_transform;
          d_im.read_dims = std::move(rdims);
          d_im.raw = s.raw;
          if (init_pair) {
            d_im.has_init = true;
            d_im.init = std::move(init_pair->im);
          }

          complex_vars.insert(s.decl_id);
          out.push_back(std::move(d_re));
          out.push_back(std::move(d_im));
          return;
        }
        Stmt r = s;
        desugar_sized_type_dims(r.decl_type, out);
        desugar_transform(r.read_transform, out);
        for (Expr& d : r.read_dims) d = desugar_real_expr(d, out);
        if (r.has_init && !r.read_transform && r.init.kind != Expr::Unsupported)
          r.init = desugar_real_expr(r.init, out);
        out.push_back(std::move(r));
        return;
      }

      case Stmt::Assignment: {
        if (complex_vars.count(s.lhs) || is_complex_expr(s.rhs)) {
          Pair rhs = desugar_complex_expr(s.rhs, out);
          std::vector<Expr> idx;
          idx.reserve(s.lhs_idx.size());
          for (const Expr& i : s.lhs_idx)
            idx.push_back(bind_index(desugar_index(i, out), out));
          out.push_back(mk_assign(re_name(s.lhs), idx, std::move(rhs.re)));
          out.push_back(
              mk_assign(im_name(s.lhs), std::move(idx), std::move(rhs.im)));
          return;
        }
        Stmt r = s;
        for (Expr& i : r.lhs_idx) i = desugar_index(i, out);
        r.rhs = desugar_real_expr(r.rhs, out);
        out.push_back(std::move(r));
        return;
      }

      case Stmt::MultiAssign: {
        Stmt r = s;
        if (r.rhs.fn_lib == Expr::Lib::UserDefined) {
          r.rhs.args = expand_udf_args(s.rhs.args, out);
          r.rhs.fn_overload = remapped_overload(s.rhs.name, s.rhs.fn_overload);
        } else {
          for (const Expr& a : s.rhs.args)
            if (is_complex_expr(a))
              throw CompileError("complex library function '" + s.rhs.name +
                                 "' is not supported yet");
          for (Expr& a : r.rhs.args) a = desugar_real_expr(a, out);
        }
        std::vector<Expr> new_targets;
        for (const Expr& target : s.fn_args) {
          const Expr* base = &target;
          while (base->kind == Expr::Indexed && !base->args.empty())
            base = &base->args[0];
          const bool is_cx =
              (base->kind == Expr::Var && complex_vars.count(base->name)) ||
              is_complex_expr(target);
          if (!is_cx) {
            new_targets.push_back(desugar_real_expr(target, out));
          } else {
            Pair tp = desugar_complex_expr(target, out);
            new_targets.push_back(std::move(tp.re));
            new_targets.push_back(std::move(tp.im));
          }
        }
        r.fn_args = std::move(new_targets);
        out.push_back(std::move(r));
        return;
      }

      case Stmt::TargetPE: {
        Stmt r = s;
        r.target = desugar_real_expr(s.target, out);
        out.push_back(std::move(r));
        return;
      }

      case Stmt::Block:
      case Stmt::SList: {
        Stmt r = s;
        r.body.clear();
        std::set<std::string> scoped =
            s.kind == Stmt::Block ? complex_vars : std::set<std::string>{};
        std::set<std::string>& env = s.kind == Stmt::Block ? scoped : complex_vars;
        desugar_stmts(s.body, sec, env, r.body);
        out.push_back(std::move(r));
        return;
      }

      case Stmt::For: {
        Stmt r = s;
        r.lower = desugar_real_expr(s.lower, out);
        r.upper = desugar_real_expr(s.upper, out);
        r.body.clear();
        std::set<std::string> scoped = complex_vars;
        desugar_stmts(s.body, sec, scoped, r.body);
        out.push_back(std::move(r));
        return;
      }

      case Stmt::IfElse: {
        Stmt r = s;
        r.cond = desugar_real_expr(s.cond, out);
        r.body.clear();
        for (const Stmt& branch : s.body) {
          std::set<std::string> scoped = complex_vars;
          std::vector<Stmt> b_out;
          desugar_stmt(branch, sec, scoped, b_out);
          if (b_out.size() == 1) {
            r.body.push_back(std::move(b_out[0]));
          } else {
            Stmt blk;
            blk.kind = Stmt::Block;
            blk.body = std::move(b_out);
            r.body.push_back(std::move(blk));
          }
        }
        out.push_back(std::move(r));
        return;
      }

      case Stmt::While: {
        std::vector<Stmt> cond_prelude;
        Expr cond = desugar_real_expr(s.cond, cond_prelude);
        std::set<std::string> scoped = complex_vars;
        std::vector<Stmt> loop_body;
        desugar_stmts(s.body, sec, scoped, loop_body);
        if (cond_prelude.empty()) {
          Stmt r = s;
          r.cond = std::move(cond);
          r.body = std::move(loop_body);
          out.push_back(std::move(r));
          return;
        }
        // Rewrite `while (cond) body` as `while (1) { prelude; if (!cond) break; body; }`.
        Stmt brk;
        brk.kind = Stmt::Break;
        cond_prelude.push_back(
            mk_if(mk_unary("PNot__", std::move(cond), kIntScalar), {brk}));
        for (Stmt& bs : loop_body) cond_prelude.push_back(std::move(bs));
        Stmt blk;
        blk.kind = Stmt::Block;
        blk.body = std::move(cond_prelude);
        Stmt w;
        w.kind = Stmt::While;
        w.cond = mk_int(1);
        w.body.push_back(std::move(blk));
        out.push_back(std::move(w));
        return;
      }

      case Stmt::NRFunApp: {
        const std::string_view internal = internal_name(s);
        if (internal == "FnReadData" && s.fn_args.size() >= 3 &&
            s.fn_args[0].kind == Expr::Var &&
            (complex_vars.count(s.fn_args[0].name) ||
             is_complex_expr(s.fn_args[0]))) {
          const UnsizedView rv = to_real_view(s.fn_args[0].unsized);
          const bool data_only = s.fn_args[0].data_only;
          const std::string& vname = s.fn_args[0].name;
          for (bool imag : {false, true}) {
            Stmt rd = s;
            std::string leaf = imag ? im_name(vname) : re_name(vname);
            rd.fn_args[0] = mk_var(leaf, rv, data_only);
            rd.fn_args[2] = mk_str(leaf);
            out.push_back(std::move(rd));
          }
          return;
        }
        if (internal == "FnWriteParam" && s.fn_args.size() == 1 &&
            is_complex_expr(s.fn_args[0])) {
          if (s.write_transform &&
              s.write_transform->kind != Transform::Identity)
            throw CompileError(
                "constrained complex parameters are not supported");
          const UnsizedView rv = to_real_view(s.fn_args[0].unsized);
          Pair p = desugar_complex_expr(s.fn_args[0], out);
          emit_complex_write_param(p, rv, s.write_transform,
                                   sec == Section::TransformInits, out);
          return;
        }
        if (internal == "FnPrint" || internal == "FnReject" ||
            internal == "FnFatalError") {
          Stmt r = s;
          r.fn_args.clear();
          r.print_layout.clear();
          for (const Expr& a : s.fn_args) {
            if (is_complex_expr(a)) {
              Pair p = desugar_complex_expr(a, out);
              r.fn_args.push_back(std::move(p.re));
              r.fn_args.push_back(std::move(p.im));
            } else {
              r.fn_args.push_back(desugar_real_expr(a, out));
            }
          }
          out.push_back(std::move(r));
          return;
        }
        if (s.fn_lib == Expr::Lib::UserDefined) {
          Stmt r = s;
          r.fn_args = expand_udf_args(s.fn_args, out);
          r.fn_overload = remapped_overload(s.fn_name, s.fn_overload);
          out.push_back(std::move(r));
          return;
        }
        Stmt r = s;
        desugar_transform(r.check_transform, out);
        desugar_transform(r.write_transform, out);
        for (Expr& a : r.fn_args) {
          if (is_complex_expr(a))
            throw CompileError("complex statement call '" + s.fn_name +
                               "' is not supported yet");
          a = desugar_real_expr(a, out);
        }
        out.push_back(std::move(r));
        return;
      }

      case Stmt::Return: {
        Stmt r = s;
        std::vector<Expr> vals;
        if (s.has_init) {
          if (is_complex_expr(s.rhs)) {
            Pair p = desugar_complex_expr(s.rhs, out);
            vals.push_back(std::move(p.re));
            vals.push_back(std::move(p.im));
          } else {
            vals.push_back(desugar_real_expr(s.rhs, out));
          }
        } else {
          for (const Expr& a : s.fn_args) {
            if (is_complex_expr(a)) {
              Pair p = desugar_complex_expr(a, out);
              vals.push_back(std::move(p.re));
              vals.push_back(std::move(p.im));
            } else {
              vals.push_back(desugar_real_expr(a, out));
            }
          }
        }
        r.has_init = false;
        r.rhs = Expr{};
        r.fn_args.clear();
        if (vals.size() == 1) {
          r.has_init = true;
          r.rhs = std::move(vals[0]);
        } else {
          r.fn_args = std::move(vals);
        }
        out.push_back(std::move(r));
        return;
      }

      case Stmt::Break:
      case Stmt::Continue:
      case Stmt::Skip:
      case Stmt::Unsupported:
        out.push_back(s);
        return;
    }
  }

  // ---- UDF signature planning & rewriting ----------------------------------

  static std::string view_signature(const std::vector<UnsizedView>& views) {
    std::string out = "(";
    for (size_t i = 0; i < views.size(); ++i) {
      if (i) out += ',';
      switch (views[i].leaf) {
        case UnsizedLeaf::Int:
          out += "int";
          break;
        case UnsizedLeaf::Real:
          out += "real";
          break;
        case UnsizedLeaf::Vector:
          out += "vector";
          break;
        case UnsizedLeaf::RowVector:
          out += "row_vector";
          break;
        case UnsizedLeaf::Matrix:
          out += "matrix";
          break;
        default:
          out += "?";
          break;
      }
      for (uint8_t d = 0; d < views[i].depth; ++d) out += "[]";
    }
    return out + ")";
  }

  void plan_functions() {
    std::map<std::string, std::vector<size_t>> by_name;
    for (size_t idx = 0; idx < prog_.fun_defs.size(); ++idx)
      by_name[prog_.fun_defs[idx].name].push_back(idx);

    for (auto& [name, indices] : by_name) {
      const bool overloaded = indices.size() > 1;
      for (size_t idx : indices) {
        FunDef& f = prog_.fun_defs[idx];
        FunRewriteInfo info;
        info.orig_key = function_key(f);
        std::vector<UnsizedView> new_views;
        for (const UnsizedView& v : f.arg_views) {
          const bool cx = is_complex_view(v);
          info.arg_is_complex.push_back(cx);
          info.any_complex = info.any_complex || cx;
          if (cx) {
            UnsizedView rv = to_real_view(v);
            new_views.push_back(rv);
            new_views.push_back(rv);
          } else {
            new_views.push_back(v);
          }
        }
        for (const UnsizedView& v : f.results) {
          const bool cx = is_complex_view(v);
          info.res_is_complex.push_back(cx);
          info.any_complex = info.any_complex || cx;
        }
        info.new_overload = overloaded ? view_signature(new_views) : "";
        fun_info_[info.orig_key] = std::move(info);
      }
    }
  }

  void rewrite_functions() {
    for (FunDef& f : prog_.fun_defs) {
      const FunRewriteInfo& info = fun_info_.at(function_key(f));
      std::set<std::string> complex_vars;
      std::vector<std::string> new_names;
      std::vector<UnsizedView> new_views;
      std::vector<bool> new_data;
      for (size_t k = 0; k < f.arg_names.size(); ++k) {
        if (info.arg_is_complex[k]) {
          complex_vars.insert(f.arg_names[k]);
          UnsizedView rv = to_real_view(f.arg_views[k]);
          new_names.push_back(re_name(f.arg_names[k]));
          new_names.push_back(im_name(f.arg_names[k]));
          new_views.push_back(rv);
          new_views.push_back(rv);
          new_data.push_back(f.arg_data_only[k]);
          new_data.push_back(f.arg_data_only[k]);
        } else {
          new_names.push_back(f.arg_names[k]);
          new_views.push_back(f.arg_views[k]);
          new_data.push_back(f.arg_data_only[k]);
        }
      }
      std::vector<UnsizedView> new_results;
      for (size_t k = 0; k < f.results.size(); ++k) {
        if (info.res_is_complex[k]) {
          UnsizedView rv = to_real_view(f.results[k]);
          new_results.push_back(rv);
          new_results.push_back(rv);
        } else {
          new_results.push_back(f.results[k]);
        }
      }
      std::vector<Stmt> new_body;
      desugar_stmts(f.body, Section::Function, complex_vars, new_body);
      f.overload = info.new_overload;
      f.arg_names = std::move(new_names);
      f.arg_views = std::move(new_views);
      f.arg_data_only = std::move(new_data);
      f.results = std::move(new_results);
      f.body = std::move(new_body);
    }
  }

  // ---- Interface (`TupleInterface`) & top-level section rewriting ----------

  void register_complex_var(detail::TupleInterface& tuples,
                            const std::string& name, const SizedType& type,
                            const detail::TupleLeaf* existing_leaf) {
    SizedType rt = to_real_sized(type);
    const std::string r_var = re_name(name);
    const std::string i_var = im_name(name);
    if (tuples.leaves.count(r_var)) return;

    const std::string base = existing_leaf ? existing_leaf->base : name;
    const std::string src_key = existing_leaf ? existing_leaf->key : name;
    std::vector<detail::TupleSlot> base_path =
        existing_leaf ? existing_leaf->path : std::vector<detail::TupleSlot>{};

    detail::TupleLeaf re_leaf;
    re_leaf.variable = r_var;
    re_leaf.base = base;
    re_leaf.path = base_path;
    re_leaf.path.push_back({rt.dims.size(), 1, /*is_complex=*/true});
    re_leaf.type = rt;
    re_leaf.key = r_var;
    re_leaf.complex_source_key = src_key;
    re_leaf.is_complex = true;
    re_leaf.is_imag = false;

    detail::TupleLeaf im_leaf = re_leaf;
    im_leaf.variable = i_var;
    im_leaf.path.back().component = 2;
    im_leaf.key = i_var;
    im_leaf.is_imag = true;

    if (existing_leaf) {
      // Replace the single complex leaf inside an existing tuple's leaves_of.
      std::vector<std::string>& list = tuples.leaves_of[base];
      const auto it = std::find(list.begin(), list.end(), name);
      if (it != list.end()) {
        *it = r_var;
        list.insert(it + 1, i_var);
      }
      tuples.leaves.erase(name);
    } else {
      tuples.leaves_of[name] = {r_var, i_var};
    }
    tuples.leaves[r_var] = std::move(re_leaf);
    tuples.leaves[i_var] = std::move(im_leaf);
  }

  void rewrite_interface_and_sections() {
    auto tuples = prog_.tuples
                      ? std::make_shared<detail::TupleInterface>(*prog_.tuples)
                      : std::make_shared<detail::TupleInterface>();

    std::set<std::string> data_complex;
    std::vector<std::pair<std::string, SizedType>> new_inputs;
    for (const auto& [name, type] : prog_.input_vars) {
      if (is_complex_sized(type)) {
        data_complex.insert(name);
        const detail::TupleLeaf* existing = tuples->leaf(name);
        register_complex_var(*tuples, name, type, existing);
        SizedType rt = to_real_sized(type);
        new_inputs.emplace_back(re_name(name), rt);
        new_inputs.emplace_back(im_name(name), std::move(rt));
      } else {
        new_inputs.emplace_back(name, type);
      }
    }
    prog_.input_vars = std::move(new_inputs);

    // Register complex output variables (and complex leaves of tuple outputs).
    for (const OutputVar& out : prog_.output_vars) {
      if (is_complex_sized(out.type)) {
        register_complex_var(*tuples, out.name, out.type, nullptr);
      } else if (detail::is_tuple(out.type)) {
        const auto found = tuples->leaves_of.find(out.name);
        if (found != tuples->leaves_of.end()) {
          std::vector<std::string> snapshot = found->second;
          for (const std::string& leaf_name : snapshot) {
            const detail::TupleLeaf* lf = tuples->leaf(leaf_name);
            if (lf && is_complex_sized(lf->type))
              register_complex_var(*tuples, leaf_name, lf->type, lf);
          }
        }
      }
    }

    // Rewrite prepare_data (tracks transformed data complex variables too).
    std::set<std::string> prep_complex = data_complex;
    std::vector<Stmt> new_prep;
    desugar_stmts(prog_.prepare_data, Section::PrepareData, prep_complex,
                  new_prep);
    prog_.prepare_data = std::move(new_prep);

    // Rewrite log_prob.
    {
      std::set<std::string> env = prep_complex;
      std::vector<Stmt> new_lp;
      desugar_stmts(prog_.log_prob, Section::LogProb, env, new_lp);
      prog_.log_prob = std::move(new_lp);
    }

    // Rewrite generate_quantities, preserving section boundaries.
    {
      std::set<std::string> env = prep_complex;
      std::vector<Stmt> new_gq;
      const size_t tp0 = prog_.transformed_parameters_begin;
      const size_t gq0 = prog_.generated_quantities_begin;
      for (size_t i = 0; i < tp0 && i < prog_.generate_quantities.size(); ++i)
        desugar_stmt(prog_.generate_quantities[i], Section::WriteArray, env,
                     new_gq);
      const size_t new_tp0 = new_gq.size();
      for (size_t i = tp0; i < gq0 && i < prog_.generate_quantities.size(); ++i)
        desugar_stmt(prog_.generate_quantities[i], Section::WriteArray, env,
                     new_gq);
      const size_t new_gq0 = new_gq.size();
      for (size_t i = gq0; i < prog_.generate_quantities.size(); ++i)
        desugar_stmt(prog_.generate_quantities[i], Section::WriteArray, env,
                     new_gq);
      prog_.generate_quantities = std::move(new_gq);
      prog_.transformed_parameters_begin = new_tp0;
      prog_.generated_quantities_begin = new_gq0;
    }

    // Rewrite transform_inits.
    {
      std::set<std::string> env = prep_complex;
      std::vector<Stmt> new_ti;
      desugar_stmts(prog_.transform_inits, Section::TransformInits, env,
                    new_ti);
      prog_.transform_inits = std::move(new_ti);
    }

    if (!tuples->leaves.empty()) {
      prog_.tuples = std::move(tuples);
      detail::record_tuple_reads(prog_);
    }
    detail::finish_multi_assigns(prog_);
  }

  Program& prog_;
  std::map<std::string, FunRewriteInfo> fun_info_;
  uint64_t next_id_ = 0;
};

}  // namespace desugar_complex_detail

void desugar_complex(Program& program) {
  if (!desugar_complex_detail::program_uses_complex(program)) return;
  desugar_complex_detail::Desugarer(program).run();
}

}  // namespace mir
}  // namespace stanli
