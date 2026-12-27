#include "mir_desugar_complex.hpp"

#include "mir_reader_internal.hpp"
#include "mir_tuples.hpp"

#include <stanli/compile.hpp>

#include <algorithm>
#include <cstdint>
#include <limits>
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
constexpr double kLog2 = 0.693147180559945309417232121458176568;
constexpr double kLog10 = 2.30258509299404568401799145468436421;
constexpr UnsizedView kReal{0, UnsizedLeaf::Real};
constexpr UnsizedView kInt{0, UnsizedLeaf::Int};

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

UnsizedView to_real_view(UnsizedView v) {
  return {v.depth, to_real_leaf(v.leaf)};
}

const char* real_base_name(UnsizedLeaf leaf) {
  switch (to_real_leaf(leaf)) {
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
}

std::string to_real_base(const std::string& b) {
  if (b == "SComplex") return "SReal";
  if (b == "SComplexVector") return "SVector";
  if (b == "SComplexRowVector") return "SRowVector";
  if (b == "SComplexMatrix") return "SMatrix";
  return b;
}

SizedType to_real_sized(SizedType t) {
  if (t.base == "SArray")
    t.elem_base = to_real_base(t.elem_base);
  else if (!t.base.empty())
    t.base = to_real_base(t.base);
  t.unsized = to_real_view(t.unsized);
  return t;
}

SizedType sized_type_for(UnsizedView rv, std::vector<Expr> dims) {
  SizedType t;
  const char* leaf = real_base_name(rv.leaf);
  t.base = rv.depth == 0 ? leaf : "SArray";
  if (rv.depth > 0) t.elem_base = leaf;
  t.dims = std::move(dims);
  return t;
}

bool is_complex_sized(const SizedType& t) {
  return is_complex(t) || (t.base.empty() && is_complex_view(t.unsized));
}

bool is_complex_expr(const Expr& e) { return is_complex_view(e.unsized); }

bool is_eigen_real_view(const UnsizedView& v) {
  return v.depth == 0 &&
         (v.leaf == UnsizedLeaf::Vector || v.leaf == UnsizedLeaf::RowVector ||
          v.leaf == UnsizedLeaf::Matrix);
}

bool is_scalar_real(const UnsizedView& v) {
  return v.depth == 0 && v.leaf == UnsizedLeaf::Real;
}

bool is_scalar_num(const Expr& e) {
  return e.unsized.depth == 0 && (e.unsized.leaf == UnsizedLeaf::Real ||
                                  e.unsized.leaf == UnsizedLeaf::Int);
}

bool is_cheap_leaf(const Expr& e) {
  return e.kind == Expr::Var || e.kind == Expr::LitReal ||
         e.kind == Expr::LitInt;
}

bool expr_mentions(const Expr& e, const std::string& name) {
  if (e.kind == Expr::Var && e.name == name) return true;
  return std::any_of(e.args.begin(), e.args.end(),
                     [&](const Expr& a) { return expr_mentions(a, name); });
}

bool expr_uses_complex(const Expr& e) {
  if (is_complex_expr(e)) return true;
  if (e.kind == Expr::Var && e.fn_type &&
      std::any_of(e.fn_type->args.begin(), e.fn_type->args.end(),
                  is_complex_view))
    return true;
  if (e.kind == Expr::FunApp && e.fn_lib == Expr::Lib::StanLib &&
      e.name == "to_complex")
    return true;
  return std::any_of(e.args.begin(), e.args.end(), expr_uses_complex);
}

bool stmt_uses_complex(const Stmt& s) {
  if (s.kind == Stmt::Decl && is_complex_sized(s.decl_type)) return true;
  bool found = false;
  for_each_expr(s,
                [&](const Expr& e) { found = found || expr_uses_complex(e); });
  return found || std::any_of(s.body.begin(), s.body.end(), stmt_uses_complex);
}

bool program_uses_complex(const Program& p, bool check_outputs = true) {
  for (const auto& [name, t] : p.input_vars)
    if (is_complex_sized(t)) return true;
  if (check_outputs)
    for (const OutputVar& o : p.output_vars)
      if (is_complex_sized(o.type)) return true;
  for (const FunDef& f : p.fun_defs) {
    if (std::any_of(f.arg_views.begin(), f.arg_views.end(), is_complex_view) ||
        std::any_of(f.results.begin(), f.results.end(), is_complex_view) ||
        std::any_of(f.body.begin(), f.body.end(), stmt_uses_complex))
      return true;
  }
  for (const auto* body : {&p.prepare_data, &p.log_prob, &p.generate_quantities,
                           &p.transform_inits})
    if (std::any_of(body->begin(), body->end(), stmt_uses_complex)) return true;
  return false;
}

// ---- Compact Real MIR builders & scalar-expression DSL -------------------

Expr mk_real(double v) {
  Expr e;
  e.kind = Expr::LitReal;
  e.lit = v;
  e.data_only = true;
  e.unsized = kReal;
  return e;
}

Expr mk_int(long v) {
  Expr e;
  e.kind = Expr::LitInt;
  e.lit_i = v;
  e.lit = static_cast<double>(v);
  e.data_only = true;
  e.unsized = kInt;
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

Expr mk_call(std::string name, std::vector<Expr> args, UnsizedView view,
             Expr::Lib lib = Expr::Lib::StanLib) {
  Expr e;
  e.kind = Expr::FunApp;
  e.fn_lib = lib;
  e.name = std::move(name);
  e.unsized = view;
  e.data_only = (view.leaf == UnsizedLeaf::Int) ||
                std::all_of(args.begin(), args.end(),
                            [](const Expr& a) { return a.data_only; });
  e.args = std::move(args);
  return e;
}

Expr mk_unary(const char* fn, Expr a, UnsizedView v) {
  return mk_call(fn, {std::move(a)}, v);
}

Expr mk_bin(const char* fn, Expr a, Expr b, UnsizedView v) {
  return mk_call(fn, {std::move(a), std::move(b)}, v);
}

Expr mk_idx_single(Expr i) {
  Expr idx;
  idx.kind = Expr::IndexSingle;
  idx.data_only = i.data_only;
  idx.args.push_back(std::move(i));
  return idx;
}

Expr mk_indexed(Expr base, std::vector<Expr> indices, UnsizedView v) {
  Expr e;
  e.kind = Expr::Indexed;
  e.data_only = base.data_only;
  e.unsized = v;
  e.args.reserve(1 + indices.size());
  e.args.push_back(std::move(base));
  for (Expr& idx : indices) e.args.push_back(std::move(idx));
  return e;
}

Expr mk_ternary(Expr cond, Expr t, Expr f, UnsizedView v) {
  Expr e;
  e.kind = Expr::TernaryIf;
  e.data_only = cond.data_only && t.data_only && f.data_only;
  e.unsized = v;
  e.args = {std::move(cond), std::move(t), std::move(f)};
  return e;
}

Expr mk_logic(Expr::Kind kind, Expr a, Expr b) {
  Expr e;
  e.kind = kind;
  e.data_only = a.data_only && b.data_only;
  e.unsized = kInt;
  e.args = {std::move(a), std::move(b)};
  return e;
}

// Local real-scalar expression DSL so every complex math formula reads as math.
struct R {
  Expr e;
  R(Expr x) : e(std::move(x)) {}       // NOLINT(google-explicit-constructor)
  R(double v) : e(mk_real(v)) {}       // NOLINT(google-explicit-constructor)
  operator Expr() const { return e; }  // NOLINT(google-explicit-constructor)
};

R operator+(const R& a, const R& b) {
  return mk_bin("Plus__", a.e, b.e, kReal);
}
R operator-(const R& a, const R& b) {
  return mk_bin("Minus__", a.e, b.e, kReal);
}
R operator*(const R& a, const R& b) {
  return mk_bin("Times__", a.e, b.e, kReal);
}
R operator/(const R& a, const R& b) {
  return mk_bin("Divide__", a.e, b.e, kReal);
}
R operator-(const R& a) { return mk_unary("PMinus__", a.e, kReal); }
Expr r_lt(const R& a, const R& b) { return mk_bin("Less__", a.e, b.e, kInt); }
Expr r_gt(const R& a, const R& b) {
  return mk_bin("Greater__", a.e, b.e, kInt);
}
Expr r_ge(const R& a, const R& b) { return mk_bin("Geq__", a.e, b.e, kInt); }
Expr r_eq(const R& a, const R& b) { return mk_bin("Equals__", a.e, b.e, kInt); }
R r_fn(const char* fn, const R& a) { return mk_unary(fn, a.e, kReal); }
R r_fn2(const char* fn, const R& a, const R& b) {
  return mk_bin(fn, a.e, b.e, kReal);
}
R r_sel(Expr c, const R& t, const R& f) {
  return mk_ternary(std::move(c), t.e, f.e, kReal);
}
// Exact IEEE-754 signbit in pure real MIR (distinguishes -0.0 from +0.0).
Expr r_signbit(const R& x) { return r_lt(r_fn2("atan2", x, -1.0), 0.0); }

Stmt mk_decl(std::string id, SizedType type, bool data_only,
             std::optional<Expr> init = std::nullopt) {
  Stmt s;
  s.kind = Stmt::Decl;
  s.decl_id = std::move(id);
  s.decl_type = std::move(type);
  s.decl_data_only = data_only;
  if (init) {
    s.has_init = true;
    s.init = std::move(*init);
  }
  return s;
}

Stmt mk_decl_u(std::string id, UnsizedView v, bool data_only,
               std::optional<Expr> init = std::nullopt) {
  return mk_decl(std::move(id), detail::unsized_declaration(v, ""), data_only,
                 std::move(init));
}

Stmt mk_assign(std::string lhs, std::vector<Expr> idx, Expr rhs) {
  Stmt s;
  s.kind = Stmt::Assignment;
  s.lhs = std::move(lhs);
  s.lhs_idx = std::move(idx);
  s.rhs = std::move(rhs);
  return s;
}

Stmt mk_block(std::vector<Stmt> body) {
  Stmt b;
  b.kind = Stmt::Block;
  b.body = std::move(body);
  return b;
}

Stmt mk_for(std::string var, Expr lo, Expr hi, std::vector<Stmt> body) {
  Stmt f;
  f.kind = Stmt::For;
  f.loopvar = std::move(var);
  f.lower = std::move(lo);
  f.upper = std::move(hi);
  f.body.push_back(mk_block(std::move(body)));
  return f;
}

Stmt mk_if(Expr cond, std::vector<Stmt> then_b, std::vector<Stmt> else_b = {}) {
  Stmt s;
  s.kind = Stmt::IfElse;
  s.cond = std::move(cond);
  s.body.push_back(mk_block(std::move(then_b)));
  if (!else_b.empty()) s.body.push_back(mk_block(std::move(else_b)));
  return s;
}

Stmt mk_write_param(Expr value, std::optional<Transform> tr = {}) {
  Stmt s;
  s.kind = Stmt::NRFunApp;
  s.fn_lib = Expr::Lib::Internal;
  s.fn_name = "FnWriteParam";
  s.write_transform = std::move(tr);
  s.fn_args.push_back(std::move(value));
  return s;
}

std::vector<Expr> expr_extents(const Expr& x) {
  if (x.unsized.depth == 0) {
    if (x.unsized.leaf == UnsizedLeaf::Vector)
      return {mk_unary("rows", x, kInt)};
    if (x.unsized.leaf == UnsizedLeaf::RowVector)
      return {mk_unary("cols", x, kInt)};
    if (x.unsized.leaf == UnsizedLeaf::Matrix)
      return {mk_unary("rows", x, kInt), mk_unary("cols", x, kInt)};
    return {};
  }
  const size_t leaf_rank = x.unsized.leaf == UnsizedLeaf::Matrix ? 2u
                           : (x.unsized.leaf == UnsizedLeaf::Vector ||
                              x.unsized.leaf == UnsizedLeaf::RowVector)
                               ? 1u
                               : 0u;
  Expr d = mk_unary("dims", x, UnsizedView{1, UnsizedLeaf::Int});
  std::vector<Expr> dims;
  for (size_t k = 0; k < static_cast<size_t>(x.unsized.depth) + leaf_rank; ++k)
    dims.push_back(
        mk_indexed(d, {mk_idx_single(mk_int(static_cast<long>(k + 1)))}, kInt));
  return dims;
}

Expr broadcast_scalar(const Expr& s, UnsizedView target_view,
                      const Expr& donor) {
  if (is_scalar_real(target_view)) return s;
  std::vector<Expr> dims = expr_extents(donor);
  const size_t ad = target_view.depth;
  Expr val = s;
  if (target_view.leaf == UnsizedLeaf::Vector)
    val = mk_call("rep_vector", {val, dims[ad]}, {0, UnsizedLeaf::Vector});
  else if (target_view.leaf == UnsizedLeaf::RowVector)
    val =
        mk_call("rep_row_vector", {val, dims[ad]}, {0, UnsizedLeaf::RowVector});
  else if (target_view.leaf == UnsizedLeaf::Matrix)
    val = mk_call("rep_matrix", {val, dims[ad], dims[ad + 1]},
                  {0, UnsizedLeaf::Matrix});
  if (ad == 0) return val;
  std::vector<Expr> args = {std::move(val)};
  args.insert(args.end(), dims.begin(),
              dims.begin() + static_cast<ptrdiff_t>(ad));
  return mk_call("rep_array", std::move(args), target_view);
}

bool is_componentwise_complex_fn(std::string_view name) {
  static constexpr std::string_view kFns[] = {
      "Transpose__",  "rep_vector",     "rep_row_vector",
      "rep_matrix",   "rep_array",      "diag_matrix",
      "diagonal",     "append_row",     "append_col",
      "append_array", "head",           "tail",
      "segment",      "reverse",        "row",
      "col",          "sub_row",        "sub_col",
      "block",        "to_vector",      "to_row_vector",
      "to_matrix",    "to_array_1d",    "to_array_2d",
      "sum",          "cumulative_sum", "mean",
      "trace",
  };
  return std::find(std::begin(kFns), std::end(kFns), name) != std::end(kFns);
}

struct Pair {
  Expr re;
  Expr im;
};

struct FunRewriteInfo {
  std::string new_overload;
  std::vector<bool> arg_is_complex;
  std::vector<bool> res_is_complex;
};

enum class Section {
  PrepareData,
  LogProb,
  WriteArray,
  TransformInits,
  Function
};

class Desugarer {
 public:
  explicit Desugarer(Program& prog) : prog_(prog) {}

  void run() {
    plan_functions();
    rewrite_functions();
    rewrite_interface_and_sections();
  }

 private:
  std::string fresh(const char* p) {
    return std::string("cx.") + p + std::to_string(next_id_++);
  }

  Expr force_bind(const Expr& e, std::vector<Stmt>& out) {
    if (e.unsized.depth == 0 && e.unsized.leaf == UnsizedLeaf::Unknown)
      throw CompileError("complex desugaring met an untyped expression");
    std::string id = fresh("t");
    out.push_back(mk_decl_u(id, e.unsized, e.data_only, e));
    return mk_var(std::move(id), e.unsized, e.data_only);
  }

  Expr bind_temp(const Expr& e, std::vector<Stmt>& out) {
    return is_cheap_leaf(e) ? e : force_bind(e, out);
  }

  Pair bind_pair(const Pair& p, std::vector<Stmt>& out) {
    return {bind_temp(p.re, out), bind_temp(p.im, out)};
  }

  Pair alloc_pair(const char* tag, UnsizedView rv, bool data_only,
                  std::vector<Stmt>& out,
                  std::optional<Pair> init = std::nullopt) {
    std::string r = fresh(tag), i = fresh(tag);
    out.push_back(mk_decl_u(
        r, rv, data_only,
        init ? std::optional<Expr>(std::move(init->re)) : std::nullopt));
    out.push_back(mk_decl_u(
        i, rv, data_only,
        init ? std::optional<Expr>(std::move(init->im)) : std::nullopt));
    return {mk_var(std::move(r), rv, data_only),
            mk_var(std::move(i), rv, data_only)};
  }

  void assign_pair(const Pair& dst, Pair val, std::vector<Stmt>& out,
                   std::vector<Expr> idx = {}) {
    out.push_back(mk_assign(dst.re.name, idx, std::move(val.re)));
    out.push_back(mk_assign(dst.im.name, std::move(idx), std::move(val.im)));
  }

  // Promote scalar int or int array to real (P1-4).
  Expr promote_to_real(const Expr& e, std::vector<Stmt>& out) {
    if (e.unsized.leaf != UnsizedLeaf::Int) return e;
    if (e.unsized.depth == 0)
      return e.kind == Expr::LitInt ? mk_real(static_cast<double>(e.lit_i))
                                    : Expr(R(e) + 0.0);
    Expr eb = bind_temp(e, out);
    return emit_elementwise_real(
        {eb.unsized.depth, UnsizedLeaf::Real}, eb, out,
        [&](const std::vector<Expr>& idx, std::vector<Stmt>&) {
          return Expr(R(mk_indexed(eb, idx, kInt)) + 0.0);
        });
  }

  Expr zero_like(const Expr& donor) {
    UnsizedView rv = to_real_view(donor.unsized);
    if (rv.leaf == UnsizedLeaf::Int) rv.leaf = UnsizedLeaf::Real;
    return broadcast_scalar(mk_real(0.0), rv, donor);
  }

  // ---- Generic elementwise loop helpers ------------------------------------

  template <typename LeafFn>
  void emit_index_loops(const std::vector<Expr>& dims, size_t d,
                        std::vector<Expr>& idx, std::vector<Stmt>& out,
                        LeafFn&& leaf) {
    if (d == dims.size()) {
      leaf(idx, out);
      return;
    }
    std::string iv = fresh("i");
    idx.push_back(mk_idx_single(mk_var(iv, kInt, true)));
    std::vector<Stmt> body;
    emit_index_loops(dims, d + 1, idx, body, leaf);
    idx.pop_back();
    out.push_back(mk_for(std::move(iv), mk_int(1), dims[d], std::move(body)));
  }

  Expr elem_at(const Expr& x, const std::vector<Expr>& idx) {
    return is_scalar_num(x) ? x : mk_indexed(x, idx, kReal);
  }

  template <typename LeafFn>
  Expr emit_elementwise_real(UnsizedView rv, const Expr& donor,
                             std::vector<Stmt>& out, LeafFn&& fn) {
    std::vector<Expr> dims = expr_extents(donor);
    std::string id = fresh("rr");
    out.push_back(mk_decl(id, sized_type_for(rv, dims), donor.data_only));
    std::vector<Expr> idx;
    emit_index_loops(
        dims, 0, idx, out,
        [&](const std::vector<Expr>& cur, std::vector<Stmt>& body) {
          body.push_back(mk_assign(id, cur, fn(cur, body)));
        });
    return mk_var(std::move(id), rv, donor.data_only);
  }

  template <typename LeafFn>
  Pair emit_elementwise_pair(UnsizedView rv, const Expr& donor, bool data_only,
                             std::vector<Stmt>& out, LeafFn&& fn) {
    std::vector<Expr> dims = expr_extents(donor);
    SizedType st = sized_type_for(rv, dims);
    std::string r_id = fresh("cr"), i_id = fresh("ci");
    out.push_back(mk_decl(r_id, st, data_only));
    out.push_back(mk_decl(i_id, std::move(st), data_only));
    Pair dst{mk_var(std::move(r_id), rv, data_only),
             mk_var(std::move(i_id), rv, data_only)};
    std::vector<Expr> idx;
    emit_index_loops(
        dims, 0, idx, out,
        [&](const std::vector<Expr>& cur, std::vector<Stmt>& body) {
          assign_pair(dst, fn(cur, body), body, cur);
        });
    return dst;
  }

  template <typename ScalarFn>
  Pair lift_binary_pair(const Pair& a, const Pair& b, UnsizedView rv,
                        std::vector<Stmt>& out, ScalarFn&& fn) {
    if (is_scalar_real(rv)) return fn(a, b, out);
    Pair ab = bind_pair(a, out), bb = bind_pair(b, out);
    const Expr& donor = !is_scalar_num(ab.re) ? ab.re : bb.re;
    const bool data = ab.re.data_only && ab.im.data_only && bb.re.data_only &&
                      bb.im.data_only;
    return emit_elementwise_pair(
        rv, donor, data, out,
        [&](const std::vector<Expr>& idx, std::vector<Stmt>& body) {
          return fn({elem_at(ab.re, idx), elem_at(ab.im, idx)},
                    {elem_at(bb.re, idx), elem_at(bb.im, idx)}, body);
        });
  }

  // ---- Bilinear & Hermitian product helper ---------------------------------

  Pair complex_bilinear(const char* op, const Pair& a_in, const Pair& b_in,
                        UnsizedView rv, bool conjugate_lhs,
                        std::vector<Stmt>& out) {
    Pair a = bind_pair(a_in, out), b = bind_pair(b_in, out);
    return {mk_bin(conjugate_lhs ? "Plus__" : "Minus__",
                   mk_call(op, {a.re, b.re}, rv), mk_call(op, {a.im, b.im}, rv),
                   rv),
            mk_bin(conjugate_lhs ? "Minus__" : "Plus__",
                   mk_call(op, {a.re, b.im}, rv), mk_call(op, {a.im, b.re}, rv),
                   rv)};
  }

  // ---- Scalar complex math formulas (verified to ~1e-15 vs std::complex) ---

  // Scaled Smith's formula: power-of-two scaling avoids overflow/underflow
  // (e.g. (1e308+1e308i)/(1e308+1e308i)) with zero rounding error and exact AD.
  Pair scalar_div(const Pair& num, const Pair& den, std::vector<Stmt>& out) {
    Pair n = bind_pair(num, out), d = bind_pair(den, out);
    auto scale_for = [&](const Pair& p) -> R {
      R m = bind_temp(r_fn2("fmax", r_fn("abs", p.re), r_fn("abs", p.im)), out);
      return bind_temp(
          r_sel(r_gt(m, 1e300), 0.25,
                r_sel(mk_logic(Expr::EAnd, r_gt(m, 0.0), r_lt(m, 1e-250)),
                      0x1p+100, 1.0)),
          out);
    };
    R sn = scale_for(n), sd = scale_for(d);
    R nr = bind_temp(R(n.re) * sn, out), ni = bind_temp(R(n.im) * sn, out);
    R dr = bind_temp(R(d.re) * sd, out), di = bind_temp(R(d.im) * sd, out);
    R unscale = bind_temp(sd / sn, out);
    Pair res = alloc_pair(
        "d", kReal,
        n.re.data_only && n.im.data_only && d.re.data_only && d.im.data_only,
        out);
    auto smith = [&](const R& big, const R& small, bool c_dom) {
      std::vector<Stmt> b;
      R r = bind_temp(small / big, b);
      R den_v = bind_temp(big + small * r, b);
      assign_pair(res,
                  {((c_dom ? (nr + ni * r) : (nr * r + ni)) / den_v) * unscale,
                   ((c_dom ? (ni - nr * r) : (ni * r - nr)) / den_v) * unscale},
                  b);
      return b;
    };
    out.push_back(mk_if(r_ge(r_fn("abs", dr), r_fn("abs", di)),
                        smith(dr, di, true), smith(di, dr, false)));
    return res;
  }

  // Overflow/underflow-safe complex log: log(hi) + 0.5 * log1p((lo/hi)^2).
  Pair scalar_log(const Pair& z, std::vector<Stmt>& out) {
    Pair p = bind_pair(z, out);
    R ax = bind_temp(r_fn("abs", p.re), out);
    R ay = bind_temp(r_fn("abs", p.im), out);
    const bool data = p.re.data_only && p.im.data_only;
    std::string lr = fresh("lr");
    out.push_back(mk_decl_u(lr, kReal, data));
    auto log_branch = [&](const R& hi, const R& lo) {
      std::vector<Stmt> b;
      std::vector<Stmt> b_z = {mk_assign(lr, {}, r_fn("log", hi))};
      std::vector<Stmt> b_nz;
      R q = bind_temp(lo / hi, b_nz);
      b_nz.push_back(
          mk_assign(lr, {}, r_fn("log", hi) + 0.5 * r_fn("log1p", q * q)));
      b.push_back(mk_if(r_eq(hi, 0.0), std::move(b_z), std::move(b_nz)));
      return b;
    };
    out.push_back(mk_if(r_ge(ax, ay), log_branch(ax, ay), log_branch(ay, ax)));
    return {mk_var(std::move(lr), kReal, data), r_fn2("atan2", p.im, p.re)};
  }

  // Overflow/underflow-safe complex sqrt with signed-zero branch preservation.
  Pair scalar_sqrt_branch(const Pair& z, Expr neg_branch,
                          std::vector<Stmt>& out) {
    Pair p = bind_pair(z, out);
    R m = bind_temp(r_fn2("fmax", r_fn("abs", p.re), r_fn("abs", p.im)), out);
    Expr big = bind_temp(r_gt(m, 1e300), out);
    Expr tiny =
        bind_temp(mk_logic(Expr::EAnd, r_gt(m, 0.0), r_lt(m, 1e-250)), out);
    R s = bind_temp(r_sel(big, 0.25, r_sel(tiny, 0x1p+100, 1.0)), out);
    R inv_sqrt_s = bind_temp(r_sel(big, 2.0, r_sel(tiny, 0x1p-50, 1.0)), out);
    R x = bind_temp(R(p.re) * s, out), y = bind_temp(R(p.im) * s, out);
    R r = bind_temp(r_fn2("hypot", x, y), out);
    Pair res = alloc_pair("s", kReal, p.re.data_only && p.im.data_only, out);
    std::vector<Stmt> b_pos, b_neg;
    R u = bind_temp(r_fn("sqrt", 0.5 * r + 0.5 * x), b_pos);
    assign_pair(
        res,
        {u * inv_sqrt_s, r_sel(r_eq(u, 0.0), p.im, (0.5 * y / u) * inv_sqrt_s)},
        b_pos);
    R va = bind_temp(r_fn("sqrt", 0.5 * r - 0.5 * x), b_neg);
    R v = bind_temp(r_sel(std::move(neg_branch), -va, va), b_neg);
    assign_pair(
        res,
        {r_sel(r_eq(va, 0.0), 0.0, (0.5 * y / v) * inv_sqrt_s), v * inv_sqrt_s},
        b_neg);
    out.push_back(mk_if(r_ge(x, 0.0), std::move(b_pos), std::move(b_neg)));
    return res;
  }

  Pair scalar_pow(const Pair& base, const Pair& expo, std::vector<Stmt>& out) {
    Pair a = bind_pair(base, out), b = bind_pair(expo, out);
    Pair res = alloc_pair(
        "p", kReal,
        a.re.data_only && a.im.data_only && b.re.data_only && b.im.data_only,
        out);
    Expr a_zero = mk_logic(Expr::EAnd, r_eq(a.re, 0.0), r_eq(a.im, 0.0));
    Expr b_zero = mk_logic(Expr::EAnd, r_eq(b.re, 0.0), r_eq(b.im, 0.0));
    Expr b_one = mk_logic(Expr::EAnd, r_eq(b.re, 1.0), r_eq(b.im, 0.0));
    // Only 0^0=(1,0), 0^1=a (preserves d/da=1), and 0^(pos real != 1)=(0,0)
    // short-circuit; negative/complex exponents fall through to exp(b*log(a)).
    Expr b_pos_real = mk_logic(Expr::EAnd, r_gt(b.re, 0.0), r_eq(b.im, 0.0));
    Expr special =
        mk_logic(Expr::EAnd, a_zero, mk_logic(Expr::EOr, b_zero, b_pos_real));
    std::vector<Stmt> b_z, b_one_arm, b_other_z, b_nz;
    assign_pair(res, a, b_one_arm);
    assign_pair(res, {r_sel(b_zero, 1.0, 0.0), mk_real(0.0)}, b_other_z);
    b_z.push_back(
        mk_if(std::move(b_one), std::move(b_one_arm), std::move(b_other_z)));
    assign_pair(res,
                *unary_math("exp", kReal,
                            complex_bilinear("Times__", b, scalar_log(a, b_nz),
                                             kReal, false, b_nz),
                            b_nz),
                b_nz);
    out.push_back(mk_if(std::move(special), std::move(b_z), std::move(b_nz)));
    return res;
  }

  Pair scalar_asinh(const Pair& z, std::vector<Stmt>& out) {
    Pair p = bind_pair(z, out);
    Expr flip = bind_temp(r_signbit(p.re), out);
    R ax = bind_temp(r_sel(flip, -R(p.re), p.re), out);
    R ay = bind_temp(r_sel(flip, -R(p.im), p.im), out);
    R m = bind_temp(r_fn2("fmax", ax, r_fn("abs", ay)), out);
    Pair w = alloc_pair("as", kReal, p.re.data_only && p.im.data_only, out);
    std::vector<Stmt> b_big, b_small, b_tiny, b_mid;
    // For |z| > 1e150, sqrt(z^2 + 1) == z to full 53-bit precision:
    // asinh(z) = log(z) + log(2) without overflowing z^2 or 2*z.
    Pair lg = scalar_log({ax, ay}, b_big);
    assign_pair(w, {R(lg.re) + kLog2, lg.im}, b_big);
    assign_pair(w, {ax, ay}, b_tiny);
    Pair s = scalar_sqrt_branch({ax * ax - ay * ay + 1.0, 2.0 * ax * ay},
                                r_signbit(ay), b_mid);
    assign_pair(w, scalar_log({ax + R(s.re), ay + R(s.im)}, b_mid), b_mid);
    b_small.push_back(
        mk_if(r_lt(m, 1e-10), std::move(b_tiny), std::move(b_mid)));
    out.push_back(mk_if(r_gt(m, 1e150), std::move(b_big), std::move(b_small)));
    return {r_sel(flip, -R(w.re), w.re), r_sel(flip, -R(w.im), w.im)};
  }

  // asin(z) = i * asinh(-i * z): matches C99 Annex G across all 4 quadrants.
  Pair scalar_asin(const Pair& z, std::vector<Stmt>& out) {
    Pair p = bind_pair(z, out);
    Pair w = scalar_asinh({p.im, -R(p.re)}, out);
    return {-R(w.im), w.re};
  }

  Pair scalar_atanh(const Pair& z, std::vector<Stmt>& out) {
    Pair p = bind_pair(z, out);
    R m = bind_temp(r_fn2("fmax", r_fn("abs", p.re), r_fn("abs", p.im)), out);
    Pair res = alloc_pair("at", kReal, p.re.data_only && p.im.data_only, out);
    std::vector<Stmt> b_tiny, b_reg;
    assign_pair(res, p, b_tiny);
    Pair a = scalar_log({1.0 + R(p.re), p.im}, b_reg);
    Pair b = scalar_log({1.0 - R(p.re), -R(p.im)}, b_reg);
    assign_pair(res, {0.5 * (R(a.re) - R(b.re)), 0.5 * (R(a.im) - R(b.im))},
                b_reg);
    out.push_back(mk_if(r_lt(m, 1e-10), std::move(b_tiny), std::move(b_reg)));
    return res;
  }

  // Parameterized unary math: handles scalar AND Eigen containers natively for
  // conj/PMinus__/exp/sin/cos/sinh/cosh, and scalar formulas for all 19 ops.
  std::optional<Pair> unary_math(std::string_view fn, UnsizedView rv,
                                 const Pair& z, std::vector<Stmt>& out) {
    const bool vec_ok = is_scalar_real(rv) || is_eigen_real_view(rv);
    const char* mul = is_eigen_real_view(rv) ? "EltTimes__" : "Times__";
    if (vec_ok) {
      if (fn == "conj") return Pair{z.re, mk_unary("PMinus__", z.im, rv)};
      if (fn == "PMinus__")
        return Pair{mk_unary("PMinus__", z.re, rv),
                    mk_unary("PMinus__", z.im, rv)};
      if (fn == "exp") {
        Pair p = bind_pair(z, out);
        Expr r = bind_temp(mk_unary("exp", p.re, rv), out);
        return Pair{mk_bin(mul, r, mk_unary("cos", p.im, rv), rv),
                    mk_bin(mul, r, mk_unary("sin", p.im, rv), rv)};
      }
      if (fn == "sin" || fn == "cos" || fn == "sinh" || fn == "cosh") {
        Pair p = bind_pair(z, out);
        const bool hyp = fn == "sinh" || fn == "cosh";
        const bool is_cos = fn == "cos" || fn == "cosh";
        Expr re = mk_bin(mul,
                         mk_unary(hyp ? (is_cos ? "cosh" : "sinh")
                                      : (is_cos ? "cos" : "sin"),
                                  p.re, rv),
                         mk_unary(hyp ? "cos" : "cosh", p.im, rv), rv);
        Expr im = mk_bin(mul,
                         mk_unary(hyp ? (is_cos ? "sinh" : "cosh")
                                      : (is_cos ? "sin" : "cos"),
                                  p.re, rv),
                         mk_unary(hyp ? "sin" : "sinh", p.im, rv), rv);
        if (fn == "cos") im = mk_unary("PMinus__", std::move(im), rv);
        return Pair{std::move(re), std::move(im)};
      }
    }
    if (!is_scalar_real(rv)) return std::nullopt;
    if (fn == "log") return scalar_log(z, out);
    if (fn == "log10") {
      Pair l = scalar_log(z, out);
      return Pair{R(l.re) / kLog10, R(l.im) / kLog10};
    }
    if (fn == "sqrt") {
      Pair p = bind_pair(z, out);
      return scalar_sqrt_branch(p, r_signbit(p.im), out);
    }
    if (fn == "tan") {
      Pair p = bind_pair(z, out);
      R sx = bind_temp(r_fn("sin", p.re), out);
      R cx = bind_temp(r_fn("cos", p.re), out);
      R ty = bind_temp(r_fn("tanh", p.im), out);
      return scalar_div({sx, cx * ty}, {cx, -(sx * ty)}, out);
    }
    if (fn == "tanh") {
      Pair p = bind_pair(z, out);
      R tx = bind_temp(r_fn("tanh", p.re), out);
      R sy = bind_temp(r_fn("sin", p.im), out);
      R cy = bind_temp(r_fn("cos", p.im), out);
      return scalar_div({tx * cy, sy}, {cy, tx * sy}, out);
    }
    if (fn == "asinh") return scalar_asinh(z, out);
    if (fn == "asin") return scalar_asin(z, out);
    if (fn == "acos") {
      Pair a = scalar_asin(z, out);
      return Pair{kHalfPi - R(a.re), -R(a.im)};
    }
    if (fn == "acosh") {
      Pair p = bind_pair(z, out);
      R m = bind_temp(r_fn2("fmax", r_fn("abs", p.re), r_fn("abs", p.im)), out);
      Pair res = alloc_pair("ac", kReal, p.re.data_only && p.im.data_only, out);
      std::vector<Stmt> b_big, b_reg;
      Pair lg = scalar_log(p, b_big);
      assign_pair(res, {R(lg.re) + kLog2, lg.im}, b_big);
      Expr neg_y = r_signbit(p.im);
      Pair s1 = scalar_sqrt_branch({R(p.re) + 1.0, p.im}, neg_y, b_reg);
      Pair s2 = scalar_sqrt_branch({R(p.re) - 1.0, p.im}, neg_y, b_reg);
      Pair prod = complex_bilinear("Times__", s1, s2, kReal, false, b_reg);
      assign_pair(
          res, scalar_log({R(p.re) + R(prod.re), R(p.im) + R(prod.im)}, b_reg),
          b_reg);
      out.push_back(mk_if(r_gt(m, 1e150), std::move(b_big), std::move(b_reg)));
      return res;
    }
    if (fn == "atanh") return scalar_atanh(z, out);
    if (fn == "atan") {
      Pair p = bind_pair(z, out);
      Pair w = scalar_atanh({p.im, -R(p.re)}, out);
      return Pair{-R(w.im), w.re};
    }
    if (fn == "proj") {
      Pair p = bind_pair(z, out);
      Expr inf = mk_logic(Expr::EOr, mk_unary("is_inf", p.re, kInt),
                          mk_unary("is_inf", p.im, kInt));
      return Pair{r_sel(inf, mk_call("positive_infinity", {}, kReal), p.re),
                  r_sel(inf, r_sel(r_signbit(p.im), -0.0, 0.0), p.im)};
    }
    return std::nullopt;
  }

  // ---- Index & argument list helpers ---------------------------------------

  Expr desugar_index(Expr idx, std::vector<Stmt>& out, bool bind = false) {
    for (Expr& a : idx.args) {
      a = desugar_real_expr(a, out);
      if (bind) a = bind_temp(a, out);
    }
    return idx;
  }

  std::vector<Expr> expand_expr_list(const std::vector<Expr>& list,
                                     std::vector<Stmt>& out) {
    std::vector<Expr> expanded;
    expanded.reserve(list.size() * 2);
    for (const Expr& a : list) {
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
                                const std::string& orig) const {
    const auto it = fun_info_.find(function_key(name, orig));
    return it == fun_info_.end() ? orig : it->second.new_overload;
  }

  // ---- Complex expression desugaring ---------------------------------------

  Pair desugar_complex_expr(const Expr& e, std::vector<Stmt>& out) {
    if (!is_complex_expr(e)) {
      Expr rb = bind_temp(promote_to_real(desugar_real_expr(e, out), out), out);
      return {rb, zero_like(rb)};
    }
    const UnsizedView rv = to_real_view(e.unsized);
    switch (e.kind) {
      case Expr::Var:
        return {mk_var(re_name(e.name), rv, e.data_only),
                mk_var(im_name(e.name), rv, e.data_only)};

      case Expr::Indexed: {
        Pair base = desugar_complex_expr(e.args[0], out);
        std::vector<Expr> idxs;
        for (size_t k = 1; k < e.args.size(); ++k)
          idxs.push_back(desugar_index(e.args[k], out, /*bind=*/true));
        return {mk_indexed(std::move(base.re), idxs, rv),
                mk_indexed(std::move(base.im), std::move(idxs), rv)};
      }

      case Expr::TernaryIf: {
        Expr cond = desugar_real_expr(e.args[0], out);
        std::vector<Stmt> tb, fb;
        Pair t = desugar_complex_expr(e.args[1], tb);
        Pair f = desugar_complex_expr(e.args[2], fb);
        if (tb.empty() && fb.empty()) {
          Expr cb = bind_temp(cond, out);
          return {mk_ternary(cb, std::move(t.re), std::move(f.re), rv),
                  mk_ternary(cb, std::move(t.im), std::move(f.im), rv)};
        }
        Pair res = alloc_pair("t", rv, e.data_only, out);
        assign_pair(res, std::move(t), tb);
        assign_pair(res, std::move(f), fb);
        out.push_back(mk_if(std::move(cond), std::move(tb), std::move(fb)));
        return res;
      }

      case Expr::FunApp:
        return desugar_complex_call(e, rv, out);

      default:
        throw CompileError("unsupported complex expression: " + e.raw);
    }
  }

  Pair desugar_complex_call(const Expr& e, UnsizedView rv,
                            std::vector<Stmt>& out) {
    if (e.fn_lib == Expr::Lib::UserDefined) {
      Expr call = e;
      call.unsized = {};
      call.fn_overload = remapped_overload(e.name, e.fn_overload);
      call.args = expand_expr_list(e.args, out);
      Pair res = alloc_pair("u", rv, e.data_only, out);
      Stmt ma;
      ma.kind = Stmt::MultiAssign;
      ma.rhs = std::move(call);
      ma.fn_args = {res.re, res.im};
      out.push_back(std::move(ma));
      return res;
    }

    if (e.fn_lib == Expr::Lib::Internal) {
      if (e.name == "FnMakeArray" || e.name == "FnMakeRowVec") {
        std::vector<Expr> re_a, im_a;
        for (const Expr& a : e.args) {
          Pair p = desugar_complex_expr(a, out);
          re_a.push_back(std::move(p.re));
          im_a.push_back(std::move(p.im));
        }
        return {mk_call(e.name, std::move(re_a), rv, Expr::Lib::Internal),
                mk_call(e.name, std::move(im_a), rv, Expr::Lib::Internal)};
      }
      if ((e.name == "FnDeepCopy" || e.name == "FnToRef") && e.args.size() == 1)
        return desugar_complex_expr(e.args[0], out);
      throw CompileError("unsupported internal complex call: " + e.name);
    }

    const std::string& fn = e.name;
    if (fn == "to_complex") {
      if (e.args.empty()) return {mk_real(0.0), mk_real(0.0)};
      if (e.args.size() == 1) return desugar_complex_expr(e.args[0], out);
      if (e.args.size() == 2) {
        Expr r = promote_to_real(desugar_real_expr(e.args[0], out), out);
        Expr i = promote_to_real(desugar_real_expr(e.args[1], out), out);
        if (is_scalar_num(r) && !is_scalar_num(i)) {
          Expr ib = bind_temp(i, out);
          return {broadcast_scalar(r, rv, ib), ib};
        }
        if (!is_scalar_num(r) && is_scalar_num(i)) {
          Expr rb = bind_temp(r, out);
          return {rb, broadcast_scalar(i, rv, rb)};
        }
        return {std::move(r), std::move(i)};
      }
    }
    if (fn == "polar" && e.args.size() == 2) {
      R r = bind_temp(promote_to_real(desugar_real_expr(e.args[0], out), out),
                      out);
      R th = bind_temp(promote_to_real(desugar_real_expr(e.args[1], out), out),
                       out);
      return {r * r_fn("cos", th), r * r_fn("sin", th)};
    }
    if (fn == "PPlus__" && e.args.size() == 1)
      return desugar_complex_expr(e.args[0], out);
    if ((fn == "Plus__" || fn == "Minus__") && e.args.size() == 2) {
      Pair a = desugar_complex_expr(e.args[0], out);
      Pair b = desugar_complex_expr(e.args[1], out);
      return {mk_bin(fn.c_str(), std::move(a.re), std::move(b.re), rv),
              mk_bin(fn.c_str(), std::move(a.im), std::move(b.im), rv)};
    }

    // Unified bilinear & Hermitian ops (Stan Math dot_product and row_vec * vec
    // delegate to Eigen `.dot()`, which conjugates the LHS).
    if (e.args.size() == 2 &&
        (fn == "Times__" || fn == "EltTimes__" || fn == "dot_product" ||
         fn == "rows_dot_product" || fn == "columns_dot_product" ||
         fn == "diag_pre_multiply" || fn == "diag_post_multiply")) {
      Pair a = desugar_complex_expr(e.args[0], out);
      Pair b = desugar_complex_expr(e.args[1], out);
      const bool conj_lhs =
          fn == "dot_product" ||
          (fn == "Times__" && a.re.unsized.depth == 0 &&
           a.re.unsized.leaf == UnsizedLeaf::RowVector &&
           b.re.unsized.depth == 0 && b.re.unsized.leaf == UnsizedLeaf::Vector);
      return complex_bilinear(fn.c_str(), a, b, rv, conj_lhs, out);
    }

    if ((fn == "Divide__" || fn == "EltDivide__") && e.args.size() == 2) {
      Pair a = desugar_complex_expr(e.args[0], out);
      Pair b = desugar_complex_expr(e.args[1], out);
      // P1-6: only use Eigen scalar-scale fast path on Eigen containers.
      if (is_scalar_real(b.re.unsized) && is_eigen_real_view(rv)) {
        Pair inv = scalar_div({mk_real(1.0), mk_real(0.0)}, b, out);
        return complex_bilinear("Times__", a, inv, rv, false, out);
      }
      return lift_binary_pair(
          a, b, rv, out,
          [&](const Pair& x, const Pair& y, std::vector<Stmt>& body) {
            return scalar_div(x, y, body);
          });
    }

    if ((fn == "Pow__" || fn == "pow") && e.args.size() == 2) {
      return lift_binary_pair(
          desugar_complex_expr(e.args[0], out),
          desugar_complex_expr(e.args[1], out), rv, out,
          [&](const Pair& x, const Pair& y, std::vector<Stmt>& body) {
            return scalar_pow(x, y, body);
          });
    }

    if (is_componentwise_complex_fn(fn)) {
      std::vector<Expr> re_a, im_a;
      for (const Expr& a : e.args) {
        if (is_complex_expr(a)) {
          Pair p = desugar_complex_expr(a, out);
          re_a.push_back(std::move(p.re));
          im_a.push_back(std::move(p.im));
        } else {
          Expr r = bind_temp(desugar_real_expr(a, out), out);
          re_a.push_back(r);
          im_a.push_back(std::move(r));
        }
      }
      return {mk_call(fn, std::move(re_a), rv),
              mk_call(fn, std::move(im_a), rv)};
    }

    if (fn == "prod" && e.args.size() == 1) {
      Pair x = bind_pair(desugar_complex_expr(e.args[0], out), out);
      Pair acc = alloc_pair("p", kReal, x.re.data_only && x.im.data_only, out,
                            Pair{mk_real(1.0), mk_real(0.0)});
      std::vector<Expr> idx;
      emit_index_loops(
          expr_extents(x.re), 0, idx, out,
          [&](const std::vector<Expr>& cur, std::vector<Stmt>& body) {
            Pair next = complex_bilinear(
                "Times__", acc, {elem_at(x.re, cur), elem_at(x.im, cur)}, kReal,
                false, body);
            assign_pair(acc, bind_pair(next, body), body);
          });
      return acc;
    }

    if (e.args.size() == 1) {
      Pair z = desugar_complex_expr(e.args[0], out);
      if (auto direct = unary_math(fn, rv, z, out)) return std::move(*direct);
      std::vector<Stmt> probe;
      if (unary_math(fn, kReal, {mk_real(0.0), mk_real(0.0)}, probe)) {
        Pair zb = bind_pair(z, out);
        return emit_elementwise_pair(
            rv, zb.re, zb.re.data_only && zb.im.data_only, out,
            [&](const std::vector<Expr>& idx, std::vector<Stmt>& body) {
              return *unary_math(
                  fn, kReal, {elem_at(zb.re, idx), elem_at(zb.im, idx)}, body);
            });
      }
    }

    throw CompileError("complex function '" + fn + "' is not supported yet");
  }

  // ---- Real expression desugaring ------------------------------------------

  Expr desugar_real_expr(const Expr& e, std::vector<Stmt>& out) {
    if (is_complex_expr(e))
      throw CompileError("internal: complex expression in real context: " +
                         e.raw);
    switch (e.kind) {
      case Expr::Var:
        // P1-3: refuse higher-order callbacks with complex signatures.
        if (e.fn_type && std::any_of(e.fn_type->args.begin(),
                                     e.fn_type->args.end(), is_complex_view))
          throw CompileError("higher-order callback '" + e.name +
                             "' with complex arguments is not supported");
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
        std::vector<Stmt> tb, fb;
        Expr t = desugar_real_expr(e.args[1], tb);
        Expr f = desugar_real_expr(e.args[2], fb);
        if (tb.empty() && fb.empty())
          return mk_ternary(std::move(cond), std::move(t), std::move(f),
                            e.unsized);
        std::string id = fresh("tr");
        out.push_back(mk_decl_u(id, e.unsized, e.data_only));
        tb.push_back(mk_assign(id, {}, std::move(t)));
        fb.push_back(mk_assign(id, {}, std::move(f)));
        out.push_back(mk_if(std::move(cond), std::move(tb), std::move(fb)));
        return mk_var(std::move(id), e.unsized, e.data_only);
      }

      case Expr::EAnd:
      case Expr::EOr: {
        Expr lhs = desugar_real_expr(e.args[0], out);
        std::vector<Stmt> rb;
        Expr rhs = desugar_real_expr(e.args[1], rb);
        if (rb.empty()) return mk_logic(e.kind, std::move(lhs), std::move(rhs));
        const bool is_and = e.kind == Expr::EAnd;
        std::string id = fresh("sc");
        out.push_back(mk_decl_u(id, kInt, e.data_only, mk_int(is_and ? 0 : 1)));
        rb.push_back(mk_assign(id, {}, std::move(rhs)));
        out.push_back(mk_if(
            is_and ? std::move(lhs) : mk_unary("PNot__", std::move(lhs), kInt),
            std::move(rb)));
        return mk_var(std::move(id), kInt, e.data_only);
      }

      case Expr::FunApp:
        return desugar_real_call(e, out);

      default:
        return e;
    }
  }

  Expr desugar_real_call(const Expr& e, std::vector<Stmt>& out) {
    if (e.fn_lib == Expr::Lib::UserDefined) {
      Expr r = e;
      r.args = expand_expr_list(e.args, out);
      r.fn_overload = remapped_overload(e.name, e.fn_overload);
      return r;
    }
    if (std::none_of(e.args.begin(), e.args.end(), is_complex_expr)) {
      Expr r = e;
      for (Expr& a : r.args) a = desugar_real_expr(a, out);
      return r;
    }

    const std::string& fn = e.name;
    // Projections & shape queries (P1-5: bind dropped half if non-trivial).
    if ((fn == "get_real" || fn == "get_imag") && e.args.size() == 1) {
      Pair z = desugar_complex_expr(e.args[0], out);
      (void)bind_temp(fn == "get_real" ? z.im : z.re, out);
      return fn == "get_real" ? std::move(z.re) : std::move(z.im);
    }
    if ((fn == "rows" || fn == "cols" || fn == "size" || fn == "FnLength" ||
         fn == "num_elements" || fn == "dims") &&
        e.args.size() == 1) {
      Pair z = desugar_complex_expr(e.args[0], out);
      (void)bind_temp(z.im, out);
      return mk_call(fn, {std::move(z.re)}, e.unsized, e.fn_lib);
    }

    if ((fn == "abs" || fn == "norm" || fn == "arg") && e.args.size() == 1) {
      Pair z = desugar_complex_expr(e.args[0], out);
      if (fn == "norm" && is_eigen_real_view(e.unsized)) {
        Pair p = bind_pair(z, out);
        return mk_bin("Plus__", mk_unary("square", p.re, e.unsized),
                      mk_unary("square", p.im, e.unsized), e.unsized);
      }
      auto eval = [&](const Pair& s, std::vector<Stmt>& body) -> Expr {
        if (fn == "abs") return r_fn2("hypot", s.re, s.im);
        if (fn == "arg") return r_fn2("atan2", s.im, s.re);
        Pair p = bind_pair(s, body);
        return R(p.re) * R(p.re) + R(p.im) * R(p.im);
      };
      if (is_scalar_real(e.unsized)) return eval(z, out);
      Pair zb = bind_pair(z, out);
      return emit_elementwise_real(
          e.unsized, zb.re, out,
          [&](const std::vector<Expr>& idx, std::vector<Stmt>& body) {
            return eval({elem_at(zb.re, idx), elem_at(zb.im, idx)}, body);
          });
    }

    // P1-5: bind both operands before short-circuiting EAnd/EOr.
    if ((fn == "Equals__" || fn == "NEquals__") && e.args.size() == 2) {
      Pair a = bind_pair(desugar_complex_expr(e.args[0], out), out);
      Pair b = bind_pair(desugar_complex_expr(e.args[1], out), out);
      return mk_logic(fn == "Equals__" ? Expr::EAnd : Expr::EOr,
                      mk_bin(fn.c_str(), a.re, b.re, kInt),
                      mk_bin(fn.c_str(), a.im, b.im, kInt));
    }

    throw CompileError("complex function '" + fn + "' is not supported yet");
  }

  // ---- Statement desugaring ------------------------------------------------

  void emit_complex_write_param(const Pair& p, UnsizedView rv,
                                const std::optional<Transform>& tr,
                                bool transform_inits, std::vector<Stmt>& out) {
    if (is_scalar_real(rv)) {
      out.push_back(mk_write_param(p.re, tr));
      out.push_back(mk_write_param(p.im, tr));
      return;
    }
    std::vector<Expr> dims = expr_extents(p.re);
    const size_t ad = rv.depth;
    std::vector<size_t> order;
    if (transform_inits) {
      for (size_t d = 0; d < ad; ++d) order.push_back(d);
      if (rv.leaf == UnsizedLeaf::Matrix) {
        order.push_back(ad + 1);
        order.push_back(ad);
      } else if (ad < dims.size()) {
        order.push_back(ad);
      }
    } else {
      for (size_t d = dims.size(); d-- > 0;) order.push_back(d);
    }
    std::vector<Expr> idx(dims.size());
    auto build = [&](auto& self, size_t step, std::vector<Stmt>& body) -> void {
      if (step == order.size()) {
        body.push_back(mk_write_param(mk_indexed(p.re, idx, kReal), tr));
        body.push_back(mk_write_param(mk_indexed(p.im, idx, kReal), tr));
        return;
      }
      const size_t di = order[step];
      std::string iv = fresh("w");
      idx[di] = mk_idx_single(mk_var(iv, kInt, true));
      std::vector<Stmt> inner;
      self(self, step + 1, inner);
      body.push_back(
          mk_for(std::move(iv), mk_int(1), dims[di], std::move(inner)));
    };
    build(build, 0, out);
  }

  void desugar_stmts(const std::vector<Stmt>& stmts, Section sec,
                     std::set<std::string>& cx_vars, std::vector<Stmt>& out) {
    for (const Stmt& s : stmts) desugar_stmt(s, sec, cx_vars, out);
  }

  void desugar_stmt(const Stmt& s, Section sec, std::set<std::string>& cx_vars,
                    std::vector<Stmt>& out) {
    switch (s.kind) {
      case Stmt::Decl: {
        if (is_complex_sized(s.decl_type)) {
          if (s.read_transform && s.read_transform->kind != Transform::Identity)
            throw CompileError(
                "constrained complex parameters are not supported");
          SizedType rt = to_real_sized(s.decl_type);
          for (Expr& d : rt.dims) d = desugar_real_expr(d, out);
          std::vector<Expr> rdims = s.read_dims;
          for (Expr& d : rdims) d = desugar_real_expr(d, out);
          std::optional<Pair> init;
          if (s.has_init && !s.read_transform &&
              s.init.kind != Expr::Unsupported) {
            init = desugar_complex_expr(s.init, out);
            // P0-1: avoid reading newly declared `id.real` while initializing
            // `id.imag`.
            if (expr_mentions(init->im, re_name(s.decl_id)))
              init->im = force_bind(init->im, out);
          }
          for (bool imag : {false, true}) {
            Stmt d =
                mk_decl(imag ? im_name(s.decl_id) : re_name(s.decl_id), rt,
                        s.decl_data_only,
                        init ? std::optional<Expr>(imag ? std::move(init->im)
                                                        : std::move(init->re))
                             : std::nullopt);
            d.read_transform = s.read_transform;
            d.read_dims = rdims;
            d.raw = s.raw;
            out.push_back(std::move(d));
          }
          cx_vars.insert(s.decl_id);
          return;
        }
        Stmt r = s;
        for (Expr& d : r.decl_type.dims) d = desugar_real_expr(d, out);
        if (r.read_transform)
          for (Expr& a : r.read_transform->args) a = desugar_real_expr(a, out);
        for (Expr& d : r.read_dims) d = desugar_real_expr(d, out);
        if (r.has_init && !r.read_transform && r.init.kind != Expr::Unsupported)
          r.init = desugar_real_expr(r.init, out);
        cx_vars.erase(s.decl_id);  // P0-4: shadows any outer complex var.
        out.push_back(std::move(r));
        return;
      }

      case Stmt::Assignment: {
        if (cx_vars.count(s.lhs) || is_complex_expr(s.rhs)) {
          Pair rhs = desugar_complex_expr(s.rhs, out);
          const std::string re_id = re_name(s.lhs);
          // P0-1: snapshot `rhs.im` if it reads `lhs.real` before `lhs.real` is
          // written.
          if (expr_mentions(rhs.im, re_id)) rhs.im = force_bind(rhs.im, out);
          std::vector<Expr> idx;
          for (const Expr& i : s.lhs_idx)
            idx.push_back(desugar_index(i, out, /*bind=*/true));
          out.push_back(mk_assign(re_id, idx, std::move(rhs.re)));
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
        bool any_cx_target = false;
        std::vector<Expr> targets;
        for (const Expr& t : s.fn_args) {
          const Expr* b = &t;
          while (b->kind == Expr::Indexed && !b->args.empty()) b = &b->args[0];
          const bool cx = (b->kind == Expr::Var && cx_vars.count(b->name)) ||
                          is_complex_expr(t);
          any_cx_target = any_cx_target || cx;
          if (!cx) {
            targets.push_back(desugar_real_expr(t, out));
          } else {
            Pair tp = desugar_complex_expr(t, out);
            targets.push_back(std::move(tp.re));
            targets.push_back(std::move(tp.im));
          }
        }
        if (r.rhs.fn_lib == Expr::Lib::UserDefined) {
          r.rhs.args = expand_expr_list(s.rhs.args, out);
          r.rhs.fn_overload = remapped_overload(s.rhs.name, s.rhs.fn_overload);
        } else {
          // P1-3: fail closed if any non-UDF MultiAssign has complex args or
          // targets.
          if (any_cx_target || std::any_of(s.rhs.args.begin(), s.rhs.args.end(),
                                           is_complex_expr))
            throw CompileError("complex library function '" + s.rhs.name +
                               "' is not supported yet");
          for (Expr& a : r.rhs.args) a = desugar_real_expr(a, out);
        }
        r.fn_args = std::move(targets);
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
            s.kind == Stmt::Block ? cx_vars : std::set<std::string>{};
        desugar_stmts(s.body, sec, s.kind == Stmt::Block ? scoped : cx_vars,
                      r.body);
        out.push_back(std::move(r));
        return;
      }

      case Stmt::For: {
        Stmt r = s;
        r.lower = desugar_real_expr(s.lower, out);
        r.upper = desugar_real_expr(s.upper, out);
        r.body.clear();
        std::set<std::string> scoped = cx_vars;
        scoped.erase(
            s.loopvar);  // P0-4: int loopvar shadows outer complex var.
        desugar_stmts(s.body, sec, scoped, r.body);
        out.push_back(std::move(r));
        return;
      }

      case Stmt::IfElse: {
        Stmt r = s;
        r.cond = desugar_real_expr(s.cond, out);
        r.body.clear();
        for (const Stmt& br : s.body) {
          std::set<std::string> scoped = cx_vars;
          std::vector<Stmt> b_out;
          desugar_stmt(br, sec, scoped, b_out);
          r.body.push_back(b_out.size() == 1 ? std::move(b_out[0])
                                             : mk_block(std::move(b_out)));
        }
        out.push_back(std::move(r));
        return;
      }

      case Stmt::While: {
        std::vector<Stmt> pre, body;
        Expr cond = desugar_real_expr(s.cond, pre);
        std::set<std::string> scoped = cx_vars;
        desugar_stmts(s.body, sec, scoped, body);
        Stmt r = s;
        if (pre.empty()) {
          r.cond = std::move(cond);
          r.body = std::move(body);
        } else {
          Stmt brk;
          brk.kind = Stmt::Break;
          pre.push_back(
              mk_if(mk_unary("PNot__", std::move(cond), kInt), {brk}));
          for (Stmt& bs : body) pre.push_back(std::move(bs));
          r.cond = mk_int(1);
          r.body = {mk_block(std::move(pre))};
        }
        out.push_back(std::move(r));
        return;
      }

      case Stmt::NRFunApp: {
        const std::string_view internal = internal_name(s);
        if (internal == "FnReadData" && s.fn_args.size() >= 3 &&
            s.fn_args[0].kind == Expr::Var &&
            (cx_vars.count(s.fn_args[0].name) ||
             is_complex_expr(s.fn_args[0]))) {
          const UnsizedView rv = to_real_view(s.fn_args[0].unsized);
          for (bool imag : {false, true}) {
            Stmt rd = s;
            std::string leaf =
                imag ? im_name(s.fn_args[0].name) : re_name(s.fn_args[0].name);
            rd.fn_args[0] = mk_var(leaf, rv, s.fn_args[0].data_only);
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
          emit_complex_write_param(desugar_complex_expr(s.fn_args[0], out),
                                   to_real_view(s.fn_args[0].unsized),
                                   s.write_transform,
                                   sec == Section::TransformInits, out);
          return;
        }
        if (internal == "FnPrint" || internal == "FnReject" ||
            internal == "FnFatalError") {
          Stmt r = s;
          const bool any_cx =
              std::any_of(s.fn_args.begin(), s.fn_args.end(), is_complex_expr);
          if (!any_cx) {
            for (Expr& a : r.fn_args) a = desugar_real_expr(a, out);
            out.push_back(std::move(r));
            return;
          }
          if (!s.print_layout.empty())
            throw CompileError(
                "printing complex values inside tuple arrays is not supported "
                "yet");
          std::vector<Expr> formatted;
          for (const Expr& a : s.fn_args) {
            if (!is_complex_expr(a)) {
              formatted.push_back(desugar_real_expr(a, out));
              continue;
            }
            if (!is_scalar_real(to_real_view(a.unsized)))
              throw CompileError(
                  "printing complex containers is not supported yet");
            Pair p = desugar_complex_expr(a, out);
            formatted.push_back(mk_str("("));
            formatted.push_back(std::move(p.re));
            formatted.push_back(mk_str(","));
            formatted.push_back(std::move(p.im));
            formatted.push_back(mk_str(")"));
          }
          r.fn_args = std::move(formatted);
          out.push_back(std::move(r));
          return;
        }
        if (s.fn_lib == Expr::Lib::UserDefined) {
          Stmt r = s;
          r.fn_args = expand_expr_list(s.fn_args, out);
          r.fn_overload = remapped_overload(s.fn_name, s.fn_overload);
          out.push_back(std::move(r));
          return;
        }
        Stmt r = s;
        for (auto* tr : {&r.check_transform, &r.write_transform})
          if (*tr)
            for (Expr& a : (*tr)->args) a = desugar_real_expr(a, out);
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
        std::vector<Expr> vals = s.has_init ? expand_expr_list({s.rhs}, out)
                                            : expand_expr_list(s.fn_args, out);
        r.has_init = vals.size() == 1;
        r.rhs = r.has_init ? std::move(vals[0]) : Expr{};
        r.fn_args = r.has_init ? std::vector<Expr>{} : std::move(vals);
        out.push_back(std::move(r));
        return;
      }

      default:
        out.push_back(s);
        return;
    }
  }

  // ---- UDF signature planning & rewriting ----------------------------------

  void plan_functions() {
    std::map<std::string, std::vector<size_t>> by_name;
    for (size_t i = 0; i < prog_.fun_defs.size(); ++i)
      by_name[prog_.fun_defs[i].name].push_back(i);

    for (auto& [name, indices] : by_name) {
      const bool overloaded = indices.size() > 1;
      std::set<std::string> seen_sigs;
      for (size_t idx : indices) {
        FunDef& f = prog_.fun_defs[idx];
        FunRewriteInfo info;
        std::vector<UnsizedView> new_views;
        for (const UnsizedView& v : f.arg_views) {
          const bool cx = is_complex_view(v);
          info.arg_is_complex.push_back(cx);
          new_views.insert(new_views.end(), cx ? 2 : 1,
                           cx ? to_real_view(v) : v);
        }
        for (const UnsizedView& v : f.results)
          info.res_is_complex.push_back(is_complex_view(v));
        info.new_overload = overloaded ? detail::view_signature(new_views) : "";
        // P1-1: fail closed on post-desugar overload collision (e.g. f(complex)
        // vs f(real, real)).
        if (overloaded && !seen_sigs.insert(info.new_overload).second)
          throw CompileError(
              "user function '" + name +
              "' has overloads that collide once complex arguments are split "
              "into (real, imag); rename one of them");
        fun_info_[function_key(f)] = std::move(info);
      }
    }
  }

  void rewrite_functions() {
    for (FunDef& f : prog_.fun_defs) {
      const FunRewriteInfo& info = fun_info_.at(function_key(f));
      std::set<std::string> cx_vars;
      std::vector<std::string> names;
      std::vector<UnsizedView> views, results;
      std::vector<bool> data_only;
      for (size_t k = 0; k < f.arg_names.size(); ++k) {
        if (info.arg_is_complex[k]) {
          cx_vars.insert(f.arg_names[k]);
          names.push_back(re_name(f.arg_names[k]));
          names.push_back(im_name(f.arg_names[k]));
          views.insert(views.end(), 2, to_real_view(f.arg_views[k]));
          data_only.insert(data_only.end(), 2, f.arg_data_only[k]);
        } else {
          names.push_back(f.arg_names[k]);
          views.push_back(f.arg_views[k]);
          data_only.push_back(f.arg_data_only[k]);
        }
      }
      for (size_t k = 0; k < f.results.size(); ++k)
        results.insert(
            results.end(), info.res_is_complex[k] ? 2 : 1,
            info.res_is_complex[k] ? to_real_view(f.results[k]) : f.results[k]);
      std::vector<Stmt> body;
      desugar_stmts(f.body, Section::Function, cx_vars, body);
      f.overload = info.new_overload;
      f.arg_names = std::move(names);
      f.arg_views = std::move(views);
      f.arg_data_only = std::move(data_only);
      f.results = std::move(results);
      f.body = std::move(body);
    }
  }

  // ---- Interface (`TupleInterface`) & top-level section rewriting ----------

  void register_complex_var(detail::TupleInterface& tuples,
                            const std::string& name, const SizedType& type,
                            const detail::TupleLeaf* existing) {
    SizedType rt = to_real_sized(type);
    const std::string r_var = re_name(name), i_var = im_name(name);
    if (tuples.leaves.count(r_var)) return;

    const std::string base = existing ? existing->base : name;
    detail::TupleLeaf re_leaf;
    re_leaf.variable = r_var;
    re_leaf.base = base;
    if (existing) re_leaf.path = existing->path;
    re_leaf.path.push_back({rt.dims.size(), 1, /*is_complex=*/true});
    re_leaf.type = rt;
    re_leaf.key = r_var;
    re_leaf.complex_source_key = existing ? existing->key : name;
    re_leaf.is_complex = true;
    re_leaf.is_imag = false;

    detail::TupleLeaf im_leaf = re_leaf;
    im_leaf.variable = i_var;
    im_leaf.path.back().component = 2;
    im_leaf.key = i_var;
    im_leaf.is_imag = true;

    if (existing) {
      auto& list = tuples.leaves_of[base];
      if (auto it = std::find(list.begin(), list.end(), name);
          it != list.end()) {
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

    std::set<std::string> data_cx;
    std::vector<std::pair<std::string, SizedType>> new_inputs;
    for (const auto& [name, type] : prog_.input_vars) {
      if (is_complex_sized(type)) {
        data_cx.insert(name);
        register_complex_var(*tuples, name, type, tuples->leaf(name));
        SizedType rt = to_real_sized(type);
        new_inputs.emplace_back(re_name(name), rt);
        new_inputs.emplace_back(im_name(name), std::move(rt));
      } else {
        new_inputs.emplace_back(name, type);
      }
    }
    prog_.input_vars = std::move(new_inputs);

    for (const OutputVar& out : prog_.output_vars) {
      if (is_complex_sized(out.type)) {
        register_complex_var(*tuples, out.name, out.type, nullptr);
      } else if (detail::is_tuple(out.type) &&
                 tuples->leaves_of.count(out.name)) {
        const std::vector<std::string> snap = tuples->leaves_of.at(out.name);
        for (const std::string& lf_name : snap)
          if (const detail::TupleLeaf* lf = tuples->leaf(lf_name);
              lf && is_complex_sized(lf->type))
            register_complex_var(*tuples, lf_name, lf->type, lf);
      }
    }

    std::set<std::string> prep_cx = data_cx;
    std::vector<Stmt> new_prep;
    desugar_stmts(prog_.prepare_data, Section::PrepareData, prep_cx, new_prep);
    prog_.prepare_data = std::move(new_prep);

    auto rewrite_section = [&](std::vector<Stmt>& stmts, Section sec) {
      std::set<std::string> env = prep_cx;
      std::vector<Stmt> next;
      desugar_stmts(stmts, sec, env, next);
      stmts = std::move(next);
    };
    rewrite_section(prog_.log_prob, Section::LogProb);
    rewrite_section(prog_.transform_inits, Section::TransformInits);

    // Rewrite generate_quantities while preserving TP/GQ section boundaries.
    {
      std::set<std::string> env = prep_cx;
      std::vector<Stmt> new_gq;
      const size_t n = prog_.generate_quantities.size();
      const size_t tp0 = std::min(prog_.transformed_parameters_begin, n);
      const size_t gq0 = std::min(prog_.generated_quantities_begin, n);
      auto run_range = [&](size_t a, size_t b) {
        for (size_t i = a; i < b; ++i)
          desugar_stmt(prog_.generate_quantities[i], Section::WriteArray, env,
                       new_gq);
      };
      run_range(0, tp0);
      prog_.transformed_parameters_begin = new_gq.size();
      run_range(tp0, gq0);
      prog_.generated_quantities_begin = new_gq.size();
      run_range(gq0, n);
      prog_.generate_quantities = std::move(new_gq);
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

DataMap::Entry split_complex_entry(const detail::TupleLeaf& leaf,
                                   const std::vector<int64_t>& dims,
                                   const DataMap::Entry& src, VarStage stage) {
  bool any_zero = false;
  for (int64_t d : dims) {
    if (d < 0)
      throw CompileError("complex variable " + leaf.complex_source_key +
                         " has negative dimension " + std::to_string(d));
    if (d == 0) any_zero = true;
  }
  int64_t half = any_zero ? 0 : 1;
  constexpr int64_t kMaxHalf = std::numeric_limits<int64_t>::max() / 2;
  if (!any_zero) {
    for (int64_t d : dims) {
      if (half > kMaxHalf / d)
        throw CompileError("complex variable " + leaf.complex_source_key +
                           " exceeds maximum element count");
      half *= d;
    }
  }
  DataMap::Entry part;
  part.dims = dims;
  if (half == 0) {
    if (!src.r.empty() || !src.i.empty())
      throw CompileError("complex variable " + leaf.complex_source_key +
                         " has non-empty values for zero-size declaration");
    return part;
  }
  std::vector<int64_t> expected = dims;
  expected.push_back(2);
  check_declared_dims(stage, leaf.complex_source_key, expected, src, false);
  std::vector<double> vals = src.r;
  if (vals.empty() && !src.i.empty()) vals.assign(src.i.begin(), src.i.end());
  const size_t expected_len = static_cast<size_t>(2 * half);
  if (vals.size() != expected_len)
    throw CompileError("complex variable " + leaf.complex_source_key + " has " +
                       std::to_string(vals.size()) + " values, expected " +
                       std::to_string(expected_len));
  // P0-2: reorder enclosing tuple arrays before taking the real/imag half.
  if (const std::vector<size_t> order = detail::reader_order(leaf, expected);
      !order.empty()) {
    if (order.size() != expected_len)
      throw CompileError("complex variable " + leaf.complex_source_key +
                         " reorder length mismatch");
    std::vector<double> reordered(order.size());
    for (size_t k = 0; k < order.size(); ++k) reordered[k] = vals[order[k]];
    vals = std::move(reordered);
  }
  const size_t half_sz = static_cast<size_t>(half);
  const size_t offset = leaf.is_imag ? half_sz : 0u;
  part.r.assign(vals.begin() + static_cast<ptrdiff_t>(offset),
                vals.begin() + static_cast<ptrdiff_t>(offset + half_sz));
  return part;
}

void desugar_complex(Program& program) {
  if (!desugar_complex_detail::program_uses_complex(program)) return;
  desugar_complex_detail::Desugarer(program).run();
  // P1-3: fail-closed post-pass invariant check on all procedure bodies & UDFs.
  if (desugar_complex_detail::program_uses_complex(program,
                                                   /*check_outputs=*/false))
    throw CompileError("internal: complex IR remained after desugaring");
}

}  // namespace mir
}  // namespace stanli
