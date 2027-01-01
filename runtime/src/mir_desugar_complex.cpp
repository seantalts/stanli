#include "mir_desugar_complex.hpp"

#include "mir_builtin_tuples.hpp"
#include "mir_reader_internal.hpp"
#include "mir_tuples.hpp"

#include <stanli/compile.hpp>
#include <stanli/optable.hpp>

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

constexpr UnsizedView kReal{0, UnsizedLeaf::Real};
constexpr UnsizedView kInt{0, UnsizedLeaf::Int};

std::optional<ComplexScalarOp> unary_complex_kernel_op(std::string_view fn) {
  static constexpr std::pair<std::string_view, ComplexScalarOp> kOps[] = {
      {"exp", ComplexScalarOp::Exp},     {"log", ComplexScalarOp::Log},
      {"log10", ComplexScalarOp::Log10}, {"sqrt", ComplexScalarOp::Sqrt},
      {"sin", ComplexScalarOp::Sin},     {"cos", ComplexScalarOp::Cos},
      {"tan", ComplexScalarOp::Tan},     {"sinh", ComplexScalarOp::Sinh},
      {"cosh", ComplexScalarOp::Cosh},   {"tanh", ComplexScalarOp::Tanh},
      {"asin", ComplexScalarOp::Asin},   {"acos", ComplexScalarOp::Acos},
      {"atan", ComplexScalarOp::Atan},   {"asinh", ComplexScalarOp::Asinh},
      {"acosh", ComplexScalarOp::Acosh}, {"atanh", ComplexScalarOp::Atanh},
      {"proj", ComplexScalarOp::Proj},
  };
  for (const auto& [name, op] : kOps)
    if (name == fn) return op;
  return std::nullopt;
}

std::string re_name(const std::string& name) { return name + ".real"; }
std::string im_name(const std::string& name) { return name + ".imag"; }

struct LeafTypeMap {
  UnsizedLeaf cx, re;
  const char *cx_base, *re_base;
};

constexpr LeafTypeMap kLeafMap[] = {
    {UnsizedLeaf::Complex, UnsizedLeaf::Real, "SComplex", "SReal"},
    {UnsizedLeaf::ComplexVector, UnsizedLeaf::Vector, "SComplexVector",
     "SVector"},
    {UnsizedLeaf::ComplexRowVector, UnsizedLeaf::RowVector, "SComplexRowVector",
     "SRowVector"},
    {UnsizedLeaf::ComplexMatrix, UnsizedLeaf::Matrix, "SComplexMatrix",
     "SMatrix"},
};

UnsizedLeaf to_real_leaf(UnsizedLeaf leaf) {
  for (const auto& e : kLeafMap)
    if (e.cx == leaf) return e.re;
  return leaf;
}

UnsizedView to_real_view(UnsizedView v) {
  return {v.depth, to_real_leaf(v.leaf)};
}

const char* real_base_name(UnsizedLeaf leaf) {
  const UnsizedLeaf rl = to_real_leaf(leaf);
  if (rl == UnsizedLeaf::Int) return "SInt";
  for (const auto& e : kLeafMap)
    if (e.re == rl) return e.re_base;
  return "";
}

std::string to_real_base(const std::string& b) {
  for (const auto& e : kLeafMap)
    if (b == e.cx_base) return e.re_base;
  return b;
}

SizedType to_real_sized(SizedType t) {
  if (t.base == "SArray")
    t.elem_base = to_real_base(t.elem_base);
  else if (!t.base.empty())
    t.base = to_real_base(t.base);
  t.unsized = to_real_view(t.unsized);
  if (t.base.empty() && t.unsized.depth == 0 &&
      t.unsized.leaf == UnsizedLeaf::Real)
    t.base = "SReal";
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

Expr mk_expr(Expr::Kind kind, UnsizedView view, bool data_only,
             std::vector<Expr> args = {}) {
  Expr e;
  e.kind = kind;
  e.unsized = view;
  e.data_only = data_only;
  e.args = std::move(args);
  return e;
}

Expr mk_real(double v) {
  Expr e = mk_expr(Expr::LitReal, kReal, true);
  e.lit = v;
  return e;
}

Expr mk_int(long v) {
  Expr e = mk_expr(Expr::LitInt, kInt, true);
  e.lit_i = v;
  e.lit = static_cast<double>(v);
  return e;
}

Expr mk_str(std::string s) {
  Expr e = mk_expr(Expr::LitStr, {}, true);
  e.lit_s = std::move(s);
  return e;
}

Expr mk_var(std::string name, UnsizedView view, bool data_only) {
  Expr e = mk_expr(Expr::Var, view, data_only);
  e.name = std::move(name);
  return e;
}

Expr mk_call(std::string name, std::vector<Expr> args, UnsizedView view,
             Expr::Lib lib = Expr::Lib::StanLib) {
  const bool data_only = (view.leaf == UnsizedLeaf::Int) ||
                         std::all_of(args.begin(), args.end(),
                                     [](const Expr& a) { return a.data_only; });
  Expr e = mk_expr(Expr::FunApp, view, data_only, std::move(args));
  e.fn_lib = lib;
  e.name = std::move(name);
  return e;
}

Expr mk_unary(const char* fn, Expr a, UnsizedView v) {
  return mk_call(fn, {std::move(a)}, v);
}

Expr mk_bin(const char* fn, Expr a, Expr b, UnsizedView v) {
  return mk_call(fn, {std::move(a), std::move(b)}, v);
}

Expr mk_idx_single(Expr i) {
  const bool data_only = i.data_only;
  return mk_expr(Expr::IndexSingle, {}, data_only, {std::move(i)});
}

Expr mk_indexed(Expr base, std::vector<Expr> indices, UnsizedView v) {
  const bool data_only = base.data_only;
  std::vector<Expr> args;
  args.reserve(1 + indices.size());
  args.push_back(std::move(base));
  for (Expr& idx : indices) args.push_back(std::move(idx));
  return mk_expr(Expr::Indexed, v, data_only, std::move(args));
}

Expr mk_ternary(Expr cond, Expr t, Expr f, UnsizedView v) {
  const bool data_only = cond.data_only && t.data_only && f.data_only;
  return mk_expr(Expr::TernaryIf, v, data_only,
                 {std::move(cond), std::move(t), std::move(f)});
}

Expr mk_logic(Expr::Kind kind, Expr a, Expr b) {
  const bool data_only = a.data_only && b.data_only;
  return mk_expr(kind, kInt, data_only, {std::move(a), std::move(b)});
}

Stmt mk_stmt(Stmt::Kind kind) {
  Stmt s;
  s.kind = kind;
  return s;
}

Stmt mk_internal_stmt(const char* fn, std::vector<Expr> args) {
  Stmt s = mk_stmt(Stmt::NRFunApp);
  s.fn_lib = Expr::Lib::Internal;
  s.fn_name = fn;
  s.fn_args = std::move(args);
  return s;
}

Stmt mk_fatal_error(const char* msg) {
  return mk_internal_stmt("FnFatalError", {mk_str(msg)});
}

Stmt mk_decl(std::string id, SizedType type, bool data_only,
             std::optional<Expr> init = std::nullopt) {
  Stmt s = mk_stmt(Stmt::Decl);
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
  Stmt s = mk_stmt(Stmt::Assignment);
  s.lhs = std::move(lhs);
  s.lhs_idx = std::move(idx);
  s.rhs = std::move(rhs);
  return s;
}

Stmt mk_block(std::vector<Stmt> body) {
  Stmt b = mk_stmt(Stmt::Block);
  b.body = std::move(body);
  return b;
}

Stmt mk_for(std::string var, Expr lo, Expr hi, std::vector<Stmt> body) {
  Stmt f = mk_stmt(Stmt::For);
  f.loopvar = std::move(var);
  f.lower = std::move(lo);
  f.upper = std::move(hi);
  f.body.push_back(mk_block(std::move(body)));
  return f;
}

Stmt mk_if(Expr cond, std::vector<Stmt> then_b, std::vector<Stmt> else_b = {}) {
  Stmt s = mk_stmt(Stmt::IfElse);
  s.cond = std::move(cond);
  s.body.push_back(mk_block(std::move(then_b)));
  if (!else_b.empty()) s.body.push_back(mk_block(std::move(else_b)));
  return s;
}

Stmt mk_write_param(Expr value, std::optional<Transform> tr = {}) {
  Stmt s = mk_internal_stmt("FnWriteParam", {std::move(value)});
  s.write_transform = std::move(tr);
  return s;
}

bool is_componentwise_complex_fn(std::string_view name) {
  static constexpr std::string_view kFns[] = {
      "Transpose__",
      "rep_vector",
      "rep_row_vector",
      "rep_matrix",
      "rep_array",
      "diag_matrix",
      "diagonal",
      "append_row",
      "append_col",
      "append_array",
      "head",
      "tail",
      "segment",
      "reverse",
      "row",
      "col",
      "sub_row",
      "sub_col",
      "block",
      "to_vector",
      "to_row_vector",
      "to_matrix",
      "to_array_1d",
      "to_array_2d",
      "to_vector_array",
      "to_row_vector_array",
      "sum",
      "cumulative_sum",
      "mean",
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

  Pair declare_pair(const char* tag, SizedType st, UnsizedView rv,
                    bool data_only, std::vector<Stmt>& out,
                    std::optional<Pair> init = std::nullopt) {
    std::string r = fresh(tag), i = fresh(tag);
    out.push_back(mk_decl(
        r, st, data_only,
        init ? std::optional<Expr>(std::move(init->re)) : std::nullopt));
    out.push_back(mk_decl(
        i, std::move(st), data_only,
        init ? std::optional<Expr>(std::move(init->im)) : std::nullopt));
    return {mk_var(std::move(r), rv, data_only),
            mk_var(std::move(i), rv, data_only)};
  }

  Pair alloc_pair(const char* tag, UnsizedView rv, bool data_only,
                  std::vector<Stmt>& out,
                  std::optional<Pair> init = std::nullopt) {
    return declare_pair(tag, detail::unsized_declaration(rv, ""), rv, data_only,
                        out, std::move(init));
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
                                    : mk_bin("Plus__", e, mk_real(0.0), kReal);
    Expr eb = bind_temp(e, out);
    return emit_elementwise_real(
        {eb.unsized.depth, UnsizedLeaf::Real}, eb, out,
        [&](const std::vector<Expr>& idx, std::vector<Stmt>&) {
          return mk_bin("Plus__", mk_indexed(eb, idx, kInt), mk_real(0.0),
                        kReal);
        });
  }

  std::vector<Expr> expr_extents(const Expr& x, std::vector<Stmt>& out) {
    if (x.unsized.depth == 0) {
      if (x.unsized.leaf == UnsizedLeaf::Vector)
        return {mk_unary("rows", x, kInt)};
      if (x.unsized.leaf == UnsizedLeaf::RowVector)
        return {mk_unary("cols", x, kInt)};
      if (x.unsized.leaf == UnsizedLeaf::Matrix)
        return {mk_unary("rows", x, kInt), mk_unary("cols", x, kInt)};
      return {};
    }
    // Stan Math dims() recurses into x[0], so an empty outer array dimension
    // truncates the returned array (e.g. array[0] row_vector[2] -> {0},
    // array[2, 0] row_vector[2] -> {2, 0}). Guard every read against size(d)
    // and return 0 past the truncation point.
    Expr d =
        bind_temp(mk_unary("dims", x, UnsizedView{1, UnsizedLeaf::Int}), out);
    Expr dlen = bind_temp(mk_unary("size", d, kInt), out);
    auto at = [&](size_t k1) {
      Expr k = mk_int(static_cast<long>(k1));
      return mk_ternary(mk_bin("Leq__", k, dlen, kInt),
                        mk_indexed(d, {mk_idx_single(k)}, kInt), mk_int(0),
                        kInt);
    };
    const size_t ad = static_cast<size_t>(x.unsized.depth);
    std::vector<Expr> dims;
    for (size_t k = 1; k <= ad; ++k) dims.push_back(at(k));
    // Stan Math dims() emits {rows, cols} for every Eigen leaf:
    // vector -> {n, 1}, row_vector -> {1, n}, matrix -> {r, c}.
    if (x.unsized.leaf == UnsizedLeaf::Vector) {
      dims.push_back(at(ad + 1));
    } else if (x.unsized.leaf == UnsizedLeaf::RowVector) {
      dims.push_back(at(ad + 2));
    } else if (x.unsized.leaf == UnsizedLeaf::Matrix) {
      dims.push_back(at(ad + 1));
      dims.push_back(at(ad + 2));
    }
    return dims;
  }

  Expr broadcast_scalar(const Expr& s, UnsizedView target_view,
                        const Expr& donor, std::vector<Stmt>& out) {
    if (is_scalar_real(target_view)) return s;
    std::vector<Expr> dims = expr_extents(donor, out);
    const size_t ad = target_view.depth;
    Expr val = s;
    if (target_view.leaf == UnsizedLeaf::Vector)
      val = mk_call("rep_vector", {val, dims[ad]}, {0, UnsizedLeaf::Vector});
    else if (target_view.leaf == UnsizedLeaf::RowVector)
      val = mk_call("rep_row_vector", {val, dims[ad]},
                    {0, UnsizedLeaf::RowVector});
    else if (target_view.leaf == UnsizedLeaf::Matrix)
      val = mk_call("rep_matrix", {val, dims[ad], dims[ad + 1]},
                    {0, UnsizedLeaf::Matrix});
    if (ad == 0) return val;
    // Stan's rep_array takes at most 3 dimension arguments per call; nest
    // calls from innermost to outermost for higher-rank arrays (ranks 4..7).
    UnsizedView cur_view{0, target_view.leaf};
    size_t pos = ad;
    while (pos > 0) {
      const size_t chunk = std::min<size_t>(3, pos);
      pos -= chunk;
      cur_view.depth = static_cast<uint8_t>(cur_view.depth + chunk);
      std::vector<Expr> args = {std::move(val)};
      args.insert(args.end(), dims.begin() + static_cast<ptrdiff_t>(pos),
                  dims.begin() + static_cast<ptrdiff_t>(pos + chunk));
      val = mk_call("rep_array", std::move(args), cur_view);
    }
    return val;
  }

  Expr zero_like(const Expr& donor, std::vector<Stmt>& out) {
    UnsizedView rv = to_real_view(donor.unsized);
    if (rv.leaf == UnsizedLeaf::Int) rv.leaf = UnsizedLeaf::Real;
    return broadcast_scalar(mk_real(0.0), rv, donor, out);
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
    std::vector<Expr> dims = expr_extents(donor, out);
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
    std::vector<Expr> dims = expr_extents(donor, out);
    Pair dst = declare_pair("c", sized_type_for(rv, dims), rv, data_only, out);
    std::vector<Expr> idx;
    emit_index_loops(
        dims, 0, idx, out,
        [&](const std::vector<Expr>& cur, std::vector<Stmt>& body) {
          assign_pair(dst, fn(cur, body), body, cur);
        });
    return dst;
  }

  void emit_same_shape_check(const Expr& a, const Expr& b,
                             std::vector<Stmt>& out) {
    if (is_scalar_num(a) || is_scalar_num(b)) return;
    std::vector<Expr> da = expr_extents(a, out), db = expr_extents(b, out);
    for (size_t k = 0; k < da.size() && k < db.size(); ++k)
      out.push_back(
          mk_if(mk_bin("NEquals__", da[k], db[k], kInt),
                {mk_fatal_error("complex container dimensions do not match")}));
  }

  template <typename ScalarFn>
  Pair lift_binary_pair(const Pair& a, const Pair& b, UnsizedView rv,
                        std::vector<Stmt>& out, ScalarFn&& fn) {
    if (is_scalar_real(rv)) return fn(a, b, out);
    Pair ab = bind_pair(a, out), bb = bind_pair(b, out);
    emit_same_shape_check(ab.re, bb.re, out);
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

  // ---- Native pure-double complex linalg kernel dispatch -------------------

  Expr call_cx_linalg(int kind, int variant, std::vector<Expr> real_args,
                      std::vector<Stmt>& out) {
    std::vector<Expr> args;
    args.reserve(2 + real_args.size());
    args.push_back(mk_int(kind));
    args.push_back(mk_int(variant));
    for (Expr& a : real_args) args.push_back(std::move(a));
    return force_bind(mk_call("FnComplexLinalg", std::move(args),
                              {0, UnsizedLeaf::Vector}, Expr::Lib::Internal),
                      out);
  }

  Expr slice_cx_mat(const Expr& packed, Expr off1, Expr len, Expr r, Expr c) {
    return mk_call(
        "to_matrix",
        {mk_call("segment", {packed, std::move(off1), std::move(len)},
                 {0, UnsizedLeaf::Vector}),
         std::move(r), std::move(c)},
        {0, UnsizedLeaf::Matrix});
  }

  Expr slice_cx_vec(const Expr& packed, Expr off1, Expr len) {
    return mk_call("segment", {packed, std::move(off1), std::move(len)},
                   {0, UnsizedLeaf::Vector});
  }

  Expr slice_cx_rv(const Expr& packed, Expr off1, Expr len) {
    return mk_call(
        "to_row_vector",
        {mk_call("segment", {packed, std::move(off1), std::move(len)},
                 {0, UnsizedLeaf::Vector})},
        {0, UnsizedLeaf::RowVector});
  }

  Expr zero_mat_expr(Expr r, Expr c) {
    return mk_call("rep_matrix", {mk_real(0.0), std::move(r), std::move(c)},
                   {0, UnsizedLeaf::Matrix});
  }

  Expr zero_vec_expr(Expr n) {
    return mk_call("rep_vector", {mk_real(0.0), std::move(n)},
                   {0, UnsizedLeaf::Vector});
  }

  Expr zero_rv_expr(Expr n) {
    return mk_call("rep_row_vector", {mk_real(0.0), std::move(n)},
                   {0, UnsizedLeaf::RowVector});
  }

  void assign_expr_target(const Expr& tgt, Expr val, std::vector<Stmt>& out) {
    std::vector<const Expr*> levels;
    const Expr* cur = &tgt;
    while (cur->kind == Expr::Indexed) {
      if (cur->args.empty())
        throw CompileError("unsupported tuple assignment target in complex call");
      levels.push_back(cur);
      cur = &cur->args[0];
    }
    if (cur->kind != Expr::Var)
      throw CompileError("unsupported tuple assignment target in complex call");
    std::vector<Expr> idxs;
    for (auto it = levels.rbegin(); it != levels.rend(); ++it)
      for (size_t k = 1; k < (*it)->args.size(); ++k)
        idxs.push_back((*it)->args[k]);
    out.push_back(mk_assign(cur->name, std::move(idxs), std::move(val)));
  }

  Pair emit_cx_mdivide_right(const Expr& b_expr, const Expr& a_expr,
                             UnsizedView rv, std::vector<Stmt>& out) {
    const bool b_cx = is_complex_expr(b_expr);
    const bool a_cx = is_complex_expr(a_expr);
    const int variant = (b_cx ? 1 : 0) | (a_cx ? 2 : 0);
    Pair ab = bind_pair(desugar_complex_expr(b_expr, out), out);
    Pair bb = bind_pair(desugar_complex_expr(a_expr, out), out);
    const bool data = ab.re.data_only && (!b_cx || ab.im.data_only) &&
                      bb.re.data_only && (!a_cx || bb.im.data_only);
    const bool is_rv = rv.leaf == UnsizedLeaf::RowVector;
    Expr br = is_rv ? mk_int(1) : bind_temp(mk_unary("rows", ab.re, kInt), out);
    Expr bc = bind_temp(mk_unary("cols", ab.re, kInt), out);
    Expr ar = bind_temp(mk_unary("rows", bb.re, kInt), out);
    Expr ac = bind_temp(mk_unary("cols", bb.re, kInt), out);
    // Validate square A and cols(b) == rows(A) before empty shortcuts.
    out.push_back(
        mk_if(mk_logic(Expr::EOr, mk_bin("NEquals__", ar, ac, kInt),
                       mk_bin("NEquals__", bc, ar, kInt)),
              {mk_fatal_error(
                  "mdivide_right: incompatible matrix dimensions for complex "
                  "division")}));
    Expr len = is_rv ? bc : bind_temp(mk_bin("Times__", br, bc, kInt), out);
    Pair res =
        declare_pair("d",
                     sized_type_for(rv, is_rv ? std::vector<Expr>{bc}
                                              : std::vector<Expr>{br, bc}),
                     rv, data, out);
    std::vector<Stmt> b_empty, b_solve;
    assign_pair(res,
                is_rv ? Pair{zero_rv_expr(bc), zero_rv_expr(bc)}
                      : Pair{zero_mat_expr(br, bc), zero_mat_expr(br, bc)},
                b_empty);
    Expr p = call_cx_linalg(
        1, variant, {ab.re, b_cx ? ab.im : ab.re, bb.re, a_cx ? bb.im : bb.re},
        b_solve);
    Expr off_im = mk_bin("Plus__", len, mk_int(1), kInt);
    Pair sliced = is_rv ? Pair{slice_cx_rv(p, mk_int(1), len),
                               slice_cx_rv(p, off_im, len)}
                        : Pair{slice_cx_mat(p, mk_int(1), len, br, bc),
                               slice_cx_mat(p, off_im, len, br, bc)};
    assign_pair(res, std::move(sliced), b_solve);
    out.push_back(mk_if(mk_bin("Equals__", len, mk_int(0), kInt),
                        std::move(b_empty), std::move(b_solve)));
    return res;
  }

  Pair emit_cx_fft(int variant, const Expr& x_expr, UnsizedView rv,
                   std::vector<Stmt>& out) {
    const bool is_2d = (variant >= 2);
    Pair x = bind_pair(desugar_complex_expr(x_expr, out), out);
    const bool data = x.re.data_only && x.im.data_only;
    Expr r = bind_temp(mk_unary("rows", x.re, kInt), out);
    Expr c = is_2d ? bind_temp(mk_unary("cols", x.re, kInt), out) : mk_int(1);
    Expr len = is_2d ? bind_temp(mk_bin("Times__", r, c, kInt), out) : r;
    Pair res = declare_pair("ff",
                            sized_type_for(rv, is_2d ? std::vector<Expr>{r, c}
                                                     : std::vector<Expr>{r}),
                            rv, data, out);
    std::vector<Stmt> b_empty, b_solve;
    assign_pair(res,
                is_2d ? Pair{zero_mat_expr(r, c), zero_mat_expr(r, c)}
                      : Pair{zero_vec_expr(r), zero_vec_expr(r)},
                b_empty);
    Expr p = call_cx_linalg(0, variant, {x.re, x.im}, b_solve);
    Expr off_im = mk_bin("Plus__", len, mk_int(1), kInt);
    Pair sliced = is_2d ? Pair{slice_cx_mat(p, mk_int(1), len, r, c),
                               slice_cx_mat(p, off_im, len, r, c)}
                        : Pair{slice_cx_vec(p, mk_int(1), len),
                               slice_cx_vec(p, off_im, len)};
    assign_pair(res, std::move(sliced), b_solve);
    out.push_back(mk_if(mk_bin("Equals__", len, mk_int(0), kInt),
                        std::move(b_empty), std::move(b_solve)));
    return res;
  }

  Pair emit_cx_sylvester_pairs(Pair a, Pair b, Pair c, UnsizedView rv,
                               std::vector<Stmt>& out,
                               const char* err_prefix = "solve_sylvester") {
    const bool data = a.re.data_only && a.im.data_only && b.re.data_only &&
                      b.im.data_only && c.re.data_only && c.im.data_only;
    Expr ar = bind_temp(mk_unary("rows", a.re, kInt), out);
    Expr ac = bind_temp(mk_unary("cols", a.re, kInt), out);
    Expr br = bind_temp(mk_unary("rows", b.re, kInt), out);
    Expr bc = bind_temp(mk_unary("cols", b.re, kInt), out);
    Expr cr = bind_temp(mk_unary("rows", c.re, kInt), out);
    Expr cc = bind_temp(mk_unary("cols", c.re, kInt), out);
    Expr bad = mk_logic(Expr::EOr,
                        mk_logic(Expr::EOr, mk_bin("NEquals__", ar, ac, kInt),
                                 mk_bin("NEquals__", br, bc, kInt)),
                        mk_logic(Expr::EOr, mk_bin("NEquals__", cr, ar, kInt),
                                 mk_bin("NEquals__", cc, br, kInt)));
    const std::string err_msg =
        std::string(err_prefix) + ": incompatible matrix dimensions";
    out.push_back(mk_if(std::move(bad), {mk_fatal_error(err_msg.c_str())}));
    Expr len = bind_temp(mk_bin("Times__", cr, cc, kInt), out);
    Pair res = declare_pair("sy", sized_type_for(rv, {cr, cc}), rv, data, out);
    std::vector<Stmt> b_empty, b_solve;
    assign_pair(res, {zero_mat_expr(cr, cc), zero_mat_expr(cr, cc)}, b_empty);
    Expr p =
        call_cx_linalg(2, 0, {a.re, a.im, b.re, b.im, c.re, c.im}, b_solve);
    Expr off_im = mk_bin("Plus__", len, mk_int(1), kInt);
    assign_pair(res,
                {slice_cx_mat(p, mk_int(1), len, cr, cc),
                 slice_cx_mat(p, off_im, len, cr, cc)},
                b_solve);
    out.push_back(mk_if(mk_bin("Equals__", len, mk_int(0), kInt),
                        std::move(b_empty), std::move(b_solve)));
    return res;
  }

  Pair emit_cx_sylvester(const Expr& a_expr, const Expr& b_expr,
                         const Expr& c_expr, UnsizedView rv,
                         std::vector<Stmt>& out) {
    Pair a = bind_pair(desugar_complex_expr(a_expr, out), out);
    Pair b = bind_pair(desugar_complex_expr(b_expr, out), out);
    Pair c = bind_pair(desugar_complex_expr(c_expr, out), out);
    return emit_cx_sylvester_pairs(std::move(a), std::move(b), std::move(c), rv,
                                   out);
  }

  Pair emit_cx_decomp_single(int kind, int mode, const Expr& m_expr,
                             UnsizedView rv, std::vector<Stmt>& out) {
    // Only Schur (kind=3) and Eigen (kind=4) honor kDecompInputReal (bit 2).
    const bool in_real = (kind == 3 || kind == 4) && !is_complex_expr(m_expr);
    const int variant = mode | (in_real ? 4 : 0);
    Pair x = bind_pair(desugar_complex_expr(m_expr, out), out);
    const bool data = x.re.data_only && (in_real || x.im.data_only);
    Expr r = bind_temp(mk_unary("rows", x.re, kInt), out);
    Expr c = bind_temp(mk_unary("cols", x.re, kInt), out);
    Expr empty =
        bind_temp(mk_logic(Expr::EOr, mk_bin("Equals__", r, mk_int(0), kInt),
                           mk_bin("Equals__", c, mk_int(0), kInt)),
                  out);
    out.push_back(mk_if(
        mk_logic(Expr::EAnd, mk_unary("PNot__", empty, kInt),
                 mk_bin("NEquals__", r, c, kInt)),
        {mk_fatal_error("complex decomposition: matrix must be square")}));
    const bool is_vec = (rv.leaf == UnsizedLeaf::Vector);
    const bool preserve_rect_empty = (kind == 3);
    Expr out_r =
        preserve_rect_empty ? r : mk_ternary(empty, mk_int(0), r, kInt);
    Expr out_c =
        preserve_rect_empty ? c : mk_ternary(empty, mk_int(0), c, kInt);
    Pair res = declare_pair(
        "dc",
        sized_type_for(rv, is_vec ? std::vector<Expr>{out_r}
                                  : std::vector<Expr>{out_r, out_c}),
        rv, data, out);
    std::vector<Stmt> b_empty, b_solve;
    assign_pair(
        res,
        is_vec ? Pair{zero_vec_expr(mk_int(0)), zero_vec_expr(mk_int(0))}
               : Pair{zero_mat_expr(out_r, out_c), zero_mat_expr(out_r, out_c)},
        b_empty);
    Expr p =
        call_cx_linalg(kind, variant, {x.re, in_real ? x.re : x.im}, b_solve);
    Expr len = is_vec ? r : bind_temp(mk_bin("Times__", r, r, kInt), b_solve);
    Expr off_im = mk_bin("Plus__", len, mk_int(1), kInt);
    Pair sliced = is_vec ? Pair{slice_cx_vec(p, mk_int(1), len),
                                slice_cx_vec(p, off_im, len)}
                         : Pair{slice_cx_mat(p, mk_int(1), len, r, r),
                                slice_cx_mat(p, off_im, len, r, r)};
    assign_pair(res, std::move(sliced), b_solve);
    out.push_back(mk_if(empty, std::move(b_empty), std::move(b_solve)));
    return res;
  }

  Pair emit_cx_svd_uv(int mode, const Expr& m_expr, UnsizedView rv,
                      std::vector<Stmt>& out) {
    const bool is_u = (mode == 2);
    Pair x = bind_pair(desugar_complex_expr(m_expr, out), out);
    const bool data = x.re.data_only && x.im.data_only;
    Expr m = bind_temp(mk_unary("rows", x.re, kInt), out);
    Expr n = bind_temp(mk_unary("cols", x.re, kInt), out);
    Expr empty =
        bind_temp(mk_logic(Expr::EOr, mk_bin("Equals__", m, mk_int(0), kInt),
                           mk_bin("Equals__", n, mk_int(0), kInt)),
                  out);
    Expr k =
        bind_temp(mk_ternary(mk_bin("Less__", m, n, kInt), m, n, kInt), out);
    Expr rows_out = mk_ternary(empty, mk_int(0), is_u ? m : n, kInt);
    Expr cols_out = mk_ternary(empty, mk_int(0), k, kInt);
    Pair res = declare_pair("sv", sized_type_for(rv, {rows_out, cols_out}), rv,
                            data, out);
    std::vector<Stmt> b_empty, b_solve;
    assign_pair(res,
                {zero_mat_expr(mk_int(0), mk_int(0)),
                 zero_mat_expr(mk_int(0), mk_int(0))},
                b_empty);
    Expr p = call_cx_linalg(6, mode, {x.re, x.im}, b_solve);
    Expr len = bind_temp(mk_bin("Times__", is_u ? m : n, k, kInt), b_solve);
    Expr off_im = mk_bin("Plus__", len, mk_int(1), kInt);
    assign_pair(res,
                {slice_cx_mat(p, mk_int(1), len, is_u ? m : n, k),
                 slice_cx_mat(p, off_im, len, is_u ? m : n, k)},
                b_solve);
    out.push_back(mk_if(empty, std::move(b_empty), std::move(b_solve)));
    return res;
  }

  // ---- Native C99/Kahan complex scalar kernel dispatch ---------------------

  Pair call_cx_scalar(ComplexScalarOp op, std::vector<Expr> real_args,
                      std::vector<Stmt>& out) {
    std::vector<Expr> args;
    args.reserve(1 + real_args.size());
    args.push_back(mk_int(static_cast<long>(op)));
    for (Expr& a : real_args) args.push_back(std::move(a));
    Expr vec =
        force_bind(mk_call("FnComplexScalar", std::move(args),
                           {0, UnsizedLeaf::Vector}, Expr::Lib::Internal),
                   out);
    return {mk_indexed(vec, {mk_idx_single(mk_int(1))}, kReal),
            mk_indexed(vec, {mk_idx_single(mk_int(2))}, kReal)};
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

  Pair lift_cx_scalar_binop(ComplexScalarOp op, const Pair& a, const Pair& b,
                            UnsizedView rv, std::vector<Stmt>& out) {
    return lift_binary_pair(
        a, b, rv, out,
        [op, this](const Pair& x, const Pair& y, std::vector<Stmt>& body) {
          return call_cx_scalar(op, {x.re, x.im, y.re, y.im}, body);
        });
  }

  // ---- Complex expression desugaring ---------------------------------------

  Pair desugar_complex_expr(const Expr& e, std::vector<Stmt>& out) {
    if (!is_complex_expr(e)) {
      Expr rb = bind_temp(promote_to_real(desugar_real_expr(e, out), out), out);
      return {rb, zero_like(rb, out)};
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

    auto normalize_cx_fn = [&](const std::string& name) -> std::string {
      if (e.fn_lib != Expr::Lib::StanLib) return name;
      if (e.args.size() == 1) {
        if (name == "plus") return "PPlus__";
        if (name == "minus") return "PMinus__";
        if (name == "transpose") return "Transpose__";
      } else if (e.args.size() == 2) {
        if (name == "add") return "Plus__";
        if (name == "subtract") return "Minus__";
        if (name == "multiply") return "Times__";
        if (name == "divide") return "Divide__";
        if (name == "elt_multiply") return "EltTimes__";
        if (name == "elt_divide") return "EltDivide__";
      }
      return name;
    };
    const std::string fn = normalize_cx_fn(e.name);
    if (fn == "to_complex") {
      if (e.args.empty()) return {mk_real(0.0), mk_real(0.0)};
      if (e.args.size() == 1) return desugar_complex_expr(e.args[0], out);
      if (e.args.size() == 2) {
        Expr r = promote_to_real(desugar_real_expr(e.args[0], out), out);
        Expr i = promote_to_real(desugar_real_expr(e.args[1], out), out);
        const bool sr = is_scalar_num(r), si = is_scalar_num(i);
        if (sr && si) return {std::move(r), std::move(i)};
        if (sr) {
          Expr ib = bind_temp(i, out);
          return {broadcast_scalar(r, rv, ib, out), ib};
        }
        Expr rb = bind_temp(r, out);
        if (si) return {rb, broadcast_scalar(i, rv, rb, out)};
        Expr ib = bind_temp(i, out);
        emit_same_shape_check(rb, ib, out);
        return {std::move(rb), std::move(ib)};
      }
    }
    if (fn == "polar" && e.args.size() == 2) {
      Expr r = bind_temp(
          promote_to_real(desugar_real_expr(e.args[0], out), out), out);
      Expr th = bind_temp(
          promote_to_real(desugar_real_expr(e.args[1], out), out), out);
      out.push_back(mk_if(
          mk_bin("Less__", r, mk_real(0.0), kInt),
          {mk_internal_stmt("FnReject", {mk_str("polar: magnitude must be "
                                                "non-negative")})}));
      return {mk_bin("Times__", r, mk_unary("cos", th, kReal), kReal),
              mk_bin("Times__", std::move(r),
                     mk_unary("sin", std::move(th), kReal), kReal)};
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

    if (fn == "Divide__" && e.args.size() == 2) {
      // Complex matrix right-division A * B^{-1} (matrix/matrix or
      // row_vector/matrix) via OP_COMPLEX_MDIVIDE_RIGHT.
      const UnsizedView av = to_real_view(e.args[0].unsized);
      const UnsizedView bv = to_real_view(e.args[1].unsized);
      const bool a_scalar = av.depth == 0 && (av.leaf == UnsizedLeaf::Real ||
                                              av.leaf == UnsizedLeaf::Int);
      if (!a_scalar && bv.depth == 0 && bv.leaf == UnsizedLeaf::Matrix) {
        return emit_cx_mdivide_right(e.args[0], e.args[1], rv, out);
      }
      Pair a = desugar_complex_expr(e.args[0], out);
      Pair b = desugar_complex_expr(e.args[1], out);
      return lift_cx_scalar_binop(ComplexScalarOp::Div, a, b, rv, out);
    }

    if (e.fn_lib == Expr::Lib::StanLib && fn == "mdivide_right" &&
        e.args.size() == 2) {
      return emit_cx_mdivide_right(e.args[0], e.args[1], rv, out);
    }
    if (e.fn_lib == Expr::Lib::StanLib && fn == "solve_sylvester" &&
        e.args.size() == 3) {
      return emit_cx_sylvester(e.args[0], e.args[1], e.args[2], rv, out);
    }
    if (e.fn_lib == Expr::Lib::StanLib && e.args.size() == 1) {
      if (fn == "fft") return emit_cx_fft(0, e.args[0], rv, out);
      if (fn == "inv_fft") return emit_cx_fft(1, e.args[0], rv, out);
      if (fn == "fft2") return emit_cx_fft(2, e.args[0], rv, out);
      if (fn == "inv_fft2") return emit_cx_fft(3, e.args[0], rv, out);
      if (fn == "complex_schur_decompose_t")
        return emit_cx_decomp_single(3, 1, e.args[0], rv, out);
      if (fn == "complex_schur_decompose_u")
        return emit_cx_decomp_single(3, 2, e.args[0], rv, out);
      if (fn == "eigenvalues")
        return emit_cx_decomp_single(4, 1, e.args[0], rv, out);
      if (fn == "eigenvectors")
        return emit_cx_decomp_single(4, 2, e.args[0], rv, out);
      if (fn == "eigenvalues_sym" && is_complex_expr(e.args[0]))
        return emit_cx_decomp_single(5, 1, e.args[0], rv, out);
      if (fn == "eigenvectors_sym" && is_complex_expr(e.args[0]))
        return emit_cx_decomp_single(5, 2, e.args[0], rv, out);
      if (fn == "svd_U" && is_complex_expr(e.args[0]))
        return emit_cx_svd_uv(2, e.args[0], rv, out);
      if (fn == "svd_V" && is_complex_expr(e.args[0]))
        return emit_cx_svd_uv(3, e.args[0], rv, out);
    }

    if (e.args.size() == 2 &&
        (fn == "EltDivide__" || fn == "Pow__" || fn == "pow")) {
      Pair a = desugar_complex_expr(e.args[0], out);
      Pair b = desugar_complex_expr(e.args[1], out);
      return lift_cx_scalar_binop(
          fn == "EltDivide__" ? ComplexScalarOp::Div : ComplexScalarOp::Pow, a,
          b, rv, out);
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
          expr_extents(x.re, out), 0, idx, out,
          [&](const std::vector<Expr>& cur, std::vector<Stmt>& body) {
            Pair next = complex_bilinear(
                "Times__", acc, {elem_at(x.re, cur), elem_at(x.im, cur)}, kReal,
                false, body);
            assign_pair(acc, bind_pair(next, body), body);
          });
      return acc;
    }

    if (e.args.size() == 1) {
      auto map_unary = [&](bool allow_eigen, auto&& fn_pair) {
        Pair z = desugar_complex_expr(e.args[0], out);
        if (is_scalar_real(rv) || (allow_eigen && is_eigen_real_view(rv)))
          return fn_pair(z, rv, out);
        Pair zb = bind_pair(z, out);
        return emit_elementwise_pair(
            rv, zb.re, zb.re.data_only && zb.im.data_only, out,
            [&](const std::vector<Expr>& idx, std::vector<Stmt>& body) {
              return fn_pair({elem_at(zb.re, idx), elem_at(zb.im, idx)}, kReal,
                             body);
            });
      };
      if (fn == "conj" || fn == "PMinus__")
        return map_unary(
            true, [&](const Pair& s, UnsizedView v, std::vector<Stmt>&) {
              return Pair{fn == "conj" ? s.re : mk_unary("PMinus__", s.re, v),
                          mk_unary("PMinus__", s.im, v)};
            });
      if (auto op = unary_complex_kernel_op(fn))
        return map_unary(
            false, [&](const Pair& s, UnsizedView, std::vector<Stmt>& body) {
              return call_cx_scalar(*op, {s.re, s.im}, body);
            });
    }

    if (e.fn_lib == Expr::Lib::StanLib && fn == "dot_self" &&
        e.args.size() == 1) {
      Pair z = desugar_complex_expr(e.args[0], out);
      if (is_scalar_real(to_real_view(e.args[0].unsized)))
        return complex_bilinear("Times__", z, z, kReal, false, out);
      // Stan Math dot_self(complex container) is Hermitian squaredNorm():
      // sum(|z_i|^2), NOT sum(z_i^2). Real-coord pullback is (2*Re, 2*Im).
      Pair p = bind_pair(z, out);
      Expr re = mk_bin("Plus__", mk_unary("dot_self", p.re, kReal),
                       mk_unary("dot_self", p.im, kReal), kReal);
      return {std::move(re), mk_real(0.0)};
    }

    if (e.fn_lib == Expr::Lib::StanLib &&
        (fn == "columns_dot_self" || fn == "rows_dot_self") &&
        e.args.size() == 1) {
      const bool by_col = (fn == "columns_dot_self");
      Pair p = bind_pair(desugar_complex_expr(e.args[0], out), out);
      Expr re = bind_temp(mk_bin("Plus__", mk_unary(fn.c_str(), p.re, rv),
                                 mk_unary(fn.c_str(), p.im, rv), rv),
                          out);
      Expr im =
          mk_call(by_col ? "rep_row_vector" : "rep_vector",
                  {mk_real(0.0), mk_unary(by_col ? "cols" : "rows", re, kInt)},
                  rv, Expr::Lib::StanLib);
      return {std::move(re), std::move(im)};
    }

    if (e.fn_lib == Expr::Lib::StanLib && fn == "add_diag" &&
        e.args.size() == 2) {
      const bool m_cx = is_complex_expr(e.args[0]);
      const bool a_cx = is_complex_expr(e.args[1]);
      if (m_cx) {
        Pair mp = bind_pair(desugar_complex_expr(e.args[0], out), out);
        if (a_cx) {
          Pair ap = bind_pair(desugar_complex_expr(e.args[1], out), out);
          return {mk_bin("add_diag", mp.re, ap.re, rv),
                  mk_bin("add_diag", mp.im, ap.im, rv)};
        }
        Expr a = bind_temp(desugar_real_expr(e.args[1], out), out);
        return {mk_bin("add_diag", mp.re, a, rv), std::move(mp.im)};
      }
      Expr m = bind_temp(desugar_real_expr(e.args[0], out), out);
      Pair ap = bind_pair(desugar_complex_expr(e.args[1], out), out);
      Expr im0 = mk_call(
          "rep_matrix",
          {mk_real(0.0), mk_unary("rows", m, kInt), mk_unary("cols", m, kInt)},
          rv, Expr::Lib::StanLib);
      return {mk_bin("add_diag", m, ap.re, rv),
              mk_bin("add_diag", im0, ap.im, rv)};
    }

    if (e.fn_lib == Expr::Lib::StanLib && fn == "symmetrize_from_lower_tri" &&
        e.args.size() == 1) {
      Pair p = bind_pair(desugar_complex_expr(e.args[0], out), out);
      Expr re_out =
          bind_temp(mk_unary("symmetrize_from_lower_tri", p.re, rv), out);
      Expr im_out = force_bind(p.im, out);
      const std::string cv = fresh("sc"), rv_id = fresh("sr");
      Expr n = mk_unary("rows", re_out, kInt);
      Expr c_var = mk_var(cv, kInt, true);
      Expr r_var = mk_var(rv_id, kInt, true);
      // Match Eigen::selfadjointView<Lower>(): upper(c,r) = conj(lower(r,c)),
      // diagonal(r,r) copied as-is.
      Expr neg_low = mk_unary(
          "PMinus__",
          elem_at(p.im, {mk_idx_single(r_var), mk_idx_single(c_var)}), kReal);
      Stmt inner = mk_for(
          rv_id, mk_bin("Plus__", c_var, mk_int(1), kInt), n,
          {mk_assign(im_out.name, {mk_idx_single(c_var), mk_idx_single(r_var)},
                     std::move(neg_low))});
      out.push_back(mk_for(cv, mk_int(1), n, {std::move(inner)}));
      return {std::move(re_out), std::move(im_out)};
    }

    if (e.fn_lib == Expr::Lib::StanLib && fn == "solve_lyapunov" &&
        e.args.size() == 2) {
      if (is_complex_expr(e.args[0]) || is_complex_expr(e.args[1])) {
        // Stan Math defines complex solve_lyapunov(A, C) as A X + X A^H = C,
        // i.e. solve_sylvester(A, A^H, C). Evaluate a and c once left-to-right.
        Pair a = bind_pair(desugar_complex_expr(e.args[0], out), out);
        Pair c = bind_pair(desugar_complex_expr(e.args[1], out), out);
        UnsizedView mv = to_real_view(rv);
        Pair b = bind_pair(
            {mk_unary("Transpose__", a.re, mv),
             mk_unary("PMinus__", mk_unary("Transpose__", a.im, mv), mv)},
            out);
        return emit_cx_sylvester_pairs(std::move(a), std::move(b), std::move(c),
                                       rv, out, "solve_lyapunov");
      }
      Expr a = desugar_real_expr(e.args[0], out);
      Expr c = desugar_real_expr(e.args[1], out);
      Expr x = bind_temp(mk_call("solve_lyapunov", {std::move(a), std::move(c)},
                                 rv, Expr::Lib::StanLib),
                         out);
      Expr im = mk_call(
          "rep_matrix",
          {mk_real(0.0), mk_unary("rows", x, kInt), mk_unary("cols", x, kInt)},
          rv, Expr::Lib::StanLib);
      return {std::move(x), std::move(im)};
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
        rb.push_back(mk_assign(
            id, {}, mk_bin("NEquals__", std::move(rhs), mk_int(0), kInt)));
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
      // Real solve_lyapunov(A, C) yields a real matrix with zero imaginary
      // part; unwrap directly so get_real(solve_lyapunov(A, -Q)) emits no
      // unused imaginary matrix.
      if (fn == "get_real") {
        const Expr* inner = &e.args[0];
        while (inner->kind == Expr::FunApp &&
               inner->fn_lib == Expr::Lib::Internal &&
               (inner->name == "FnDeepCopy" || inner->name == "FnToRef") &&
               inner->args.size() == 1)
          inner = &inner->args[0];
        if (inner->kind == Expr::FunApp &&
            inner->fn_lib == Expr::Lib::StanLib &&
            inner->name == "solve_lyapunov" && inner->args.size() == 2 &&
            !is_complex_expr(inner->args[0]) &&
            !is_complex_expr(inner->args[1])) {
          Expr a = desugar_real_expr(inner->args[0], out);
          Expr c = desugar_real_expr(inner->args[1], out);
          return mk_call("solve_lyapunov", {std::move(a), std::move(c)},
                         e.unsized, Expr::Lib::StanLib);
        }
      }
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
        if (fn == "abs") return mk_bin("hypot", s.re, s.im, kReal);
        if (fn == "arg")
          return call_cx_scalar(ComplexScalarOp::Arg, {s.re, s.im}, body).re;
        Pair p = bind_pair(s, body);
        return mk_bin("Plus__", mk_bin("Times__", p.re, p.re, kReal),
                      mk_bin("Times__", p.im, p.im, kReal), kReal);
      };
      if (is_scalar_real(e.unsized)) return eval(z, out);
      Pair zb = bind_pair(z, out);
      return emit_elementwise_real(
          e.unsized, zb.re, out,
          [&](const std::vector<Expr>& idx, std::vector<Stmt>& body) {
            return eval({elem_at(zb.re, idx), elem_at(zb.im, idx)}, body);
          });
    }

    if (e.fn_lib == Expr::Lib::StanLib && fn == "singular_values" &&
        e.args.size() == 1 && is_complex_expr(e.args[0])) {
      Pair x = bind_pair(desugar_complex_expr(e.args[0], out), out);
      const bool data = x.re.data_only && x.im.data_only;
      Expr m = bind_temp(mk_unary("rows", x.re, kInt), out);
      Expr n = bind_temp(mk_unary("cols", x.re, kInt), out);
      Expr empty =
          bind_temp(mk_logic(Expr::EOr, mk_bin("Equals__", m, mk_int(0), kInt),
                             mk_bin("Equals__", n, mk_int(0), kInt)),
                    out);
      Expr k =
          bind_temp(mk_ternary(mk_bin("Less__", m, n, kInt), m, n, kInt), out);
      std::string id = fresh("sv");
      out.push_back(
          mk_decl(id,
                  sized_type_for({0, UnsizedLeaf::Vector},
                                 {mk_ternary(empty, mk_int(0), k, kInt)}),
                  data));
      std::vector<Stmt> b_empty, b_solve;
      b_empty.push_back(mk_assign(id, {}, zero_vec_expr(mk_int(0))));
      Expr p = call_cx_linalg(6, 1, {x.re, x.im}, b_solve);
      b_solve.push_back(mk_assign(id, {}, std::move(p)));
      out.push_back(mk_if(empty, std::move(b_empty), std::move(b_solve)));
      return mk_var(std::move(id), {0, UnsizedLeaf::Vector}, data);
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
    std::vector<Expr> dims = expr_extents(p.re, out);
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
        } else if (const auto* tspec = mir::find_builtin_tuple(r.rhs.name);
                   r.rhs.fn_lib == Expr::Lib::StanLib &&
                   r.rhs.args.size() == 1 && tspec &&
                   tspec->complex_output_mask != 0 && r.rhs.name != "svd" &&
                   (r.rhs.name != "eigendecompose_sym" ||
                    is_complex_expr(r.rhs.args[0]))) {
          if (targets.size() != tspec->result_count * 2)
            throw CompileError(r.rhs.name + ": expected " +
                               std::to_string(tspec->result_count) +
                               " complex outputs");
          const int kind = r.rhs.name == "complex_schur_decompose"
                               ? 3
                               : (r.rhs.name == "eigendecompose" ? 4 : 5);
          const bool in_real =
              (kind == 3 || kind == 4) && !is_complex_expr(s.rhs.args[0]);
          const int variant = in_real ? 4 : 0;
          Pair x = bind_pair(desugar_complex_expr(s.rhs.args[0], out), out);
          Expr row_n = bind_temp(mk_unary("rows", x.re, kInt), out);
          Expr col_n = bind_temp(mk_unary("cols", x.re, kInt), out);
          Expr empty = bind_temp(
              mk_logic(Expr::EOr, mk_bin("Equals__", row_n, mk_int(0), kInt),
                       mk_bin("Equals__", col_n, mk_int(0), kInt)),
              out);
          out.push_back(
              mk_if(mk_logic(Expr::EAnd, mk_unary("PNot__", empty, kInt),
                             mk_bin("NEquals__", row_n, col_n, kInt)),
                    {mk_fatal_error(
                        "complex decomposition: matrix must be square")}));
          std::vector<Stmt> b_empty, b_solve;
          if (kind == 3) {
            assign_expr_target(targets[0], zero_mat_expr(row_n, col_n),
                               b_empty);
            assign_expr_target(targets[1], zero_mat_expr(row_n, col_n),
                               b_empty);
            assign_expr_target(targets[2], zero_mat_expr(row_n, col_n),
                               b_empty);
            assign_expr_target(targets[3], zero_mat_expr(row_n, col_n),
                               b_empty);
          } else {
            assign_expr_target(targets[0], zero_mat_expr(mk_int(0), mk_int(0)),
                               b_empty);
            assign_expr_target(targets[1], zero_mat_expr(mk_int(0), mk_int(0)),
                               b_empty);
            assign_expr_target(targets[2], zero_vec_expr(mk_int(0)), b_empty);
            assign_expr_target(targets[3], zero_vec_expr(mk_int(0)), b_empty);
          }
          Expr p = call_cx_linalg(kind, variant, {x.re, in_real ? x.re : x.im},
                                  b_solve);
          Expr nn = bind_temp(mk_bin("Times__", row_n, row_n, kInt), b_solve);
          assign_expr_target(targets[0],
                             slice_cx_mat(p, mk_int(1), nn, row_n, row_n),
                             b_solve);
          assign_expr_target(
              targets[1],
              slice_cx_mat(p, mk_bin("Plus__", nn, mk_int(1), kInt), nn, row_n,
                           row_n),
              b_solve);
          Expr off2 = mk_bin("Plus__", mk_bin("Times__", mk_int(2), nn, kInt),
                             mk_int(1), kInt);
          if (kind == 3) {
            assign_expr_target(
                targets[2], slice_cx_mat(p, off2, nn, row_n, row_n), b_solve);
            assign_expr_target(targets[3],
                               slice_cx_mat(p, mk_bin("Plus__", off2, nn, kInt),
                                            nn, row_n, row_n),
                               b_solve);
          } else {
            assign_expr_target(targets[2], slice_cx_vec(p, off2, row_n),
                               b_solve);
            assign_expr_target(
                targets[3],
                slice_cx_vec(p, mk_bin("Plus__", off2, row_n, kInt), row_n),
                b_solve);
          }
          out.push_back(mk_if(empty, std::move(b_empty), std::move(b_solve)));
          return;
        } else if (r.rhs.fn_lib == Expr::Lib::StanLib &&
                   r.rhs.args.size() == 1 && r.rhs.name == "svd" &&
                   is_complex_expr(r.rhs.args[0])) {
          if (targets.size() != 5)
            throw CompileError(
                "svd: expected (complex_matrix, vector, complex_matrix)");
          Pair x = bind_pair(desugar_complex_expr(s.rhs.args[0], out), out);
          Expr m = bind_temp(mk_unary("rows", x.re, kInt), out);
          Expr n = bind_temp(mk_unary("cols", x.re, kInt), out);
          Expr empty = bind_temp(
              mk_logic(Expr::EOr, mk_bin("Equals__", m, mk_int(0), kInt),
                       mk_bin("Equals__", n, mk_int(0), kInt)),
              out);
          std::vector<Stmt> b_empty, b_solve;
          assign_expr_target(targets[0], zero_mat_expr(mk_int(0), mk_int(0)),
                             b_empty);
          assign_expr_target(targets[1], zero_mat_expr(mk_int(0), mk_int(0)),
                             b_empty);
          assign_expr_target(targets[2], zero_vec_expr(mk_int(0)), b_empty);
          assign_expr_target(targets[3], zero_mat_expr(mk_int(0), mk_int(0)),
                             b_empty);
          assign_expr_target(targets[4], zero_mat_expr(mk_int(0), mk_int(0)),
                             b_empty);
          Expr p = call_cx_linalg(6, 0, {x.re, x.im}, b_solve);
          Expr k = bind_temp(
              mk_ternary(mk_bin("Less__", m, n, kInt), m, n, kInt), b_solve);
          Expr mk = bind_temp(mk_bin("Times__", m, k, kInt), b_solve);
          Expr nk = bind_temp(mk_bin("Times__", n, k, kInt), b_solve);
          Expr off_ui = mk_bin("Plus__", mk, mk_int(1), kInt);
          Expr off_d = mk_bin("Plus__", mk_bin("Times__", mk_int(2), mk, kInt),
                              mk_int(1), kInt);
          Expr off_vr = mk_bin("Plus__", off_d, k, kInt);
          Expr off_vi = mk_bin("Plus__", off_vr, nk, kInt);
          assign_expr_target(targets[0], slice_cx_mat(p, mk_int(1), mk, m, k),
                             b_solve);
          assign_expr_target(targets[1], slice_cx_mat(p, off_ui, mk, m, k),
                             b_solve);
          assign_expr_target(targets[2], slice_cx_vec(p, off_d, k), b_solve);
          assign_expr_target(targets[3], slice_cx_mat(p, off_vr, nk, n, k),
                             b_solve);
          assign_expr_target(targets[4], slice_cx_mat(p, off_vi, nk, n, k),
                             b_solve);
          out.push_back(mk_if(empty, std::move(b_empty), std::move(b_solve)));
          return;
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
            // Preserve left-to-right effect order even when no argument's
            // result type is complex, because a real-typed argument can still
            // contain a complex sub-expression that emits pre-statements.
            std::size_t materialized = 0;
            for (std::size_t i = 0; i < r.fn_args.size(); ++i) {
              std::vector<Stmt> pre;
              Expr ra = desugar_real_expr(r.fn_args[i], pre);
              if (!pre.empty()) {
                for (std::size_t j = materialized; j < i; ++j) {
                  Expr& prev = r.fn_args[j];
                  if (prev.kind != Expr::LitStr &&
                      prev.unsized.leaf != UnsizedLeaf::Unknown)
                    prev = bind_temp(prev, out);
                }
                materialized = i;
                out.insert(out.end(), std::make_move_iterator(pre.begin()),
                           std::make_move_iterator(pre.end()));
              }
              r.fn_args[i] = std::move(ra);
            }
            out.push_back(std::move(r));
            return;
          }
          // Expand every complex argument (scalar, container, or inside a
          // tuple/tuple-array) into a (re, im) PrintItem::Tuple so message.hpp
          // renders exact (re,im) leaves across all shapes and nesting depths.
          std::vector<Expr> new_args;
          std::size_t next = 0;
          auto rewrite_item = [&](auto& self, const PrintItem& item,
                                  int encl_depth) -> PrintItem {
            if (item.kind == PrintItem::Kind::Tuple) {
              PrintItem res;
              res.kind = PrintItem::Kind::Tuple;
              res.depth = item.depth;
              res.components.reserve(item.components.size());
              for (const PrintItem& comp : item.components)
                res.components.push_back(
                    self(self, comp, encl_depth + (int)item.depth));
              return res;
            }
            if (next >= s.fn_args.size())
              throw CompileError("print layout takes too many arguments");
            const Expr& a = s.fn_args[next++];
            if (!is_complex_expr(a)) {
              Expr ra = desugar_real_expr(a, out);
              // Materialize non-trivial real arguments before later complex
              // arguments emit pre-statements so side effects stay
              // left-to-right.
              if (ra.kind != Expr::LitStr &&
                  ra.unsized.leaf != UnsizedLeaf::Unknown)
                ra = bind_temp(ra, out);
              new_args.push_back(std::move(ra));
              return PrintItem{PrintItem::Kind::Argument, 0, {}};
            }
            const UnsizedView rv = to_real_view(a.unsized);
            const int total_depth =
                (int)rv.depth + (rv.leaf == UnsizedLeaf::Matrix ? 2
                                 : (rv.leaf == UnsizedLeaf::Vector ||
                                    rv.leaf == UnsizedLeaf::RowVector)
                                     ? 1
                                     : 0);
            if (total_depth < encl_depth)
              throw CompileError(
                  "complex print depth smaller than enclosing tuple depth");
            Pair p = bind_pair(desugar_complex_expr(a, out), out);
            new_args.push_back(std::move(p.re));
            new_args.push_back(std::move(p.im));
            PrintItem tup;
            tup.kind = PrintItem::Kind::Tuple;
            tup.depth = (uint8_t)(total_depth - encl_depth);
            tup.components = {PrintItem{PrintItem::Kind::Argument, 0, {}},
                              PrintItem{PrintItem::Kind::Argument, 0, {}}};
            return tup;
          };
          std::vector<PrintItem> new_layout;
          if (s.print_layout.empty()) {
            new_layout.reserve(s.fn_args.size());
            for (std::size_t i = 0; i < s.fn_args.size(); ++i)
              new_layout.push_back(
                  rewrite_item(rewrite_item,
                               PrintItem{PrintItem::Kind::Argument, 0, {}}, 0));
          } else {
            new_layout.reserve(s.print_layout.size());
            for (const PrintItem& item : s.print_layout)
              new_layout.push_back(rewrite_item(rewrite_item, item, 0));
          }
          r.fn_args = std::move(new_args);
          r.print_layout = std::move(new_layout);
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
        const bool cx = info.arg_is_complex[k];
        if (cx) {
          cx_vars.insert(f.arg_names[k]);
          names.push_back(re_name(f.arg_names[k]));
          names.push_back(im_name(f.arg_names[k]));
        } else {
          names.push_back(f.arg_names[k]);
        }
        views.insert(views.end(), cx ? 2 : 1,
                     cx ? to_real_view(f.arg_views[k]) : f.arg_views[k]);
        data_only.insert(data_only.end(), cx ? 2 : 1, f.arg_data_only[k]);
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
  auto fail = [&](const std::string& msg) -> void {
    throw CompileError("complex variable " + leaf.complex_source_key + msg);
  };
  bool any_zero = false, overflow = false;
  int64_t half = 1;
  constexpr int64_t kMaxHalf = std::numeric_limits<int64_t>::max() / 2;
  for (int64_t d : dims) {
    if (d < 0) fail(" has negative dimension " + std::to_string(d));
    if (d == 0)
      any_zero = true;
    else if (half > kMaxHalf / d)
      overflow = true;
    else
      half *= d;
  }
  if (any_zero)
    half = 0;
  else if (overflow)
    fail(" exceeds maximum element count");
  DataMap::Entry part;
  part.dims = dims;
  if (half == 0) {
    if (!src.r.empty() || !src.i.empty())
      fail(" has non-empty values for zero-size declaration");
    return part;
  }
  std::vector<int64_t> expected = dims;
  expected.push_back(2);
  check_declared_dims(stage, leaf.complex_source_key, expected, src, false);
  std::vector<double> vals = src.r;
  if (vals.empty() && !src.i.empty()) vals.assign(src.i.begin(), src.i.end());
  const size_t expected_len = static_cast<size_t>(2 * half);
  if (vals.size() != expected_len)
    fail(" has " + std::to_string(vals.size()) + " values, expected " +
         std::to_string(expected_len));
  // P0-2: reorder enclosing tuple arrays before taking the real/imag half.
  if (const std::vector<size_t> order = detail::reader_order(leaf, expected);
      !order.empty()) {
    if (order.size() != expected_len) fail(" reorder length mismatch");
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
