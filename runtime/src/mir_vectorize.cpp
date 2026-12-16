// Calls of @vectorize functions with container arguments (stanc3's
// @vectorize): each call's argument types get a generated overload of the
// function whose body is the loop that a model would write by hand. See
// expand_vectorized_calls in mir_reader_internal.hpp.
#include "mir_reader_internal.hpp"

#include <map>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace stanli {
namespace mir {
namespace detail {

namespace {

bool scalar_view(const UnsizedView& v) {
  return v.depth == 0 &&
         (v.leaf == UnsizedLeaf::Int || v.leaf == UnsizedLeaf::Real);
}

bool same_view(const UnsizedView& a, const UnsizedView& b) {
  return a.depth == b.depth && a.leaf == b.leaf;
}

bool ends_with(const std::string& s, const std::string& suffix) {
  return s.size() >= suffix.size() &&
         s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

// A density (_lpdf, _lpmf, _lcdf, _lccdf) sums its elements' values; any
// other function returns them in the containers' shape.
bool sums(const FunDef& f) {
  return ends_with(f.name, "_lpdf") || ends_with(f.name, "_lpmf") ||
         ends_with(f.name, "_lcdf") || ends_with(f.name, "_lccdf");
}

FnSuffix suffix_of(const FunDef& f) {
  if (ends_with(f.name, "_lpdf")) return FnSuffix::Lpdf;
  if (ends_with(f.name, "_lpmf")) return FnSuffix::Lpmf;
  return FnSuffix::Plain;
}

// The function's annotation `@vectorize`.
bool vectorized(const FunDef& f) {
  for (const FunAnnotation& a : f.annotations)
    if (a.name == "vectorize") return true;
  return false;
}

// ---- MIR builders. Every name that the generated body declares ends in
// "__", which Stan reserves, so none can be a formal's name.

Expr var(const std::string& name, UnsizedView view, bool data) {
  Expr e;
  e.kind = Expr::Var;
  e.name = name;
  e.unsized = view;
  e.data_only = data;
  return e;
}

Expr lit_int(long v) {
  Expr e;
  e.kind = Expr::LitInt;
  e.lit_i = v;
  e.lit = static_cast<double>(v);
  e.unsized = {0, UnsizedLeaf::Int};
  e.data_only = true;
  return e;
}

Expr lit_str(std::string s) {
  Expr e;
  e.kind = Expr::LitStr;
  e.lit_s = std::move(s);
  e.unsized = {0, UnsizedLeaf::Real};
  e.data_only = true;
  return e;
}

Expr call(const std::string& name, std::vector<Expr> args, UnsizedView view,
          bool data) {
  Expr e;
  e.kind = Expr::FunApp;
  e.fn_lib = Expr::Lib::StanLib;
  e.name = name;
  e.args = std::move(args);
  e.unsized = view;
  e.data_only = data;
  return e;
}

Expr int_call(const std::string& name, std::vector<Expr> args) {
  return call(name, std::move(args), {0, UnsizedLeaf::Int}, true);
}

Expr index_single(Expr i) {
  Expr e;
  e.kind = Expr::IndexSingle;
  e.unsized = i.unsized;
  e.data_only = true;
  e.args.push_back(std::move(i));
  return e;
}

// base[i] or base[i, j], of type `view`.
Expr indexed(Expr base, std::vector<Expr> at, UnsizedView view) {
  Expr e;
  e.kind = Expr::Indexed;
  e.unsized = view;
  e.data_only = base.data_only;
  e.args.push_back(std::move(base));
  for (Expr& i : at) e.args.push_back(index_single(std::move(i)));
  return e;
}

// The element of `view` that one index selects: an array's element, or a
// vector's scalar; a matrix takes two indices.
UnsizedView element_view(UnsizedView view) {
  if (view.depth > 0) return {(uint8_t)(view.depth - 1), view.leaf};
  return {0, UnsizedLeaf::Real};
}

Stmt fatal_error(std::vector<Expr> parts) {
  Stmt s;
  s.kind = Stmt::NRFunApp;
  s.fn_lib = Expr::Lib::Internal;
  s.fn_name = "FnFatalError";
  s.fn_args = std::move(parts);
  return s;
}

Stmt if_then(Expr cond, Stmt then) {
  Stmt block;
  block.kind = Stmt::Block;
  block.body.push_back(std::move(then));
  Stmt s;
  s.kind = Stmt::IfElse;
  s.cond = std::move(cond);
  s.body.push_back(std::move(block));
  return s;
}

// `if (a != b) fatal_error(parts)`.
Stmt check_equal(Expr a, Expr b, std::vector<Expr> parts) {
  return if_then(int_call("NEquals__", {std::move(a), std::move(b)}),
                 fatal_error(std::move(parts)));
}

Stmt for_loop(const std::string& i, Expr upper, std::vector<Stmt> body) {
  Stmt s;
  s.kind = Stmt::For;
  s.loopvar = i;
  s.lower = lit_int(1);
  s.upper = std::move(upper);
  s.body = std::move(body);
  return s;
}

Stmt assign(const std::string& lhs, std::vector<Expr> at, Expr rhs) {
  Stmt s;
  s.kind = Stmt::Assignment;
  s.lhs = lhs;
  for (Expr& i : at) s.lhs_idx.push_back(index_single(std::move(i)));
  s.rhs = std::move(rhs);
  return s;
}

Stmt ret(Expr value) {
  Stmt s;
  s.kind = Stmt::Return;
  s.has_init = true;
  s.rhs = std::move(value);
  return s;
}

// The extents of a container of `view` that a call's arguments must share,
// as (what a message calls it, an expression of it): one for an array, a
// vector or a row vector, two for a matrix.
std::vector<std::pair<std::string, Expr>> extents(const Expr& x) {
  const UnsizedView v = x.unsized;
  if (v.depth > 0) return {{"size", int_call("size", {x})}};
  if (v.leaf == UnsizedLeaf::Matrix)
    return {{"rows", int_call("rows", {x})},
            {"columns", int_call("cols", {x})}};
  if (v.leaf == UnsizedLeaf::RowVector)
    return {{"size", int_call("cols", {x})}};
  return {{"size", int_call("rows", {x})}};
}

class Expander {
 public:
  explicit Expander(const Program& prog) {
    for (const FunDef& f : prog.fun_defs) {
      if (!vectorized(f)) continue;
      for (const UnsizedView& v : f.arg_views)
        if (!scalar_view(v))
          throw MirError("mir: @vectorize function " + f.name +
                         " takes an argument that is not a scalar");
      if (!scalars_.emplace(f.name, &f).second)
        throw MirError("mir: @vectorize function " + f.name +
                       " has more than one definition");
    }
  }

  bool any() const { return !scalars_.empty(); }

  // Points each vectorized call in `e` at a generated overload.
  void visit(const Expr& e) {
    for (const Expr& a : e.args) visit(a);
    if (e.kind != Expr::FunApp || e.fn_lib != Expr::Lib::UserDefined) return;
    const auto it = scalars_.find(e.name);
    if (it == scalars_.end()) return;
    std::vector<UnsizedView> views;
    for (const Expr& a : e.args) views.push_back(a.unsized);
    wrapper(*it->second, views);
  }

  void visit(const Stmt& s) {
    for_each_expr(s, [&](const Expr& e) { visit(e); });
    for (const Stmt& child : s.body) visit(child);
  }

  // Rewrites each `target += f(...)` in `body` (and `y ~ f(...)`, which
  // stanc3 writes as `target += f_lupdf(...)`) whose value is a vectorized
  // density's call with containers into the loop that a model would write:
  // each argument that is not a variable or a literal is evaluated once
  // into a local, the sizes are checked, and each element's call adds to
  // the target. vectorize_loops can turn that loop into block kernels; a
  // sum carried through a function's loop stays a scalar loop. A call
  // anywhere else uses the summing overload.
  void rewrite_targets(std::vector<Stmt>& body) {
    for (Stmt& s : body) {
      rewrite_targets(s.body);
      if (s.kind != Stmt::TargetPE || s.jacobian) continue;
      const Expr& e = s.target;
      if (e.kind != Expr::FunApp || e.fn_lib != Expr::Lib::UserDefined)
        continue;
      const auto it = scalars_.find(e.name);
      if (it == scalars_.end() || !sums(*it->second)) continue;
      const FunDef& f = *it->second;
      std::vector<UnsizedView> views;
      bool any_container = false;
      for (const Expr& a : e.args) {
        views.push_back(a.unsized);
        any_container = any_container || !scalar_view(a.unsized);
      }
      if (!any_container) continue;
      // The same checks as for an overload, which this also makes.
      wrapper(f, views);
      Stmt block;
      block.kind = Stmt::Block;
      std::vector<Expr> args;
      std::vector<bool> container(views.size());
      std::vector<std::vector<std::pair<std::string, Expr>>> exts;
      std::vector<std::optional<Expr>> direct;
      struct Gathered {
        size_t k;
        Expr base, idx;
      };
      std::vector<Gathered> gathered;
      size_t first = views.size();
      for (size_t k = 0; k < e.args.size(); ++k) {
        const Expr& a = e.args[k];
        container[k] = !scalar_view(a.unsized);
        if (container[k] && first == views.size()) first = k;
        exts.emplace_back();
        direct.emplace_back();
        if (a.kind == Expr::Var || a.kind == Expr::LitInt ||
            a.kind == Expr::LitReal) {
          args.push_back(a);
          if (container[k]) exts.back() = extents(a);
          continue;
        }
        // x[idx] with x and idx variables: the loop reads x[idx[n]], as a
        // model's loop would, instead of copying x[idx] first.
        if (a.kind == Expr::Indexed && a.args.size() == 2 &&
            a.args[0].kind == Expr::Var && a.args[1].kind == Expr::IndexMulti &&
            a.args[1].args.size() == 1 && a.args[1].args[0].kind == Expr::Var) {
          const Expr& idx = a.args[1].args[0];
          exts.back() = {{"size", int_call("size", {idx})}};
          gathered.push_back({k, a.args[0], idx});
          args.push_back(a);
          continue;
        }
        const std::string name =
            "vectorize_arg_" + std::to_string(next_++) + "__";
        Stmt decl;
        decl.kind = Stmt::Decl;
        decl.decl_id = name;
        decl.decl_type = unsized_declaration(a.unsized, "");
        block.body.push_back(std::move(decl));
        block.body.push_back(assign(name, {}, a));
        args.push_back(var(name, a.unsized, a.data_only));
        // The local's extents: the argument is evaluated only once.
        if (container[k]) exts.back() = extents(args.back());
      }
      // The messages name f's arguments, as the overload's checks do.
      size_checks(f, exts, container, first, &block.body, true);
      const Expr n = var("n_" + std::to_string(next_++) + "__",
                         {0, UnsizedLeaf::Int}, true);
      for (const Gathered& g : gathered) {
        const Expr at = indexed(g.idx, {n}, {0, UnsizedLeaf::Int});
        direct[g.k] = indexed(g.base, {at}, element_view(g.base.unsized));
      }
      Expr term = element_call(f, args, container, {n}, true, &direct);
      term.fn_propto = e.fn_propto;
      Stmt add;
      add.kind = Stmt::TargetPE;
      add.target = std::move(term);
      std::vector<Stmt> loop;
      loop.push_back(std::move(add));
      block.body.push_back(
          for_loop(n.name, exts[first][0].second, std::move(loop)));
      s = std::move(block);
    }
  }

  std::vector<FunDef> take() { return std::move(added_); }

 private:
  // Makes sure that `f` has an overload for arguments of `views`, generating
  // it and the overloads that its body calls when they are new.
  void wrapper(const FunDef& f, const std::vector<UnsizedView>& views) {
    if (views.size() != f.arg_views.size())
      throw MirError("mir: a call of " + f.name +
                     " with the wrong number of arguments");
    bool any_container = false;
    for (size_t k = 0; k < views.size(); ++k) {
      if (scalar_view(views[k])) continue;
      any_container = true;
      // A container of ints or reals for a real, of ints for an int.
      const bool int_elements = views[k].leaf == UnsizedLeaf::Int;
      if (f.arg_views[k].leaf == UnsizedLeaf::Int && !int_elements)
        throw MirError("mir: a call of " + f.name +
                       " passes reals to its int "
                       "argument " +
                       f.arg_names[k]);
    }
    if (!any_container) return;
    // The containers that stanc3's typechecker allows: 1-dimensional ones
    // for a density; containers of one shape otherwise.
    const UnsizedView* shape = nullptr;
    for (const UnsizedView& v : views) {
      if (scalar_view(v)) continue;
      const bool one_dim =
          (v.depth == 1 &&
           (v.leaf == UnsizedLeaf::Int || v.leaf == UnsizedLeaf::Real)) ||
          (v.depth == 0 &&
           (v.leaf == UnsizedLeaf::Vector || v.leaf == UnsizedLeaf::RowVector));
      const auto real_leaf = [](UnsizedLeaf l) {
        return l == UnsizedLeaf::Int ? UnsizedLeaf::Real : l;
      };
      if (v.leaf == UnsizedLeaf::Complex || v.leaf == UnsizedLeaf::Unknown ||
          (sums(f) && !one_dim) ||
          (!sums(f) && shape &&
           (shape->depth != v.depth ||
            real_leaf(shape->leaf) != real_leaf(v.leaf))))
        throw MirError("mir: a call of @vectorize function " + f.name +
                       " with containers that it does not take");
      if (!shape) shape = &v;
    }
    std::string key = f.name + "(";
    for (const UnsizedView& v : views)
      key += std::to_string(v.depth) + ":" + std::to_string((int)v.leaf) + ",";
    if (!made_.insert(key).second) return;
    FunDef w;
    w.name = f.name;
    w.arg_names = f.arg_names;
    w.arg_views = views;
    w.arg_data_only = f.arg_data_only;
    std::vector<Expr> formals;
    std::vector<bool> container(views.size());
    size_t first = views.size();
    for (size_t k = 0; k < views.size(); ++k) {
      formals.push_back(var(f.arg_names[k], views[k], f.arg_data_only[k]));
      container[k] = !scalar_view(views[k]);
      if (container[k] && first == views.size()) first = k;
    }
    if (sums(f)) {
      sum_body(f, w, formals, container, first);
    } else {
      broadcast_body(f, w, formals, container, first);
    }
    added_.push_back(std::move(w));
  }

  // The call of `f` on one element: element `at` of each container (the
  // argument itself for a scalar), promoted to real where f takes a real.
  // `direct[k]`, when set, is argument k's element already.
  Expr element_call(const FunDef& f, const std::vector<Expr>& formals,
                    const std::vector<bool>& container,
                    const std::vector<Expr>& at, bool sum,
                    const std::vector<std::optional<Expr>>* direct = nullptr) {
    std::vector<Expr> args;
    std::vector<UnsizedView> views;
    for (size_t k = 0; k < formals.size(); ++k) {
      Expr a = formals[k];
      if (direct && (*direct)[k]) {
        a = *(*direct)[k];
      } else if (container[k]) {
        UnsizedView ev = a.unsized;
        for (size_t n = 0; n < at.size(); ++n) ev = element_view(ev);
        a = indexed(std::move(a), at, ev);
      }
      // An int element where f takes a real.
      if (scalar_view(a.unsized) && a.unsized.leaf == UnsizedLeaf::Int &&
          f.arg_views[k].leaf == UnsizedLeaf::Real) {
        a.unsized.leaf = UnsizedLeaf::Real;
        a.promoted = true;
      }
      views.push_back(a.unsized);
      args.push_back(std::move(a));
    }
    Expr e;
    e.kind = Expr::FunApp;
    e.fn_lib = Expr::Lib::UserDefined;
    e.name = f.name;
    e.fn_suffix = suffix_of(f);
    // `_lupdf`: the element's call has the caller's propto.
    e.fn_propto = sum && e.fn_suffix != FnSuffix::Plain;
    bool data = true;
    for (const Expr& a : args) data = data && a.data_only;
    e.data_only = data;
    // An array of containers: the elements are containers again.
    bool scalar_result = true;
    for (const UnsizedView& v : views)
      scalar_result = scalar_result && scalar_view(v);
    e.unsized = {0, UnsizedLeaf::Real};
    if (!scalar_result) {
      for (size_t k = 0; k < views.size(); ++k)
        if (!scalar_view(views[k])) {
          e.unsized = views[k];
          if (e.unsized.leaf == UnsizedLeaf::Int)
            e.unsized.leaf = UnsizedLeaf::Real;
          break;
        }
      wrapper(f, views);
    }
    e.args = std::move(args);
    return e;
  }

  // Stan Math's check_consistent_sizes: each container has the first one's
  // size.
  void size_checks(const FunDef& f, const std::vector<Expr>& formals,
                   const std::vector<bool>& container, size_t first,
                   std::vector<Stmt>* body, bool density) {
    std::vector<std::vector<std::pair<std::string, Expr>>> all;
    for (size_t k = 0; k < formals.size(); ++k)
      all.push_back(container[k] ? extents(formals[k])
                                 : std::vector<std::pair<std::string, Expr>>{});
    size_checks(f, all, container, first, body, density);
  }

  void size_checks(
      const FunDef& f,
      const std::vector<std::vector<std::pair<std::string, Expr>>>& all,
      const std::vector<bool>& container, size_t first, std::vector<Stmt>* body,
      bool density) {
    const auto& first_extents = all[first];
    for (size_t k = first + 1; k < all.size(); ++k) {
      if (!container[k]) continue;
      const auto& ext = all[k];
      for (size_t d = 0; d < ext.size() && d < first_extents.size(); ++d) {
        const std::string& a = f.arg_names[first];
        const std::string& b = f.arg_names[k];
        std::vector<Expr> parts;
        if (density) {
          parts = {lit_str(f.name + ": " + a + " has size = "),
                   first_extents[d].second,
                   lit_str(", but " + b + " has size "), ext[d].second,
                   lit_str("; and they must be the same size.")};
        } else {
          const std::string& what = first_extents[d].first;
          parts = {lit_str(f.name + ": " + what + " of " + a + " ("),
                   first_extents[d].second,
                   lit_str(") and " + what + " of " + b + " ("), ext[d].second,
                   lit_str(") must match in size")};
        }
        body->push_back(check_equal(first_extents[d].second, ext[d].second,
                                    std::move(parts)));
      }
    }
  }

  // real acc__ = 0; for (n__ in 1:N) acc__ = acc__ + f(elements);
  // return acc__;
  void sum_body(const FunDef& f, FunDef& w, const std::vector<Expr>& formals,
                const std::vector<bool>& container, size_t first) {
    w.results = {{0, UnsizedLeaf::Real}};
    size_checks(f, formals, container, first, &w.body, true);
    const UnsizedView real{0, UnsizedLeaf::Real};
    Stmt decl;
    decl.kind = Stmt::Decl;
    decl.decl_id = "acc__";
    decl.decl_type.base = "SReal";
    decl.has_init = true;
    Expr zero;
    zero.kind = Expr::LitReal;
    zero.lit = 0.0;
    zero.unsized = real;
    zero.data_only = true;
    decl.init = zero;
    w.body.push_back(std::move(decl));
    const Expr n = var("n__", {0, UnsizedLeaf::Int}, true);
    Expr term = element_call(f, formals, container, {n}, true);
    Expr sum = call("Plus__", {var("acc__", real, false), std::move(term)},
                    real, false);
    std::vector<Stmt> loop;
    loop.push_back(assign("acc__", {}, std::move(sum)));
    w.body.push_back(
        for_loop("n__", extents(formals[first])[0].second, std::move(loop)));
    w.body.push_back(ret(var("acc__", real, false)));
  }

  // r__ = <the first container, as reals>; then each element of r__ is f of
  // the elements at its index; return r__.
  void broadcast_body(const FunDef& f, FunDef& w,
                      const std::vector<Expr>& formals,
                      const std::vector<bool>& container, size_t first) {
    UnsizedView rv = formals[first].unsized;
    if (rv.leaf == UnsizedLeaf::Int) rv.leaf = UnsizedLeaf::Real;
    w.results = {rv};
    size_checks(f, formals, container, first, &w.body, false);
    Stmt decl;
    decl.kind = Stmt::Decl;
    decl.decl_id = "r__";
    decl.decl_type = unsized_declaration(rv, "");
    w.body.push_back(std::move(decl));
    Expr init = formals[first];
    if (init.unsized.leaf == UnsizedLeaf::Int) {
      init.unsized.leaf = UnsizedLeaf::Real;
      init.promoted = true;
    }
    w.body.push_back(assign("r__", {}, std::move(init)));
    const Expr i = var("i__", {0, UnsizedLeaf::Int}, true);
    const auto ext = extents(formals[first]);
    if (rv.depth == 0 && rv.leaf == UnsizedLeaf::Matrix) {
      // Column by column, as Stan Math's elementwise functions run.
      const Expr j = var("j__", {0, UnsizedLeaf::Int}, true);
      std::vector<Stmt> inner;
      inner.push_back(assign(
          "r__", {i, j}, element_call(f, formals, container, {i, j}, false)));
      std::vector<Stmt> outer;
      outer.push_back(for_loop("i__", ext[0].second, std::move(inner)));
      w.body.push_back(for_loop("j__", ext[1].second, std::move(outer)));
    } else {
      std::vector<Stmt> loop;
      loop.push_back(
          assign("r__", {i}, element_call(f, formals, container, {i}, false)));
      w.body.push_back(for_loop("i__", ext[0].second, std::move(loop)));
    }
    w.body.push_back(ret(var("r__", rv, false)));
  }

  std::map<std::string, const FunDef*> scalars_;
  std::set<std::string> made_;
  std::vector<FunDef> added_;
  int next_ = 0;
};

}  // namespace

void expand_vectorized_calls(Program& prog) {
  Expander x(prog);
  if (!x.any()) return;
  x.rewrite_targets(prog.log_prob);
  for (FunDef& f : prog.fun_defs) x.rewrite_targets(f.body);
  for (auto& [name, type] : prog.input_vars)
    for_each_dim(type, [&](const Expr& d) { x.visit(d); });
  for (auto* body : {&prog.prepare_data, &prog.log_prob,
                     &prog.generate_quantities, &prog.transform_inits})
    for (const Stmt& s : *body) x.visit(s);
  for (const FunDef& f : prog.fun_defs)
    for (const Stmt& s : f.body) x.visit(s);
  std::vector<FunDef> added = x.take();
  for (FunDef& f : added) prog.fun_defs.push_back(std::move(f));
}

}  // namespace detail
}  // namespace mir
}  // namespace stanli
