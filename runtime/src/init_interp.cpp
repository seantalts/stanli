#include <stanli/init_interp.hpp>

#include "mir_tuples.hpp"

#include <stanli/compile.hpp>
#include <stanli/mir_interp.hpp>
#include <stanli/threading.hpp>
#include <stanli/unconstrain.hpp>

#include <stan/math/rev/core/chainablestack.hpp>

#include <algorithm>
#include <functional>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>

namespace stanli {
namespace {

[[noreturn]] void refuse(const std::string& what) { throw CompileError(what); }

int64_t product(const std::vector<int64_t>& dims) {
  int64_t n = 1;
  for (const int64_t d : dims) n *= d;
  return n;
}

// The two layouts a parameter has, and the only place stanli has to convert
// between them.
//
// SERIAL is what a user's init, a JSON file, and every CSV column use: the
// first logical index fastest. ARENA is what the free vector uses: array
// dimensions outer-major, with an innermost matrix leaf column-major inside
// its batch. `ParamView::set_serial_layout` documents the same pair from the
// constrained side.
//
// Returns, for arena batch `b` and position `j` within that batch's
// constrained leaf, the serial position of that value.
int64_t serial_index(const std::vector<int64_t>& dims, int leaf_rank, int64_t b,
                     int64_t j) {
  const size_t outer = dims.size() - (size_t)leaf_rank;
  int64_t outer_prod = 1;
  for (size_t d = 0; d < outer; ++d) outer_prod *= dims[d];
  if (outer_prod == 0) return 0;
  // The leaf is column-major (first leaf dim fastest), matching serial order
  // after all outer dims, so its contribution is j * outer_prod.
  int64_t serial = j * outer_prod;
  // Outer dims are outer-major in arena order (last outer dim fastest in b)
  // and first-dim-fastest in serial order.
  int64_t rest = b;
  int64_t stride = outer_prod;
  for (size_t d = outer; d-- > 0;) {
    const int64_t dim = dims[d];
    stride /= dim;
    serial += (rest % dim) * stride;
    rest /= dim;
  }
  return serial;
}

// A container bound's value at one serial position of the value it bounds.
double bound_at(const DataMap::Entry& e, int64_t serial,
                const std::string& name) {
  if (serial >= (int64_t)e.r.size())
    refuse("a bound of " + name + " is shorter than the value it bounds");
  return e.r[(size_t)serial];
}

// A scalar bound, which broadcasts across the whole leaf.
TransformArg scalar_bound(const DataMap::Entry& e, const std::string& name) {
  if (e.r.empty()) refuse("a bound of " + name + " evaluated to nothing");
  return TransformArg{e.r.data(), 1};
}

}  // namespace

InitInterp::InitInterp(
    std::shared_ptr<const mir::Program> prog,
    std::shared_ptr<const std::map<std::string, DataMap::Entry>> base_env,
    std::vector<InitParam> params)
    : prog_(std::move(prog)),
      base_env_(std::move(base_env)),
      params_(std::move(params)) {
  for (const auto& f : prog_->fun_defs) funs_[mir::function_key(f)] = &f;
}

std::vector<double> InitInterp::eval(
    const std::map<std::string, DataMap::Entry>& inits) const {
  return eval_impl(inits, nullptr, 0, false);
}

std::vector<double> InitInterp::eval_partial(
    const std::map<std::string, DataMap::Entry>& inits,
    const double* fallback_q, size_t fallback_len) const {
  return eval_impl(inits, fallback_q, fallback_len, true);
}

std::vector<double> InitInterp::eval_impl(
    const std::map<std::string, DataMap::Entry>& inits,
    const double* fallback_q, size_t fallback_len, bool partial) const {
  // Validate before interpreting. stanc3 synthesizes these checks in its C++
  // backend rather than in the MIR (Lower_program.ml's `validate_dims`), so
  // the section carries none: an undersized value would fail deep inside the
  // interpreter with an index message, and an oversized one would pass
  // unnoticed, its extra values silently dropped by the sequential read.
  int64_t total_free = 0;
  std::set<std::string> omitted;
  for (const InitParam& p : params_) {
    total_free += p.free_len;
    const auto it = inits.find(p.key);
    if (it == inits.end()) {
      // CmdStan draws a parameter that the inits leave out. A zero-size one
      // has nothing to draw; in partial mode still mark it omitted so we do
      // not evaluate its unused bounds (which may reference omitted params).
      if (partial) {
        omitted.insert(p.name);
        continue;
      }
      if (p.constrained_len == 0) continue;
      refuse("no starting value for parameter " + p.key);
    }
    // The data rule: any value with no elements, or a scalar, satisfies a
    // zero-size parameter and gives it no values.
    check_declared_dims(VarStage::ParameterInit, p.key, p.dims, it->second,
                        false);
    if (p.constrained_len == 0) continue;
    const int64_t got =
        (int64_t)std::max(it->second.r.size(), it->second.i.size());
    if (got != p.constrained_len)
      refuse(p.key + " needs " + std::to_string(p.constrained_len) +
             " starting values, got " + std::to_string(got));
  }
  for (const auto& supplied : inits) {
    const std::string& key = supplied.first;
    const bool declared =
        std::any_of(params_.begin(), params_.end(),
                    [&key](const InitParam& p) { return p.key == key; });
    if (!declared) refuse(key + " is not a parameter of this model");
  }
  if (partial) {
    if ((int64_t)fallback_len != total_free)
      refuse("fallback_q length " + std::to_string(fallback_len) +
             " does not match unconstrained parameter count " +
             std::to_string(total_free));
    if (total_free > 0 && fallback_q == nullptr)
      refuse("null fallback_q for partial starting values");
  }

  // The values as the section reads them: reals, in serial order. A leaf of
  // an array of tuples arrives as CmdStan's reader lays it out, element by
  // element, and goes into the leaf variable's own order. Omitted parameters
  // receive a zero placeholder so FnReadData builds the variable with its
  // declared shape; FnWriteParam then fills the real constrained values from
  // fallback_q before any subsequent parameter's bounds can reference them.
  std::map<std::string, DataMap::Entry> shaped;
  for (const InitParam& p : params_) {
    const auto given = inits.find(p.key);
    DataMap::Entry e;
    if (given == inits.end()) {
      e.r.assign((size_t)p.constrained_len, 0.0);
    } else {
      e = given->second;
      if (e.r.empty() && !e.i.empty()) e.r.assign(e.i.begin(), e.i.end());
      if (p.constrained_len == 0) e.r.clear();
      if (const mir::detail::TupleLeaf* leaf =
              mir::detail::tuple_leaf(*prog_, p.name)) {
        const std::vector<size_t> source =
            mir::detail::reader_order(*leaf, p.dims);
        if (!source.empty()) {
          std::vector<double> values(source.size());
          for (size_t k = 0; k < source.size(); ++k) values[k] = e.r[source[k]];
          e.r = std::move(values);
        }
      }
    }
    e.i.clear();
    e.is_int = false;
    e.dims = p.dims;
    shaped.emplace(p.key, std::move(e));
  }

  std::vector<double> free_values;
  free_values.reserve((size_t)total_free);

  std::map<std::string, const InitParam*> by_name;
  for (const InitParam& p : params_) by_name[p.name] = &p;

  // Deferred forward-constrain tasks for omitted parameters. An omitted
  // parameter copies its free coordinates directly from fallback_q without
  // evaluating its own bounds or calling constrain_leaf; only if a later
  // expression actually reads that parameter at runtime does on_var_read
  // materialize its constrained values into env_ (recursively resolving any
  // earlier omitted dependencies) and cache them there.
  struct DeferredSlice {
    InitParam p;
    const InitParam* whole = nullptr;
    const mir::Transform* transform = nullptr;
    std::vector<int64_t> indices;
    size_t base = 0;
    int64_t batches = 0;
    int64_t inner_con = 0;
    int64_t inner_free = 0;
  };
  std::map<std::string, std::vector<DeferredSlice>> deferred;

  MirInterp* cur = nullptr;
  MirHooks h;
  // FnReadData names a parameter here, never model data. Bare variables a
  // bound refers to come from env() instead, so these never collide.
  h.data = [&shaped](const std::string& name) -> const DataMap::Entry* {
    const auto it = shaped.find(name);
    return it == shaped.end() ? nullptr : &it->second;
  };
  h.on_var_read = [&](const std::string& name) {
    const auto it = deferred.find(name);
    if (it == deferred.end()) return;
    // Move out before evaluating bounds so chained omitted dependencies resolve
    // cleanly without re-entering this parameter.
    std::vector<DeferredSlice> slices = std::move(it->second);
    deferred.erase(it);
    DataMap::Entry* target = cur->find(name);
    if (target == nullptr)
      refuse("no constrained variable was declared for " + name);
    for (const DeferredSlice& sl : slices) {
      if (sl.p.constrained_len == 0 || sl.batches == 0) {
        if (sl.indices.empty()) {
          target->r.clear();
          target->dims = sl.whole->dims;
        }
        continue;
      }
      std::vector<DataMap::Entry> bounds;
      for (const mir::Expr& e : sl.transform->args)
        bounds.push_back(cur->eval(e));
      const std::vector<int64_t> leaf_dims(sl.p.dims.end() - sl.p.leaf_rank,
                                           sl.p.dims.end());
      std::vector<double> leaf((size_t)sl.inner_con);
      std::vector<double> constrained_buf((size_t)sl.p.constrained_len, 0.0);
      std::vector<std::vector<double>> gathered_bounds(bounds.size());
      for (int64_t b = 0; b < sl.batches; ++b) {
        for (size_t k = 0; k < bounds.size(); ++k)
          if (bounds[k].r.size() > 1)
            gathered_bounds[k].assign((size_t)sl.inner_con, 0.0);
        for (int64_t j = 0; j < sl.inner_con; ++j) {
          const int64_t serial = serial_index(sl.p.dims, sl.p.leaf_rank, b, j);
          for (size_t k = 0; k < bounds.size(); ++k)
            if (bounds[k].r.size() > 1)
              gathered_bounds[k][(size_t)j] = bound_at(bounds[k], serial, name);
        }
        std::vector<TransformArg> args;
        for (size_t k = 0; k < bounds.size(); ++k)
          args.push_back(
              bounds[k].r.size() > 1
                  ? TransformArg{gathered_bounds[k].data(), sl.inner_con}
                  : scalar_bound(bounds[k], name));
        try {
          constrain_leaf(sl.transform->kind, leaf_dims,
                         fallback_q + sl.base + b * sl.inner_free, args,
                         leaf.data());
        } catch (const CompileError&) {
          throw;
        } catch (const std::exception& e) {
          refuse(std::string(e.what()) + " (starting value for " + name + ")");
        }
        for (int64_t j = 0; j < sl.inner_con; ++j) {
          const int64_t serial = serial_index(sl.p.dims, sl.p.leaf_rank, b, j);
          constrained_buf[(size_t)serial] = leaf[(size_t)j];
        }
      }
      if (sl.indices.empty()) {
        target->r = std::move(constrained_buf);
        target->dims = sl.whole->dims;
      } else {
        int64_t outer_prod = 1;
        int64_t pos = 0;
        for (size_t m = 0; m < sl.indices.size(); ++m) {
          const int64_t d = sl.whole->dims[m];
          if (sl.indices[m] < 1 || sl.indices[m] > d)
            refuse("index out of bounds in free write for " + name);
          pos += (sl.indices[m] - 1) * outer_prod;
          outer_prod *= d;
        }
        for (int64_t j = 0; j < sl.p.constrained_len; ++j)
          target->r[(size_t)(pos + j * outer_prod)] =
              constrained_buf[(size_t)j];
      }
    }
  };
  h.stmt = [&](const mir::Stmt& s) {
    if (mir::internal_name(s) != "FnWriteParam" || !s.write_transform)
      return false;
    // A write names a whole parameter, or one element of a tuple leaf when
    // the parameter is an array of tuples, which stanc3 writes element by
    // element in the order the free values go.
    const mir::Expr* written = s.fn_args.empty() ? nullptr : &s.fn_args[0];
    while (written && written->kind == mir::Expr::Indexed &&
           !written->args.empty())
      written = &written->args[0];
    if (written == nullptr || written->kind != mir::Expr::Var)
      refuse("a free write does not name its parameter");
    const std::string& name = written->name;
    const auto found = by_name.find(name);
    if (found == by_name.end())
      refuse("the init section writes unknown parameter " + name);
    const InitParam& whole = *found->second;

    if (omitted.count(name) != 0) {
      InitParam p = whole;
      std::vector<int64_t> indices;
      if (written != &s.fn_args[0]) {
        std::vector<const mir::Expr*> chain;
        for (const mir::Expr* e = &s.fn_args[0]; e != written; e = &e->args[0])
          chain.push_back(e);
        for (auto it = chain.rbegin(); it != chain.rend(); ++it) {
          for (size_t k = 1; k < (*it)->args.size(); ++k) {
            const mir::Expr& idx = (*it)->args[k];
            if (idx.kind != mir::Expr::IndexSingle || idx.args.empty())
              refuse("unexpected index kind in free write for " + name);
            indices.push_back(cur->as_int(idx.args[0]));
          }
        }
        if (indices.size() > whole.dims.size())
          refuse("too many indices in free write for " + name);
        p.dims.assign(whole.dims.begin() + (ptrdiff_t)indices.size(),
                      whole.dims.end());
        p.constrained_len = product(p.dims);
        p.leaf_rank = std::min<int>(whole.leaf_rank, (int)p.dims.size());
      }
      const std::vector<int64_t> leaf_dims(p.dims.end() - p.leaf_rank,
                                           p.dims.end());
      const int64_t inner_con = product(leaf_dims);
      const int64_t inner_free =
          free_leaf_size(s.write_transform->kind, leaf_dims);
      const int64_t batches =
          inner_con == 0 ? 0 : p.constrained_len / inner_con;
      const size_t base = free_values.size();
      const size_t n_free = (size_t)(batches * inner_free);
      if (base + n_free > fallback_len)
        refuse("fallback_q exhausted while initializing " + name);
      free_values.resize(base + n_free);
      if (n_free > 0)
        std::copy_n(fallback_q + base, n_free, free_values.data() + base);
      deferred[name].push_back(DeferredSlice{
          std::move(p), &whole, &*s.write_transform, std::move(indices), base,
          batches, inner_con, inner_free});
      return true;
    }

    InitParam p = whole;
    DataMap::Entry element;
    const DataMap::Entry* value = nullptr;
    if (written == &s.fn_args[0]) {
      value = cur->lookup(name);
      if (value == nullptr)
        refuse("no constrained value was built for " + name);
    } else {
      element = cur->eval(s.fn_args[0]);
      value = &element;
      p.dims = element.dims;
      p.constrained_len = (int64_t)element.r.size();
      if (p.dims.empty() && p.constrained_len != 1)
        p.dims = {p.constrained_len};
      p.leaf_rank = std::min<int>(whole.leaf_rank, (int)p.dims.size());
    }
    if ((int64_t)value->r.size() != p.constrained_len)
      refuse(name + " built " + std::to_string(value->r.size()) +
             " constrained values, expected " +
             std::to_string(p.constrained_len));

    // Bounds are expressions over data and over parameters already read, so
    // they are evaluated here rather than at compile time.
    std::vector<DataMap::Entry> bounds;
    for (const mir::Expr& e : s.write_transform->args)
      bounds.push_back(cur->eval(e));

    const std::vector<int64_t> leaf_dims(p.dims.end() - p.leaf_rank,
                                         p.dims.end());
    const int64_t inner_con = product(leaf_dims);
    const int64_t inner_free =
        free_leaf_size(s.write_transform->kind, leaf_dims);
    const int64_t batches = inner_con == 0 ? 0 : p.constrained_len / inner_con;

    const size_t base = free_values.size();
    const size_t n_free = (size_t)(batches * inner_free);
    free_values.resize(base + n_free);

    std::vector<double> leaf((size_t)inner_con);
    // A container bound is laid out like the value it bounds, so it is
    // gathered through the same permutation. A scalar bound broadcasts and
    // needs no gathering. Structured transforms have no bounds at all.
    std::vector<std::vector<double>> gathered_bounds(bounds.size());
    for (int64_t b = 0; b < batches; ++b) {
      for (size_t k = 0; k < bounds.size(); ++k)
        if (bounds[k].r.size() > 1)
          gathered_bounds[k].assign((size_t)inner_con, 0.0);
      for (int64_t j = 0; j < inner_con; ++j) {
        const int64_t serial = serial_index(p.dims, p.leaf_rank, b, j);
        leaf[(size_t)j] = value->r[(size_t)serial];
        for (size_t k = 0; k < bounds.size(); ++k)
          if (bounds[k].r.size() > 1)
            gathered_bounds[k][(size_t)j] = bound_at(bounds[k], serial, name);
      }
      std::vector<TransformArg> args;
      for (size_t k = 0; k < bounds.size(); ++k)
        args.push_back(bounds[k].r.size() > 1
                           ? TransformArg{gathered_bounds[k].data(), inner_con}
                           : scalar_bound(bounds[k], name));
      try {
        unconstrain_leaf(s.write_transform->kind, leaf_dims, leaf.data(), args,
                         free_values.data() + base + b * inner_free);
      } catch (const CompileError&) {
        throw;
      } catch (const std::exception& e) {
        // stan-math describes the violation but not whose it is.
        refuse(std::string(e.what()) + " (starting value for " + name + ")");
      }
    }
    return true;
  };

  MirInterp in(funs_, "transform_inits", std::move(h));
  cur = &in;
  in.set_parent_env(base_env_.get());
  in.run(prog_->transform_inits);

  if ((int64_t)free_values.size() != total_free)
    refuse("the init section produced " + std::to_string(free_values.size()) +
           " free values, expected " + std::to_string(total_free));
  return free_values;
}

namespace {

const InitInterp& transform_inits_interp(const CompiledModel& cm) {
  if (!cm.transform_inits)
    throw std::runtime_error(
        "this model has no inverse parameter transforms: its MIR carries no "
        "transform_inits section");
  if (!cm.transform_inits->interp)
    throw std::runtime_error(
        "this model's inverse parameter transforms are unavailable: " +
        cm.transform_inits->truncated.value_or(""));
  return *cm.transform_inits->interp;
}

}  // namespace

void unconstrain_inits(const CompiledModel& cm,
                       const std::map<std::string, DataMap::Entry>& inits,
                       double* out) {
  // A thread that a binding starts has no autodiff stack, and a bound can
  // call a kernel that uses one, such as lkj_corr_cholesky_lpdf. A BridgeStan
  // handle serves many threads at once and has no stack to lend, so this
  // call makes its own, as compile_model does.
  std::optional<stan::math::ChainableStack> autodiff_stack_of_caller;
  if (thread_safe_build() && stan::math::ChainableStack::instance_ == nullptr)
    autodiff_stack_of_caller.emplace();
  const std::vector<double> unc = transform_inits_interp(cm).eval(inits);
  if ((int64_t)unc.size() != cm.n_unconstrained)
    throw std::runtime_error("the inverse transforms produced " +
                             std::to_string(unc.size()) +
                             " unconstrained values, expected " +
                             std::to_string(cm.n_unconstrained));
  std::copy(unc.begin(), unc.end(), out);
}

void unconstrain_inits_partial(
    const CompiledModel& cm, const std::map<std::string, DataMap::Entry>& inits,
    const double* fallback_q, size_t fallback_len, double* out,
    size_t out_len) {
  std::optional<stan::math::ChainableStack> autodiff_stack_of_caller;
  if (thread_safe_build() && stan::math::ChainableStack::instance_ == nullptr)
    autodiff_stack_of_caller.emplace();
  if ((int64_t)out_len != cm.n_unconstrained)
    throw std::invalid_argument(
        "out_q length " + std::to_string(out_len) +
        " does not match unconstrained parameter count " +
        std::to_string(cm.n_unconstrained));
  if (cm.n_unconstrained > 0 && out == nullptr)
    throw std::invalid_argument("null out_q in unconstrain_inits_partial");
  const std::vector<double> unc =
      transform_inits_interp(cm).eval_partial(inits, fallback_q, fallback_len);
  if ((int64_t)unc.size() != cm.n_unconstrained)
    throw std::runtime_error("the inverse transforms produced " +
                             std::to_string(unc.size()) +
                             " unconstrained values, expected " +
                             std::to_string(cm.n_unconstrained));
  if (!unc.empty()) std::copy(unc.begin(), unc.end(), out);
}

}  // namespace stanli
