#include "lower_internal.hpp"
#include "mir_reader_internal.hpp"

namespace stanli {
namespace lower_detail {

Lowering::BuiltinDispatch Lowering::resolve_builtin(const mir::Expr& e) {
  if (const auto higher_order = mir::higher_order_call(e)) {
    switch (higher_order->family) {
      case mir::HigherOrderFamily::ReduceSum:
        return {BuiltinFamily::ReduceSum};
      case mir::HigherOrderFamily::MapRect:
        return {BuiltinFamily::MapRect};
      case mir::HigherOrderFamily::Algebra:
        return {BuiltinFamily::Algebra};
      case mir::HigherOrderFamily::Ode:
        return {BuiltinFamily::Ode};
      case mir::HigherOrderFamily::Integrate1D:
        return {BuiltinFamily::Quadrature};
      case mir::HigherOrderFamily::Dae:
        return {BuiltinFamily::Dae};
    }
  }
  // Bespoke functions still own their semantic checks. This registry only
  // selects the handler, replacing the old sequence in which every family
  // was probed and declined in turn.
  static const std::unordered_map<std::string_view, BuiltinDispatch> kBuiltins =
      {
          {"multi_normal_rng", BuiltinFamily::MultiNormalRng},
          {"multi_normal_cholesky_rng", BuiltinFamily::MultiNormalRng},
          {"dirichlet_rng", BuiltinFamily::DirichletRng},
          {"categorical_rng", BuiltinFamily::CategoricalRng},
          {"poisson_binomial_rng", BuiltinFamily::CategoricalRng},
          {"categorical_logit_rng", BuiltinFamily::CategoricalRng},
          {"append_array", BuiltinFamily::AppendArray},
          {"Modulo__", BuiltinFamily::Elementwise},
          {"tcrossprod", BuiltinFamily::Matrix},
          {"diag_pre_multiply", BuiltinFamily::Matrix},
          {"diag_post_multiply", BuiltinFamily::Matrix},
          {"rep_matrix", BuiltinFamily::Matrix},
          {"gp_exp_quad_cov", BuiltinFamily::Matrix},
          {"gp_matern32_cov", BuiltinFamily::Matrix},
          {"gp_matern52_cov", BuiltinFamily::Matrix},
          {"gp_exponential_cov", BuiltinFamily::Matrix},
          {"gp_periodic_cov", BuiltinFamily::Matrix},
          {"quad_form_diag", BuiltinFamily::Matrix},
          {"append_row", BuiltinFamily::Matrix},
          {"append_col", BuiltinFamily::Matrix},
          {"rows", BuiltinFamily::ShapeQuery},
          {"cols", BuiltinFamily::ShapeQuery},
          {"size", BuiltinFamily::ShapeQuery},
          {"num_elements", BuiltinFamily::ShapeQuery},
          {"FnLength", BuiltinFamily::ShapeQuery},

      };
  const auto builtin = kBuiltins.find(e.name);
  if (builtin != kBuiltins.end()) return builtin->second;
  if (const FunctionSpec* registered = function_spec(e)) {
    if (registered->builtin() != nullptr) {
      // A registered scalar RNG routes to the stream-owning family, not
      // the pure-kernel dispatch a builtin descriptor normally selects.
      if (registered->builtin()->shape == BuiltinShapePolicy::Rng)
        return rng_dispatch(registered->builtin()->rng);
      return {BuiltinFamily::Elementwise, registered->builtin(), nullptr,
              std::nullopt, builtin_spec(e.name, e.args.size())};
    }
    return {BuiltinFamily::Density, nullptr, registered->density()};
  }
  // A known name whose concrete overload does not match a registry spec
  // may still have an established specialized path below (notably integer
  // operator spellings). Preserve that dispatch without attaching the
  // incompatible descriptor.
  if (function_registered(e.name))
    return {BuiltinFamily::Elementwise, nullptr, nullptr, std::nullopt,
            builtin_spec(e.name, e.args.size())};
  // Keep the scalar-RNG vocabulary in the shared classifier used by the
  // graph, interpreter, and runtime-region compiler. The selected family is
  // still carried into the handler, so dispatch performs this lookup once.
  if (const ScalarRng* rng = scalar_rng_family(e.name))
    return rng_dispatch(*rng);
  if (library_rng_spec(e.name)) return {BuiltinFamily::LibraryRng};
  if (ends_with(e.name, "_lpdf") || ends_with(e.name, "_lpmf") ||
      ends_with(e.name, "_cdf") || ends_with(e.name, "_ccdf") ||
      ends_with(e.name, "_lcdf") || ends_with(e.name, "_lccdf"))
    return {BuiltinFamily::Density};
  CallableTransformSpec transform;
  if (callable_transform(e.name, &transform))
    return {BuiltinFamily::CallableTransform};
  return {};
}
bool Lowering::expr_effectful(const mir::Expr& e) {
  return expr_effects(e) != 0;
}
Lowering::BuiltinDispatch Lowering::cached_resolve_builtin(const mir::Expr& e) {
  if (e.args.size() > 6 || e.unsized.leaf == mir::UnsizedLeaf::Unknown)
    return resolve_builtin(e);
  std::array<uint16_t, 6> arg_views{};
  for (size_t i = 0; i < e.args.size(); ++i) {
    if (e.args[i].unsized.leaf == mir::UnsizedLeaf::Unknown)
      return resolve_builtin(e);
    arg_views[i] = static_cast<uint16_t>(
        (static_cast<uint16_t>(e.args[i].unsized.depth) << 8) |
        static_cast<uint16_t>(e.args[i].unsized.leaf));
  }
  const uint16_t result_view =
      static_cast<uint16_t>((static_cast<uint16_t>(e.unsized.depth) << 8) |
                            static_cast<uint16_t>(e.unsized.leaf));
  const uint8_t arity = static_cast<uint8_t>(e.args.size());
  const uint8_t fn_lib = static_cast<uint8_t>(e.fn_lib);
  const uint8_t kind = static_cast<uint8_t>(e.kind);
  for (const BuiltinCacheEntry& entry : builtin_dispatch_cache) {
    if (entry.valid && entry.arity == arity &&
        entry.result_view == result_view && entry.fn_lib == fn_lib &&
        entry.kind == kind && entry.arg_views == arg_views &&
        entry.name == e.name)
      return entry.dispatch;
  }
  const BuiltinDispatch dispatch = resolve_builtin(e);
  BuiltinCacheEntry& slot =
      builtin_dispatch_cache[builtin_dispatch_next++ &
                             (builtin_dispatch_cache.size() - 1)];
  slot.name = e.name;
  slot.arg_views = arg_views;
  slot.result_view = result_view;
  slot.arity = arity;
  slot.fn_lib = fn_lib;
  slot.kind = kind;
  slot.dispatch = dispatch;
  slot.valid = true;
  return dispatch;
}

unsigned Lowering::expr_effects(const mir::Expr& e) {
  if (e.kind == mir::Expr::LitInt || e.kind == mir::Expr::LitReal) return 0;
  if (e.kind == mir::Expr::Var) {
    if (fun_defs.empty()) return 0;
    if (const mir::FunDef* callback = mir::find_function(fun_defs, e))
      return fun_effects(mir::function_key(*callback));
    return 0;
  }
  unsigned effects = 0;
  if (e.kind == mir::Expr::FunApp) {
    if (mir::stateful_intrinsic_kind(e)) effects |= kStatefulEffect;
    if (e.fn_suffix == mir::FnSuffix::Rng) effects |= kRngEffect;
    if (e.fn_lib == mir::Expr::Lib::UserDefined)
      effects |= fun_effects(mir::function_key(e));
    if (mir::is_reduce_sum(e) && reduce_sum_effectful(e))
      effects |= kStatefulEffect;
  }
  for (const auto& a : e.args) effects |= expr_effects(a);
  return effects;
}
bool Lowering::fun_effectful(const std::string& name) {
  return fun_effects(name) != 0;
}
unsigned Lowering::fun_effects(const std::string& name) {
  auto memo = effectful_cache.find(name);
  if (memo != effectful_cache.end()) return memo->second;

  // Recursion is not itself an observable effect.  Walk the complete
  // reachable call graph for this query, treating an edge back into the
  // active component as already being examined.  Memoize a node only when
  // its walk reached no function above it on the active path: inside an
  // effectful recursive component, a node's answer can depend on statements
  // that an outer frame has not visited yet.
  std::map<std::string, size_t> visiting;  // active path, name -> depth
  size_t highest_reached = SIZE_MAX;
  std::function<unsigned(const std::string&)> visit_fun;
  std::function<unsigned(const mir::Expr&)> visit_expr;
  std::function<unsigned(const mir::Stmt&)> visit_stmt;

  visit_fun = [&](const std::string& called) -> unsigned {
    auto known = effectful_cache.find(called);
    if (known != effectful_cache.end()) return known->second;
    const size_t depth = visiting.size();
    const auto [active, fresh] = visiting.emplace(called, depth);
    if (!fresh) {
      highest_reached = std::min(highest_reached, active->second);
      return 0;
    }
    const size_t outer_reached = highest_reached;
    highest_reached = SIZE_MAX;
    unsigned found = 0;
    auto f = fun_defs.find(called);
    if (f != fun_defs.end())
      for (const auto& s : f->second->body) found |= visit_stmt(s);
    visiting.erase(called);
    if (highest_reached >= depth) effectful_cache[called] = found;
    highest_reached = std::min(outer_reached, highest_reached);
    return found;
  };

  visit_expr = [&](const mir::Expr& e) -> unsigned {
    unsigned found = 0;
    if (mir::stateful_intrinsic_kind(e)) found |= kStatefulEffect;
    if (e.kind == mir::Expr::FunApp && e.fn_suffix == mir::FnSuffix::Rng)
      found |= kRngEffect;
    if (e.kind == mir::Expr::FunApp && e.fn_lib == mir::Expr::Lib::UserDefined)
      found |= visit_fun(mir::function_key(e));
    if (e.kind == mir::Expr::Var)
      if (const mir::FunDef* callback = mir::find_function(fun_defs, e))
        found |= visit_fun(mir::function_key(*callback));
    if (mir::is_reduce_sum(e)) {
      if (e.args.empty() || e.args[0].kind != mir::Expr::Var) {
        found |= kStatefulEffect;
      } else {
        const mir::FunDef* partial = mir::find_function(fun_defs, e.args[0]);
        if (partial == nullptr)
          found |= kStatefulEffect;
        else if (visit_fun(mir::function_key(*partial)))
          found |= kStatefulEffect;
      }
    }
    for (const auto& a : e.args) found |= visit_expr(a);
    return found;
  };

  visit_stmt = [&](const mir::Stmt& s) -> unsigned {
    unsigned found = 0;
    if (s.kind == mir::Stmt::TargetPE) found |= kStatefulEffect;
    if (message_action(mir::internal_name(s))) found |= kMessageEffect;
    if (const auto call = mir::user_defined_statement_call(s))
      found |= visit_expr(*call);
    for (const auto& e : s.fn_args) found |= visit_expr(e);
    if (s.has_init) found |= visit_expr(s.init);
    found |= visit_expr(s.rhs) | visit_expr(s.target) | visit_expr(s.lower) |
             visit_expr(s.upper) | visit_expr(s.cond);
    for (const auto& e : s.lhs_idx) found |= visit_expr(e);
    for (const auto& child : s.body) found |= visit_stmt(child);
    return found;
  };

  return visit_fun(name);
}
// Integer argument of a density/pmf: values must be known at compile
// time (int data, loop variables, or compile-time expressions).
// Whether an integer argument of a density call is not known while the
// graph is built: write_array then plans the call when it runs
// (OP_RUNTIME_INT_DENSITY).
bool Lowering::runtime_integer_arguments(const stanli::DensitySpec& spec,
                                         CallArguments& actuals) {
  for (size_t i = 0; i < actuals.size(); ++i) {
    if (spec.evaluation != stanli::DensityEvaluationPolicy::AllInteger &&
        i >= static_cast<size_t>(spec.integer_args))
      continue;
    try {
      (void)int_arg_values(actuals.at(i));
    } catch (const StanMathCompileError&) {
      throw;
    } catch (const CompileError&) {
      return true;
    }
  }
  return false;
}
Lowering::Val Lowering::lower_runtime_int_density(
    const mir::Expr& e, const stanli::DensitySpec& spec,
    CallArguments& actuals) {
  auto call = std::make_shared<stanli::RuntimeIntDensity>();
  call->spec = &spec;
  call->name = e.name;
  call->propto = propto(e);
  std::vector<int> reals;
  std::vector<Val> integers;
  int64_t offset = 0;
  for (size_t i = 0; i < actuals.size(); ++i) {
    LoweredArgument& actual = actuals.at(i);
    const mir::Expr& source = actual.expr();
    stanli::RuntimeIntDensity::Argument argument;
    argument.scalar = source.unsized.depth == 0;
    argument.data_only = source.data_only;
    const Val value = actual.value();
    if (has_runtime_shape(value))
      fail(e.name + ": an argument with a runtime extent", e.raw);
    if (spec.evaluation == stanli::DensityEvaluationPolicy::AllInteger ||
        i < static_cast<size_t>(spec.integer_args)) {
      if (source.unsized.leaf != mir::UnsizedLeaf::Int ||
          source.unsized.depth > 1)
        fail(e.name + ": expected an int or array[] int argument", e.raw);
      argument.integer = true;
      argument.offset = offset;
      argument.len = g.slots[value.slot].len;
      offset += argument.len;
      integers.push_back(value);
    } else {
      argument.plan.scalar = argument.scalar;
      argument.plan.data_only = source.data_only;
      argument.plan.shape = builtin_argument_shape(source, value);
      reals.push_back(value.slot);
    }
    call->arguments.push_back(std::move(argument));
  }
  if (reals.size() + 1 > 6) fail(e.name + ": too many arguments", e.raw);
  Val packed = integers.at(0);
  int64_t packed_len = g.slots[packed.slot].len;
  for (size_t k = 1; k < integers.size(); ++k) {
    packed_len += g.slots[integers[k].slot].len;
    packed = emit_value(OP_CONCAT2, {packed, integers[k]}, packed_len,
                        view_of(mir::UnsizedView{1, mir::UnsizedLeaf::Int}));
  }
  std::vector<int> ins{packed.slot};
  ins.insert(ins.end(), reals.begin(), reals.end());
  Val dv = emit_raw(OP_RUNTIME_INT_DENSITY, ins, 1, SlotInfo{0, 0, false}, {},
                    -1, false);
  g.ops.back().udata = call.get();
  g.udata_pool.push_back(std::move(call));
  dv.layout = ExpressionLayout::scalar();
  return dv;
}
std::vector<int> Lowering::int_arg_values(LoweredArgument& actual) {
  const mir::Expr& oc = actual.expr();
  const auto ints = [&](const DataMap::Entry& en) {
    return (en.is_int || oc.unsized.leaf == mir::UnsizedLeaf::Int) &&
           en.i.size() == en.r.size();
  };
  if (oc.kind == mir::Expr::Var) {
    DataMap::Entry* en = td.find(oc.name);
    if (en && ints(*en)) return en->i;
    if (int_env.count(oc.name)) return {static_cast<int>(int_env[oc.name])};
  }
  if (oc.kind == mir::Expr::LitInt) return {static_cast<int>(oc.lit_i)};
  // The graph runs the effects of the argument on every evaluation, and its
  // value may still be known now.
  if (expr_effectful(oc))
    if (const DataMap::Entry* en = actual.observation(); en && ints(*en))
      return en->i;
  if (oc.kind == mir::Expr::Indexed ||
      (oc.kind == mir::Expr::FunApp && oc.unsized.depth > 0)) {
    // May be a slice (y[i] on a 2-D array yields a whole row), so
    // evaluate through the data interpreter, not scalar eval_int.
    DataMap::Entry v = eval_pure(oc, "an integer density argument");
    if (ints(v)) return v.i;
  }
  if (oc.kind == mir::Expr::FunApp) {
    // Compile-time int expression (e.g. sum(y[n]) under an unrolled loop).
    return {static_cast<int>(eval_int(oc))};
  }
  fail("int argument must be int data (kind=" + std::to_string((int)oc.kind) +
           " type=" + mir::type_spelling(oc.unsized) + ")",
       oc.raw);
}
// Stan's bound transforms, callable as ordinary functions rather than
// written on a declaration. `<t>_constrain(x, bounds...)` is the value
// half of the declaration transform, `<t>_jacobian(...)` is the same
// value and also adds the transform's log absolute jacobian determinant
// to the target, and `<t>_unconstrain(y, bounds...)` is the inverse.
//
// stanc3 marks the jacobian direction with an FnJacobian suffix and emits
// no separate target statement for it, so the increment has to come from
// here -- and only in log_prob, because the generated model instantiates
// write_array with `jacobian__ = false`, which drops it.
//
// Argument 0 always carries the result's shape: every signature in the
// library pairs it either with scalar bounds or with bounds of exactly
// its own type, and none of them widens a scalar first argument against a
// container bound.
std::optional<Lowering::Val> Lowering::lower_callable_transform(
    const mir::Expr& e, CallArguments& actuals) {
  CallableTransformSpec tr;
  if (!callable_transform(e.name, &tr)) return std::nullopt;
  actuals.require_arity(tr.arity);

  if (tr.structured) {
    if (tr.direction == TransformDirection::Unconstrain)
      return lower_program_expression(e);
    Val raw = actuals.at(0).value();
    ViewKind leaf = raw.si.kind;
    std::vector<int64_t> dims;
    if (is_array(raw.si)) {
      const ArrayShape& a = array_shape(raw.si);
      dims = a.dims;
      leaf = a.leaf;
    } else if (is_matrix(raw.si)) {
      dims = {raw.si.rows, raw.si.cols};
    } else if (is_vector(raw.si) || is_row_vector(raw.si)) {
      dims = {g.slots[raw.slot].len};
    }
    const size_t rank = (size_t)leaf_rank(leaf);
    if (rank == 0 || dims.size() < rank)
      fail(e.name + ": first argument has an invalid container type", e.raw);
    const size_t outer_rank = dims.size() - rank;
    std::vector<int64_t> outer(dims.begin(), dims.begin() + outer_rank);
    const int64_t batch = checked_product(outer, e.name + " batch");
    int64_t raw_rows = leaf == ViewKind::Matrix ? dims[dims.size() - 2] : 0;
    int64_t raw_cols = leaf == ViewKind::Matrix ? dims.back() : 0;
    int64_t out_rows = 0, out_cols = 0;
    ViewKind out_leaf = leaf;
    uint16_t opcode = tr.opcode;

    switch (tr.kind) {
      case CallableTransformKind::Ordered:
      case CallableTransformKind::PositiveOrdered:
        if (leaf != ViewKind::Vector) fail(e.name + ": expected vector", e.raw);
        out_rows = dims.back();
        break;
      case CallableTransformKind::Simplex:
        if (leaf != ViewKind::Vector) fail(e.name + ": expected vector", e.raw);
        out_rows = dims.back() + 1;
        break;
      case CallableTransformKind::UnitVector:
        if (leaf != ViewKind::Vector) fail(e.name + ": expected vector", e.raw);
        out_rows = dims.back();
        break;
      case CallableTransformKind::SumToZero:
        if (leaf == ViewKind::Vector) {
          out_rows = dims.back() + 1;
        } else if (leaf == ViewKind::Matrix) {
          out_rows = raw_rows + 1;
          out_cols = raw_cols + 1;
          opcode = OP_CONSTRAIN_SUM_TO_ZERO_MAT;
        } else {
          fail(e.name + ": expected vector or matrix", e.raw);
        }
        break;
      case CallableTransformKind::StochasticColumn:
      case CallableTransformKind::StochasticRow:
        if (leaf != ViewKind::Matrix) fail(e.name + ": expected matrix", e.raw);
        out_rows =
            raw_rows + (tr.kind == CallableTransformKind::StochasticColumn);
        out_cols = raw_cols + (tr.kind == CallableTransformKind::StochasticRow);
        break;
      case CallableTransformKind::CholeskyFactorCorr:
      case CallableTransformKind::CorrMatrix:
      case CallableTransformKind::CovMatrix: {
        if (leaf != ViewKind::Vector) fail(e.name + ": expected vector", e.raw);
        const int64_t k =
            actuals.at(1).require_constant_int("matrix dimension");
        out_leaf = ViewKind::Matrix;
        out_rows = out_cols = k;
        break;
      }
      case CallableTransformKind::CholeskyFactorCov:
        if (leaf != ViewKind::Vector) fail(e.name + ": expected vector", e.raw);
        out_leaf = ViewKind::Matrix;
        out_rows = actuals.at(1).require_constant_int("matrix rows");
        out_cols = actuals.at(2).require_constant_int("matrix columns");
        break;
      default:
        fail(e.name + ": invalid structured transform", e.raw);
    }
    if (out_rows < 0 || out_cols < 0)
      fail(e.name + ": negative result dimension", e.raw);
    const int64_t inner_raw =
        leaf == ViewKind::Matrix
            ? checked_product({raw_rows, raw_cols}, e.name + " raw matrix")
            : dims.back();
    const int64_t inner_con =
        out_leaf == ViewKind::Matrix
            ? checked_product({out_rows, out_cols}, e.name)
            : out_rows;
    const int64_t out_len = checked_product({batch, inner_con}, e.name);
    SlotInfo si;
    if (outer_rank != 0) {
      outer.push_back(out_rows);
      if (out_leaf == ViewKind::Matrix) outer.push_back(out_cols);
      si = array_view(std::move(outer), out_leaf, raw.si.param_free);
    } else if (out_leaf == ViewKind::Matrix) {
      si = matrix_view(out_rows, out_cols, raw.si.param_free);
    } else {
      si = view_of(mir::UnsizedView{0, out_leaf == ViewKind::RowVector
                                           ? mir::UnsizedLeaf::RowVector
                                           : mir::UnsizedLeaf::Vector});
      si.param_free = raw.si.param_free;
    }
    std::vector<int> idata = {
        checked_immediate(batch, e.name + " batch"),
        checked_immediate(inner_raw, e.name + " raw leaf"),
        checked_immediate(out_leaf == ViewKind::Matrix ? out_rows : inner_con,
                          e.name + " result rows")};
    if (out_leaf == ViewKind::Matrix)
      idata.push_back(checked_immediate(out_cols, e.name + " result columns"));
    const int jac = add_slot(1, false);
    Val v = emit_raw(opcode, {raw.slot}, out_len, si, std::move(idata), jac,
                     raw.autodiff);
    if (opcode == OP_CONSTRAIN_UNIT_VECTOR && !raw.autodiff)
      g.ops.back().variant = kUnitVectorChecksNorm;
    v.layout = owning_layout(si);
    if (tr.direction == TransformDirection::Jacobian && !in_write_array)
      push_target_term(jac);
    return v;
  }

  std::vector<Val> a;
  a.reserve(actuals.size());
  for (size_t i = 0; i < actuals.size(); ++i)
    a.push_back(actuals.at(i).value());
  const int64_t n = g.slots[a[0].slot].len;
  SlotInfo si = a[0].si;
  std::vector<int> ins;
  bool autodiff = false;
  for (const Val& v : a) {
    const int64_t len = g.slots[v.slot].len;
    if (len != 1 && len != n)
      fail(e.name + ": bound is neither one value nor one per element", e.raw);
    si.param_free = si.param_free && v.si.param_free;
    autodiff = autodiff || v.autodiff;
    ins.push_back(v.slot);
  }

  if (tr.direction == TransformDirection::Unconstrain) {
    // Stan Math's lb_free and ub_free are the identity against an infinite
    // bound, and lub_free with one infinite bound is the other one-sided
    // transform. A bound known now decides which applies.
    const auto infinite = [&](size_t k, double inf) -> std::optional<bool> {
      const DataMap::Entry* bound = actuals.at(k).observation();
      if (bound == nullptr) return false;
      const auto hits = std::count(bound->r.begin(), bound->r.end(), inf);
      if (hits == 0) return false;
      if (hits == (long)bound->r.size()) return true;
      return std::nullopt;
    };
    constexpr double inf = std::numeric_limits<double>::infinity();
    uint16_t opcode = tr.opcode;
    std::optional<bool> lb_inf = false, ub_inf = false;
    if (opcode == OP_CONSTRAIN_LOWER) lb_inf = infinite(1, -inf);
    if (opcode == OP_CONSTRAIN_UPPER) ub_inf = infinite(1, inf);
    if (opcode == OP_CONSTRAIN_LU) {
      lb_inf = infinite(1, -inf);
      ub_inf = infinite(2, inf);
    }
    if (!lb_inf || !ub_inf)
      fail(e.name +
               ": a bound that is infinite for some elements only is "
               "unsupported",
           e.raw);
    if (opcode == OP_CONSTRAIN_LU && *lb_inf != *ub_inf) {
      if (*lb_inf)
        a.erase(a.begin() + 1);
      else
        a.pop_back();
      opcode = *lb_inf ? OP_CONSTRAIN_UPPER : OP_CONSTRAIN_LOWER;
    } else if (*lb_inf || *ub_inf) {
      return a[0];
    }
    return free_transform(opcode, a, si, n);
  }
  // The declaration kernels, unchanged: they carry the arithmetic that was
  // measured against stan-math's rev overloads, which composing exp,
  // inv_logit, and fma out of the elementwise ops would not reproduce.
  // They always write the jacobian, so `_constrain` allocates the output
  // and simply leaves it unrooted -- no term reaches the target, and its
  // adjoint stays zero, which is exactly the no-lp overload's gradient.
  const int jac = add_slot(1, /*is_param=*/false);
  Val v = emit_raw(tr.opcode, ins, n, si, offset_multiplier_rows(tr.kind, si),
                   jac, autodiff);
  v.layout = owning_layout(si);
  if (tr.direction == TransformDirection::Jacobian && !in_write_array)
    push_target_term(jac);
  return v;
}
// The inverse transforms. stan-math has no rev overloads for these: its
// `log(y - lb)` is ordinary var arithmetic, which is what these
// elementwise ops emit, so the composition is the reference rather than an
// approximation of it, and no new kernel is needed.
std::vector<int> Lowering::offset_multiplier_rows(CallableTransformKind kind,
                                                  const SlotInfo& si) {
  if (kind != CallableTransformKind::OffsetMultiplier || !is_matrix(si))
    return {};
  return {checked_immediate(si.rows, "offset_multiplier rows")};
}
Lowering::Val Lowering::free_transform(uint16_t opcode,
                                       const std::vector<Val>& a, SlotInfo si,
                                       int64_t n) {
  // An intermediate keeps the argument's logical view only when it is as
  // wide as the argument; `ub - lb` on two scalars is one value.
  const auto elt = [&](uint16_t op, const Val& x, const Val& y) {
    const int64_t w = std::max(g.slots[x.slot].len, g.slots[y.slot].len);
    return with_layout(emit_value(op, {x, y}, w, w == n ? si : SlotInfo{}),
                       elementwise_layout({x, y}));
  };
  const auto un = [&](uint16_t op, const Val& x) {
    return with_layout(emit_value(op, {x}, g.slots[x.slot].len, x.si),
                       elementwise_layout({x}));
  };
  const auto check = [&](uint16_t op, const char* name) {
    auto spec = std::make_shared<BoundCheckSpec>();
    spec->name = name;
    spec->bound_is_scalar = g.slots[a[1].slot].len == 1;
    spec->shapes_match = true;
    (void)emit_value(op, {a[0], a[1]}, 1);
    g.ops.back().udata = spec.get();
    g.udata_pool.push_back(std::move(spec));
  };
  switch (opcode) {
    case OP_CONSTRAIN_LOWER:  // lb_free: log(y - lb)
      check(OP_CHECK_LOWER, "lb_free: Lower bounded variable");
      return un(OP_LOGV, elt(OP_SUB, a[0], a[1]));
    case OP_CONSTRAIN_UPPER:  // ub_free: log(ub - y)
      check(OP_CHECK_UPPER, "ub_free: Upper bounded variable");
      return un(OP_LOGV, elt(OP_SUB, a[1], a[0]));
    case OP_CONSTRAIN_LU:  // lub_free: logit((y - lb) / (ub - lb))
      (void)emit_value(OP_CHECK_LUB_FREE, {a[0], a[1], a[2]}, 1);
      return un(OP_LOGIT,
                elt(OP_DIV, elt(OP_SUB, a[0], a[1]), elt(OP_SUB, a[2], a[1])));
    default:  // offset_multiplier_free: (y - mu) / sigma
      (void)emit_value(
          OP_CHECK_OFFSET_MULTIPLIER, {a[1], a[2]}, 1, {},
          offset_multiplier_rows(CallableTransformKind::OffsetMultiplier, si));
      return elt(OP_DIV, elt(OP_SUB, a[0], a[1]), a[2]);
  }
}
namespace {

bool contains_return(const mir::Stmt& s) {
  if (s.kind == mir::Stmt::Return) return true;
  for (const auto& child : s.body)
    if (contains_return(child)) return true;
  return false;
}

bool return_in_loop(const mir::Stmt& s, bool in_loop) {
  if (s.kind == mir::Stmt::Return) return in_loop;
  const bool loop =
      in_loop || s.kind == mir::Stmt::For || s.kind == mir::Stmt::While;
  for (const auto& child : s.body)
    if (return_in_loop(child, loop)) return true;
  return false;
}

bool return_in_branch(const mir::Stmt& s) {
  if (s.kind == mir::Stmt::IfElse) return contains_return(s);
  for (const auto& child : s.body)
    if (return_in_branch(child)) return true;
  return false;
}

bool non_tail_return(const mir::Stmt& s, bool tail);

bool non_tail_return(const std::vector<mir::Stmt>& body, bool tail) {
  for (size_t i = 0; i < body.size(); ++i)
    if (non_tail_return(body[i], tail && i + 1 == body.size())) return true;
  return false;
}

bool non_tail_return(const mir::Stmt& s, bool tail) {
  switch (s.kind) {
    case mir::Stmt::Return:
      return !tail;
    case mir::Stmt::Block:
    case mir::Stmt::SList:
      return non_tail_return(s.body, tail);
    case mir::Stmt::IfElse:
      if (!tail || s.body.size() < 2) return contains_return(s);
      for (const auto& arm : s.body)
        if (non_tail_return(arm, true)) return true;
      return false;
    default:
      return contains_return(s);
  }
}

// Each return assigns the results. With `leave`, it also breaks out of the
// single pass. A return inside a loop also sets `exited`, and each loop that
// holds one is followed by `if (exited) break;` so the break reaches the
// single pass.
mir::Stmt rewrite_returns(const mir::Stmt& s,
                          const std::vector<std::string>& results,
                          const std::string& exited, bool leave) {
  mir::Expr flag;
  flag.kind = mir::Expr::Var;
  flag.name = exited;
  flag.unsized = {0, mir::UnsizedLeaf::Int};
  mir::Stmt exit;
  exit.kind = mir::Stmt::Break;
  if (s.kind != mir::Stmt::Return) {
    mir::Stmt out = s;
    for (auto& child : out.body)
      child = rewrite_returns(child, results, exited, leave);
    if (exited.empty() || !contains_return(s) ||
        (s.kind != mir::Stmt::For && s.kind != mir::Stmt::While))
      return out;
    mir::Stmt stop;
    stop.kind = mir::Stmt::IfElse;
    stop.cond = flag;
    stop.body.push_back(exit);
    mir::Stmt both;
    both.kind = mir::Stmt::SList;
    both.body.push_back(std::move(out));
    both.body.push_back(std::move(stop));
    return both;
  }
  mir::Stmt block;
  block.kind = mir::Stmt::Block;
  if (!exited.empty()) {
    mir::Expr one;
    one.kind = mir::Expr::LitInt;
    one.lit_i = 1;
    one.unsized = {0, mir::UnsizedLeaf::Int};
    one.data_only = true;
    mir::Stmt set;
    set.kind = mir::Stmt::Assignment;
    set.lhs = exited;
    set.rhs = std::move(one);
    block.body.push_back(std::move(set));
  }
  const auto assign = [&](const std::string& lhs, const mir::Expr& rhs) {
    mir::Stmt assignment;
    assignment.kind = mir::Stmt::Assignment;
    assignment.lhs = lhs;
    assignment.rhs = rhs;
    block.body.push_back(std::move(assignment));
  };
  if (s.has_init) assign(results.at(0), s.rhs);
  for (size_t k = 0; k < s.fn_args.size(); ++k)
    assign(results.at(k), s.fn_args[k]);
  if (leave) block.body.push_back(std::move(exit));
  return block;
}

// stanc's inliner form: one pass of a loop, each return an assignment and a
// break, then one return of the results. When every return is in tail
// position, nothing follows it, so the assignments need no loop.
std::vector<mir::Stmt> single_exit_body(const mir::FunDef& f,
                                        const mir::Expr& call) {
  // A shape error inside the body names these variables, so they read as
  // the function's results; Stan names cannot hold spaces.
  std::vector<std::string> results;
  std::vector<mir::Stmt> decls;
  mir::Stmt ret;
  ret.kind = mir::Stmt::Return;
  const bool one_result = f.results.size() == 1;
  for (size_t k = 0; k < f.results.size(); ++k) {
    results.push_back(one_result ? "the result of " + f.name
                                 : "part " + std::to_string(k + 1) +
                                       " of the result of " + f.name);
    mir::Stmt decl;
    decl.kind = mir::Stmt::Decl;
    decl.decl_id = results.back();
    decl.decl_type = mir::detail::unsized_declaration(
        one_result ? call.unsized : f.results[k], "");
    decls.push_back(std::move(decl));
    mir::Expr value;
    value.kind = mir::Expr::Var;
    value.name = results.back();
    value.unsized = decls.back().decl_type.unsized;
    if (one_result) {
      ret.has_init = true;
      ret.rhs = std::move(value);
    } else {
      ret.fn_args.push_back(std::move(value));
    }
  }
  mir::Expr one;
  one.kind = mir::Expr::LitInt;
  one.lit_i = 1;
  one.unsized = {0, mir::UnsizedLeaf::Int};
  one.data_only = true;
  mir::Stmt pass;
  pass.kind = mir::Stmt::For;
  pass.loopvar = "__stanli_" + f.name + "_pass";
  pass.lower = one;
  pass.upper = one;
  bool looped = false;
  for (const auto& st : f.body) looped = looped || return_in_loop(st, false);
  const std::string exited = looped ? "__stanli_" + f.name + "_exited" : "";
  const bool tail_only = !non_tail_return(f.body, true);
  mir::Stmt body;
  body.kind = mir::Stmt::Block;
  for (const auto& st : f.body)
    body.body.push_back(rewrite_returns(st, results, exited, !tail_only));
  pass.body.push_back(std::move(body));
  // A void function has no result to declare or return.
  const bool has_result = !f.results.empty();
  std::vector<mir::Stmt> out = std::move(decls);
  if (looped) {
    mir::Stmt flag;
    flag.kind = mir::Stmt::Decl;
    flag.decl_id = exited;
    flag.decl_type.base = "SInt";
    mir::Stmt clear;
    clear.kind = mir::Stmt::Assignment;
    clear.lhs = exited;
    clear.rhs = one;
    clear.rhs.lit_i = 0;
    out.push_back(std::move(flag));
    out.push_back(std::move(clear));
  }
  out.push_back(tail_only ? std::move(pass.body[0]) : std::move(pass));
  if (has_result) out.push_back(std::move(ret));
  return out;
}

// Mark e as stanc would if the formals in `data` had the `data` qualifier: a
// Var of such a formal is data, and so is an expression whose operands are
// all data. Returns whether e is data.
bool mark_data(mir::Expr& e, const std::set<std::string>& data) {
  bool operands = !e.args.empty();
  for (mir::Expr& a : e.args) operands = mark_data(a, data) && operands;
  if (!e.data_only && e.kind == mir::Expr::Var)
    e.data_only = data.count(e.name) != 0;
  else if (!e.data_only && operands && e.kind != mir::Expr::Unsupported)
    e.data_only = true;
  return e.data_only || e.kind == mir::Expr::IndexAll;
}

void mark_data(mir::Stmt& s, const std::set<std::string>& data) {
  for (mir::Expr* e : {&s.init, &s.rhs, &s.target, &s.lower, &s.upper, &s.cond})
    mark_data(*e, data);
  for (auto* list : {&s.read_dims, &s.lhs_idx, &s.fn_args, &s.decl_type.dims})
    for (mir::Expr& e : *list) mark_data(e, data);
  for (mir::Stmt& child : s.body) mark_data(child, data);
}

}  // namespace

std::shared_ptr<mir::FunDef> Lowering::call_site_def(
    const mir::FunDef& f, const std::vector<mir::Expr>& args) const {
  std::vector<bool> mask(f.arg_names.size());
  std::set<std::string> data;
  for (size_t i = 0; i < mask.size() && i < args.size(); ++i)
    if (args[i].data_only && f.arg_views[i].leaf != mir::UnsizedLeaf::Int &&
        !(i < f.arg_data_only.size() && f.arg_data_only[i])) {
      mask[i] = true;
      data.insert(f.arg_names[i]);
    }
  if (data.empty()) return nullptr;
  auto& def = call_site_defs[{&f, std::move(mask)}];
  if (!def) {
    def = std::make_shared<mir::FunDef>(f);
    for (mir::Stmt& s : def->body) mark_data(s, data);
  }
  return def;
}

// Inline a user-defined function at its call site: arguments are lowered
// in the caller's scope, bound under the parameter names in a shadowed
// scope, and the body lowers like any other statements (loops unroll,
// data-only conditions resolve). Return ends the body with the result.
Lowering::Val Lowering::lower_call_udf(const mir::Expr& e,
                                       const std::function<void()>& before_body,
                                       const UdfSpecialization& specialize,
                                       std::vector<Val>* results) {
  auto it = fun_defs.find(mir::function_key(e));
  if (it == fun_defs.end()) fail("unknown function " + e.name, e.raw);
  const auto specialized = call_site_def(*it->second, e.args);
  if (specialized && pooled_call_site_defs.insert(specialized.get()).second)
    g.udata_pool.push_back(specialized);
  const mir::FunDef& f = specialized ? *specialized : *it->second;
  if ((f.results.size() > 1) != (results != nullptr))
    fail(e.name + (results ? " does not return several values"
                           : " returns several values; only a MultiAssign "
                             "can call it"),
         e.raw);
  CallArguments actuals(*this, e);
  actuals.require_arity(f.arg_names.size());
  std::vector<UdfBinding> binds(actuals.size());
  for (size_t i = 0; i < actuals.size(); ++i) {
    LoweredArgument& actual = actuals.at(i);
    const mir::Expr& a = actual.expr();
    binds[i].formal_data_only =
        i < f.arg_data_only.size() && f.arg_data_only[i];
    if (!region_current && a.data_only &&
        mir::is_unsized(a, mir::UnsizedLeaf::Int)) {
      try {
        binds[i].iv = actual.require_constant_int("integer argument");
        binds[i].is_int = true;
      } catch (const CompileError&) {
        if (!needs_runtime_value(a)) throw;
      }
    }
    if (!binds[i].is_int) {
      binds[i].v = actual.value();
      if (const DataMap::Entry* en = actual.observation()) binds[i].data = *en;
      // The formal keeps the caller's proof of the integer's range, which
      // can size the callee's runtime-sized locals.
      if (region_current && mir::is_unsized(a, mir::UnsizedLeaf::Int) &&
          !int_ranges.count(binds[i].v.slot))
        if (const auto range = region_range(a))
          set_int_range(binds[i].v, range->lo, range->hi);
    }
    if (!in_write_array && binds[i].formal_data_only && !binds[i].is_int &&
        (binds[i].v.autodiff || !binds[i].v.si.param_free))
      fail(e.name + ": data-only argument depends on a parameter", e.raw);
  }
  // Higher-order calls may validate after evaluating all actual arguments
  // but before entering the user body (reduce_sum's grainsize check).
  if (before_body) before_body();
  if (specialize)
    if (auto result = specialize(binds)) return *result;
  // Inlining is the only way a user function runs in a compiled section, so
  // the cap is a backstop against runaway recursion, not a choice of path:
  // compiles run on a large stack (large_stack.hpp), and a chain of 250
  // one-line functions (tests/fixtures/wapar_deep.stan) fits well within it.
  if (++udf_depth > kMaxUdfDepth) {
    --udf_depth;
    fail("UDF recursion too deep in " + e.name);
  }
  auto sc_saved = std::move(scope);
  auto region_cells_saved = region_cells;
  const int region_depth_saved = region_control_depth;
  if (region_current) {
    region_cells.clear();
    region_control_depth = 0;
  }
  auto formal_autodiff_saved = std::move(udf_formal_autodiff);
  auto ie_saved = std::move(int_env);
  auto decls_saved = std::move(decls);
  auto il_saved = std::move(int_locals);
  auto env_saved = std::move(td.env());
  auto journal_saved = std::move(td_journal);
  scope.clear();
  udf_formal_autodiff.clear();
  int_env.clear();
  decls.clear();
  int_locals.clear();
  td.env().clear();
  const bool propto_saved = td.propto_context();
  const bool autodiff_saved = udf_autodiff_ctx;
  const bool known_static_saved = write_array_known_static;
  write_array_known_static = false;
  td.set_propto_context(propto_saved && mir::inherits_propto(e));
  udf_autodiff_ctx = false;
  for (size_t i = 0; i < binds.size(); ++i)
    if (!binds[i].is_int && f.arg_views[i].leaf != mir::UnsizedLeaf::Int)
      udf_autodiff_ctx = udf_autodiff_ctx || binds[i].v.autodiff;
  const ScopeExit restore{[&] {
    td.set_propto_context(propto_saved);
    udf_autodiff_ctx = autodiff_saved;
    write_array_known_static = known_static_saved;
    scope = std::move(sc_saved);
    region_cells = std::move(region_cells_saved);
    region_control_depth = region_depth_saved;
    udf_formal_autodiff = std::move(formal_autodiff_saved);
    int_env = std::move(ie_saved);
    decls = std::move(decls_saved);
    int_locals = std::move(il_saved);
    td.env() = std::move(env_saved);
    td_journal = std::move(journal_saved);
    --udf_depth;
  }};
  for (size_t i = 0; i < binds.size(); ++i) {
    const std::string& name = f.arg_names[i];
    // Bind whenever the argument's value is computable at compile time,
    // not just when the MIR flags it DataOnly: a function may take a data
    // array without the `data` qualifier, and its body still asks for
    // shapes and sizes. Parameter expressions simply fail to evaluate.
    if (binds[i].data) {
      DataMap::Entry en = *binds[i].data;
      td.env()[name] = std::move(en);
    }
    if (binds[i].is_int) {
      int_env[name] = binds[i].iv;
    } else {
      scope[name] = binds[i].v;
      udf_formal_autodiff[name] = binds[i].v.autodiff;
      decls[name] = DeclView{g.slots[binds[i].v.slot].len, binds[i].v.autodiff,
                             binds[i].v.si};
    }
  }
  const std::vector<mir::Stmt>* body = &f.body;
  bool rewritten_body = false;
  if (non_tail_return(f.body, true) ||
      std::any_of(f.body.begin(), f.body.end(), return_in_branch)) {
    auto rewritten =
        std::make_shared<std::vector<mir::Stmt>>(single_exit_body(f, e));
    g.udata_pool.push_back(rewritten);
    body = rewritten.get();
    rewritten_body = true;
  }
  if (in_write_array && scanned_calls.empty()) {
    std::string key;
    const auto append = [&](const void* bytes, size_t n) {
      key.append(static_cast<const char*>(bytes), n);
    };
    const auto append_vector = [&](const auto& v) {
      const size_t n = v.size();
      append(&n, sizeof n);
      if (n) append(v.data(), n * sizeof v[0]);
    };
    const mir::FunDef* const def = &f;
    append(&def, sizeof def);
    const bool flags[3] = {region_current != nullptr, data_extent_scope,
                           rewritten_body};
    append(&while_unroll_depth, sizeof while_unroll_depth);
    append(&structured_outer_depth, sizeof structured_outer_depth);
    const int policy = static_cast<int>(structured_policy);
    append(&policy, sizeof policy);
    append(flags, sizeof flags);
    for (size_t i = 0; i < binds.size(); ++i) {
      const char tags[3] = {binds[i].is_int ? 'i' : '-',
                            binds[i].data ? 'd' : '-',
                            !binds[i].is_int ? 'v' : '-'};
      append(tags, sizeof tags);
      if (binds[i].is_int) append(&binds[i].iv, sizeof(long));
      if (const auto& d = binds[i].data) {
        append(&d->is_int, sizeof d->is_int);
        append_vector(d->dims);
        append_vector(d->r);
        append_vector(d->i);
      }
      if (!binds[i].is_int) {
        const Val& v = binds[i].v;
        const int64_t shape[6] = {g.slots[v.slot].len,
                                  v.si.rows,
                                  v.si.cols,
                                  v.si.param_free,
                                  static_cast<int64_t>(v.si.kind),
                                  v.autodiff ? 1 : 0};
        append(shape, sizeof shape);
        append(&v.si.shape, sizeof v.si.shape);
      }
    }
    const auto known = udf_static_scan_cache.find(key);
    if (known != udf_static_scan_cache.end()) {
      if (!known->second) write_array_known_static = true;
    } else {
      control_scan_steps = 0;
      call_scan_partial = false;
      ++scan_env_epoch;
      const bool needs = scan_block(
          *body,
          [&](const mir::Stmt& child) { return needs_runtime_control(child); },
          /*skip_structured_wa_for=*/true);
      if (!call_scan_partial)
        udf_static_scan_cache.emplace(std::move(key), needs);
      if (!needs) write_array_known_static = true;
    }
  }
  // CmdStan passes the CALLER's propto__ value into a user density.
  const Flow flow = lower_stmts(*body);
  if (flow == Flow::Break || flow == Flow::Continue)
    fail(e.name + ": break or continue outside a loop");
  if (results) {
    if (flow != Flow::Return || return_values.size() != f.results.size())
      fail(e.name + ": no return values on the executed path");
    for (size_t k = 0; k < return_values.size(); ++k) {
      Val& value = return_values[k];
      value.autodiff =
          f.results[k].leaf != mir::UnsizedLeaf::Int && udf_autodiff_ctx;
      value.layout = owning_layout(value.si);
    }
    *results = std::move(return_values);
    return_values.clear();
    return {};
  }
  if (e.unsized.leaf == mir::UnsizedLeaf::Unknown)
    return {};  // a void function called as a statement
  if (flow != Flow::Return)
    fail(e.name + ": no return value on the executed path");
  Val ret = std::move(return_value);
  ret.autodiff = e.unsized.leaf != mir::UnsizedLeaf::Int && udf_autodiff_ctx;
  ret.layout = owning_layout(ret.si);
  return ret;
}
// A matrix indexed by a runtime-length array inside a retained loop, as in
// `x[rows] * beta`, keeps its capacity rows and stores its live rows packed
// at the front. The product is stored the same way, and the kernels take
// their live row count from the output extent. A slice such as
// `L[g, :n, :n]` also has runtime columns. Their extent and the vector's are
// often separate slots holding the same value, so the kernels compare them on
// each execution, as Stan's multiply does.
Lowering::Val Lowering::lower_runtime_rows_matvec(
    const Val& a, const Val& b, const BuiltinProductMap& map) {
  if (!is_matrix(a.si) || a.runtime_dims.size() != 2 || a.runtime_dims[0] < 0)
    fail("OP_MATVEC/OP_GEMM: needs a runtime row extent");
  const int extent = a.runtime_dims[0], cols = a.runtime_dims[1];
  const int b_extent =
      has_runtime_shape(b) ? one_runtime_extent(b, "multiply") : -1;
  if ((cols >= 0) != (b_extent >= 0))
    fail("OP_MATVEC/OP_GEMM: needs matching runtime inner extents");
  const bool matvec = a.si.param_free && b.si.kind == ViewKind::Vector;
  std::vector<int> idata{(int)map.m, (int)map.k};
  if (!matvec) idata.push_back(1);
  std::vector<int> inputs{a.slot, b.slot, extent};
  if (cols >= 0) {
    idata.push_back(1);
    inputs.insert(inputs.end(), {cols, b_extent});
  }
  SlotInfo si = view_of(mir::UnsizedView{0, mir::UnsizedLeaf::Vector});
  si.param_free = a.si.param_free && b.si.param_free;
  Val result = emit_raw(matvec ? OP_MATVEC : OP_GEMM, std::move(inputs), map.m,
                        si, std::move(idata), -1, a.autodiff || b.autodiff);
  Op& op = g.ops.back();
  op.dyn_capacity = map.m;
  op.dyn_extent_in = 2;
  op.dyn_lengths = kDynamicLengthOutput;
  result.runtime_dims = {extent};
  return with_layout(result, owning_layout(si));
}
// wiener_lpdf's five- and seven-parameter forms and the wiener cdfs, each with
// an optional precision. The real arguments are all scalars or all vectors of
// one length.
Lowering::Val Lowering::lower_wiener_packed(const mir::Expr& e,
                                            CallArguments& actuals,
                                            const WienerForm& form) {
  const int nargs = form.reals;
  std::vector<Val> args;
  for (int k = 0; k < nargs; ++k) args.push_back(actuals.at(k).value());
  int64_t lanes = 1;
  for (const Val& v : args) lanes = std::max(lanes, g.slots[v.slot].len);
  int active = 0;
  for (int k = 0; k < nargs; ++k) {
    if (g.slots[args[k].slot].len != lanes)
      fail(e.name + ": arguments differ in length", e.raw);
    if (!args[k].si.param_free) active |= 1 << k;
  }
  Val packed = args[0];
  for (int k = 1; k < nargs; ++k)
    packed = emit_value(OP_CONCAT2, {packed, args[k]}, (k + 1) * lanes);
  const Val precision = form.has_precision ? actuals.at(nargs).value()
                                           : constant(form.default_precision);
  const bool propto_density = form.kind == WienerKind::Lpdf && propto(e);
  return with_layout(
      emit_value(
          OP_WIENER_PACKED_LPDF, {packed, precision}, 1, {},
          {nargs, (int)lanes, active, propto_density ? 1 : 0, (int)form.kind}),
      ExpressionLayout::scalar());
}
Lowering::Val Lowering::lower_multi_normal_rng(const mir::Expr& e,
                                               CallArguments& actuals) {
  if (!in_write_array)
    fail("multi_normal_rng is supported only in generated quantities", e.raw);
  const bool cholesky = e.name == "multi_normal_cholesky_rng";
  if (e.args.size() == 2 && e.unsized.depth == 1 &&
      e.unsized.leaf == mir::UnsizedLeaf::Vector) {
    // An empty array of locations: Stan Math compares the location size
    // with the covariance before it draws, so every evaluation rejects.
    const Val location = actuals.at(0).value();
    const Val covariance = actuals.at(1).value();
    if (g.slots[location.slot].len == 0 && is_matrix(covariance.si)) {
      const int64_t rows = covariance.si.rows, cols = covariance.si.cols;
      const std::vector<double> sigma((size_t)(rows * cols), 0.0);
      WaRng scratch(1);
      if (emit_stan_math_check([&] {
            multi_normal_rng_draw(nullptr, 0, sigma.data(), sigma.size(),
                                  (size_t)rows, (size_t)cols, nullptr, 0,
                                  scratch, cholesky);
          }))
        return unreachable_value(array_view({0, rows}, ViewKind::Vector), 0);
    }
  }
  if (e.args.size() != 2 || !mir::is_unsized(e, mir::UnsizedLeaf::Vector) ||
      e.unsized.leaf != mir::UnsizedLeaf::Vector || e.unsized.depth != 0)
    fail("multi_normal_rng: expected one vector result", e.raw);
  const mir::Expr& location_expr = actuals.at(0).expr();
  const mir::Expr& covariance_expr = actuals.at(1).expr();
  if (!mir::is_unsized(location_expr, mir::UnsizedLeaf::Vector) ||
      location_expr.unsized.leaf != mir::UnsizedLeaf::Vector ||
      location_expr.unsized.depth != 0)
    fail("multi_normal_rng: expected one vector location", e.raw);
  if (!mir::is_unsized(covariance_expr, mir::UnsizedLeaf::Matrix) ||
      covariance_expr.unsized.leaf != mir::UnsizedLeaf::Matrix ||
      covariance_expr.unsized.depth != 0)
    fail("multi_normal_rng: expected one covariance matrix", e.raw);

  Val location = actuals.at(0).value();
  Val covariance = actuals.at(1).value();
  if (!is_vector(location.si))
    fail("multi_normal_rng: location is not a logical vector", e.raw);
  if (!is_matrix(covariance.si))
    fail("multi_normal_rng: covariance has no known matrix shape", e.raw);
  const int64_t k = g.slots[location.slot].len;
  if (k > std::numeric_limits<int>::max() || covariance.si.rows != k ||
      covariance.si.cols != k ||
      g.slots[covariance.slot].len != checked_product({k, k}, "covariance"))
    fail("multi_normal_rng: covariance shape must match the location", e.raw);

  Val draw = with_layout(emit_value(OP_RNG, {location, covariance}, k,
                                    view_of(e.unsized), {static_cast<int>(k)}),
                         ExpressionLayout::direct());
  g.ops.back().variant = e.name == "multi_normal_cholesky_rng"
                             ? kMultiNormalCholeskyRngVariant
                             : kMultiNormalRngVariant;
  draw.si.param_free = false;
  draw.autodiff = false;
  return draw;
}
Lowering::Val Lowering::lower_dirichlet_rng(const mir::Expr& e,
                                            CallArguments& actuals) {
  if (!in_write_array)
    fail("dirichlet_rng is supported only in generated quantities", e.raw);
  if (e.args.size() != 1 || !mir::is_unsized(e, mir::UnsizedLeaf::Vector) ||
      e.unsized.leaf != mir::UnsizedLeaf::Vector || e.unsized.depth != 0)
    fail("dirichlet_rng: expected one vector result", e.raw);
  const mir::Expr& alpha_expr = actuals.at(0).expr();
  if (!mir::is_unsized(alpha_expr, mir::UnsizedLeaf::Vector) ||
      alpha_expr.unsized.leaf != mir::UnsizedLeaf::Vector ||
      alpha_expr.unsized.depth != 0)
    fail("dirichlet_rng: expected one concentration vector", e.raw);

  Val alpha = actuals.at(0).value();
  if (!is_vector(alpha.si))
    fail("dirichlet_rng: argument is not a logical vector", e.raw);
  const int64_t k = g.slots[alpha.slot].len;
  if (k == 0) {
    // Stan Math rejects an empty concentration vector on every draw.
    WaRng scratch(1);
    if (emit_stan_math_check(
            [&] { dirichlet_rng_draw(nullptr, 0, nullptr, 0, scratch); }))
      return unreachable_value(view_of(e.unsized), 0);
  }
  if (k <= 0 || k > std::numeric_limits<int>::max())
    fail("dirichlet_rng: concentration vector must have a positive length",
         e.raw);

  Val draw = with_layout(emit_value(OP_RNG, {alpha}, k, view_of(e.unsized)),
                         ExpressionLayout::direct());
  g.ops.back().variant = kDirichletRngVariant;
  draw.si.param_free = false;
  draw.autodiff = false;
  return draw;
}
Lowering::Val Lowering::lower_categorical_rng(const mir::Expr& e,
                                              CallArguments& actuals) {
  const bool is_logit = e.name == "categorical_logit_rng";
  if (!in_write_array)
    fail(e.name + " is supported only in generated quantities", e.raw);
  const bool promoted_int =
      e.promoted && e.unsized.leaf == mir::UnsizedLeaf::Real;
  if (e.args.size() != 1 || e.unsized.depth != 0 ||
      (e.unsized.leaf != mir::UnsizedLeaf::Int && !promoted_int))
    fail(e.name + ": expected one scalar int result", e.raw);
  const mir::Expr& probabilities = actuals.at(0).expr();
  if (!mir::is_unsized(probabilities, mir::UnsizedLeaf::Vector) ||
      probabilities.unsized.depth != 0 ||
      probabilities.unsized.leaf != mir::UnsizedLeaf::Vector)
    fail(e.name + ": expected one " + (is_logit ? "logit" : "probability") +
             "-vector argument",
         e.raw);

  Val argument = actuals.at(0).value();
  if (!is_vector(argument.si))
    fail(e.name + ": argument is not a logical vector", e.raw);
  Val draw = with_layout(emit_value(OP_RNG, {argument}, 1, view_of(e.unsized)),
                         ExpressionLayout::scalar());
  g.ops.back().variant = is_logit ? kCategoricalLogitRngVariant
                         : e.name == "poisson_binomial_rng"
                             ? kPoissonBinomialRngVariant
                             : kCategoricalRngVariant;
  // Successful calls return initialized Stan integers. Their values remain
  // runtime effects; no compile-time range or extent may be inferred here.
  draw.si.param_free = false;
  draw.autodiff = false;
  set_int_initialized(draw);
  return draw;
}
Lowering::Val Lowering::lower_library_rng(const mir::Expr& e,
                                          CallArguments& actuals,
                                          const LibraryRngSpec& spec) {
  if (!in_write_array)
    fail(e.name + " is supported only in generated quantities", e.raw);
  if (actuals.size() != spec.arity)
    fail(e.name + ": expected " + std::to_string(spec.arity) + " arguments",
         e.raw);
  std::vector<Val> args;
  // Each argument's rows and columns; zero for a non-matrix.
  std::vector<int> idata;
  for (size_t k = 0; k < spec.arity; ++k) {
    const mir::UnsizedView& type = actuals.at(k).expr().unsized;
    const bool scalar_type = type.leaf == mir::UnsizedLeaf::Real ||
                             type.leaf == mir::UnsizedLeaf::Int;
    bool matches = type.depth == 0;
    switch (spec.args[k]) {
      case RngArgumentKind::Real:
        matches = matches && scalar_type;
        break;
      case RngArgumentKind::Int:
        matches = matches && type.leaf == mir::UnsizedLeaf::Int;
        break;
      case RngArgumentKind::Vector:
        matches = matches && (type.leaf == mir::UnsizedLeaf::Vector ||
                              type.leaf == mir::UnsizedLeaf::RowVector);
        break;
      case RngArgumentKind::Matrix:
        matches = matches && type.leaf == mir::UnsizedLeaf::Matrix;
        break;
    }
    if (!matches) fail(e.name + ": unsupported argument types", e.raw);
    Val v = actuals.at(k).value();
    if (has_runtime_shape(v))
      fail(e.name + ": RNG arguments need fixed extents", e.raw);
    const bool matrix = spec.args[k] == RngArgumentKind::Matrix;
    if (matrix && !is_matrix(v.si))
      fail(e.name + ": argument has no known matrix shape", e.raw);
    idata.push_back(matrix ? (int)v.si.rows : 0);
    idata.push_back(matrix ? (int)v.si.cols : 0);
    args.push_back(v);
  }
  const auto len = [&](size_t k) { return g.slots[args[k].slot].len; };
  int64_t rows = 1, cols = 1;
  switch (spec.family) {
    case LibraryRng::Multinomial:
    case LibraryRng::MultinomialLogit:
    case LibraryRng::DirichletMultinomial:
      rows = len(0);
      break;
    case LibraryRng::HmmLatent:
      rows = idata[1];
      break;
    case LibraryRng::MultiStudentT:
    case LibraryRng::MultiStudentTCholesky:
      rows = len(1);
      break;
    case LibraryRng::OrderedLogistic:
    case LibraryRng::OrderedProbit:
    case LibraryRng::Hypergeometric:
      break;
    case LibraryRng::LkjCorr:
    case LibraryRng::LkjCorrCholesky:
      rows = cols = actuals.at(0).require_constant_int("LKJ dimension");
      if (rows < 0) fail(e.name + ": negative dimension", e.raw);
      break;
    case LibraryRng::Wishart:
    case LibraryRng::WishartCholesky:
    case LibraryRng::InvWishart:
    case LibraryRng::InvWishartCholesky:
      rows = idata[2];
      cols = idata[3];
      break;
    case LibraryRng::BernoulliLogitGlm:
      rows = idata[0];
      break;
  }
  SlotInfo si;
  ExpressionLayout layout = ExpressionLayout::direct();
  switch (spec.result) {
    case RngResultKind::Int:
      si = view_of(e.unsized);
      layout = ExpressionLayout::scalar();
      break;
    case RngResultKind::IntArray:
      si = array_view({rows}, ViewKind::Flat, false);
      layout = owning_layout(si);
      break;
    case RngResultKind::Vector:
      si = view_of(e.unsized);
      break;
    case RngResultKind::Matrix:
      si = matrix_view(rows, cols);
      layout = owning_layout(si);
      break;
  }
  const int64_t n = rows * cols;
  Val draw = with_layout(
      spec.arity == 2
          ? emit_value(OP_RNG, {args[0], args[1]}, n, si, idata)
          : emit_value(OP_RNG, {args[0], args[1], args[2]}, n, si, idata),
      layout);
  g.ops.back().variant = static_cast<uint8_t>(spec.family);
  draw.si.param_free = false;
  draw.autodiff = false;
  if (spec.result == RngResultKind::Int ||
      spec.result == RngResultKind::IntArray)
    set_int_initialized(draw);
  return draw;
}
Lowering::Val Lowering::lower_scalar_rng(const mir::Expr& e,
                                         CallArguments& actuals,
                                         ScalarRng family) {
  if (!in_write_array)
    fail(e.name + " is supported only in generated quantities", e.raw);
  const size_t arity = scalar_rng_arity(family);
  if (actuals.size() != arity || e.unsized.depth > 1)
    fail(e.name + ": expected " + std::to_string(arity) + " argument(s)",
         e.raw);
  const mir::UnsizedLeaf result_leaf = scalar_rng_is_int(family)
                                           ? mir::UnsizedLeaf::Int
                                           : mir::UnsizedLeaf::Real;
  const bool promoted_int = scalar_rng_is_int(family) && e.promoted &&
                            e.unsized.leaf == mir::UnsizedLeaf::Real;
  if (e.unsized.leaf != result_leaf && !promoted_int)
    fail(e.name + ": result type does not match RNG family", e.raw);
  // Some families take counts or range bounds. Valid stanc MIR always marks
  // them UInt; fail closed on malformed hand-authored MIR rather than
  // silently truncating a real in the runtime helper's graph-storage
  // conversion.
  for (size_t i = 0; i < actuals.size(); ++i)
    if ((scalar_rng_int_arguments(family) >> i & 1u) &&
        actuals.at(i).expr().unsized.leaf != mir::UnsizedLeaf::Int)
      fail(e.name + (i == 0 ? ": first argument" : ": second argument") +
               " must be int",
           e.raw);
  std::vector<Val> args;
  args.reserve(arity);
  int64_t n = 1;
  int container_mask = 0;
  bool lengths_disagree = false;
  for (size_t i = 0; i < actuals.size(); ++i) {
    const mir::Expr& arg = actuals.at(i).expr();
    const bool scalar =
        arg.unsized.depth == 0 && (arg.unsized.leaf == mir::UnsizedLeaf::Real ||
                                   arg.unsized.leaf == mir::UnsizedLeaf::Int);
    const bool array =
        arg.unsized.depth == 1 && (arg.unsized.leaf == mir::UnsizedLeaf::Real ||
                                   arg.unsized.leaf == mir::UnsizedLeaf::Int);
    if (!scalar && !array &&
        !(arg.unsized.depth == 0 &&
          (arg.unsized.leaf == mir::UnsizedLeaf::Vector ||
           arg.unsized.leaf == mir::UnsizedLeaf::RowVector)))
      fail(e.name + ": expected scalar or one-dimensional arguments", e.raw);
    Val v = actuals.at(i).value();
    if (has_runtime_shape(v))
      fail(e.name + ": RNG arguments need fixed extents", e.raw);
    args.push_back(v);
    const int64_t len = g.slots[v.slot].len;
    if (scalar) {
      if (!is_scalar(v)) fail(e.name + ": expected scalar storage", e.raw);
    } else {
      if (container_mask != 0 && len != n) lengths_disagree = true;
      n = len;
      container_mask |= 1 << i;
    }
  }
  if (lengths_disagree) {
    // Stan Math checks that the container arguments agree in size before it
    // draws, so the call rejects on every evaluation. Its own check, on
    // arguments of these sizes, gives the message.
    std::vector<std::vector<double>> ones(args.size());
    std::vector<RngArgument> shaped(args.size());
    for (size_t i = 0; i < args.size(); ++i) {
      const bool container = container_mask >> i & 1;
      ones[i].assign(container ? (size_t)g.slots[args[i].slot].len : 1, 1.0);
      shaped[i] = {ones[i].data(), ones[i].size(), !container};
    }
    std::vector<double> drawn((size_t)n);
    WaRng scratch(1);
    if (emit_stan_math_check([&] {
          container_rng_draw(family, shaped.data(), shaped.size(), drawn.data(),
                             drawn.size(), scratch);
        }))
      return unreachable_value(array_view({n}, ViewKind::Flat, false), n);
    fail(e.name + ": argument lengths disagree", e.raw);
  }
  if ((e.unsized.depth == 1) != (container_mask != 0))
    fail(e.name + ": result shape does not match RNG arguments", e.raw);
  // One vectorized call validates complete arguments before drawing. Scalar
  // calls retain their original no-metadata path.
  const mir::UnsizedView scalar_type{0, scalar_rng_is_int(family)
                                            ? mir::UnsizedLeaf::Int
                                            : mir::UnsizedLeaf::Real};
  const auto si = container_mask != 0 ? array_view({n}, ViewKind::Flat, false)
                                      : view_of(scalar_type);
  const std::vector<int> idata = container_mask != 0
                                     ? std::vector<int>{container_mask}
                                     : std::vector<int>{};
  Val draw = with_layout(
      arity == 0   ? emit_value(OP_RNG, {}, n, si, idata)
      : arity == 1 ? emit_value(OP_RNG, {args[0]}, n, si, idata)
      : arity == 2
          ? emit_value(OP_RNG, {args[0], args[1]}, n, si, idata)
          : emit_value(OP_RNG, {args[0], args[1], args[2]}, n, si, idata),
      owning_layout(si));
  g.ops.back().variant = static_cast<uint8_t>(family);
  draw.si.param_free = false;
  draw.autodiff = false;
  if (scalar_rng_is_int(family)) set_int_initialized(draw);
  if (family == ScalarRng::Bernoulli || family == ScalarRng::BernoulliLogit)
    set_int_range(draw, 0, 1);
  return draw;
}
Lowering::Val Lowering::lower_append_array(const mir::Expr& e,
                                           CallArguments& actuals) {
  actuals.require_arity(2);
  Val a = actuals.at(0).value();
  Val b = actuals.at(1).value();
  if (!is_array(a.si) || !is_array(b.si))
    fail("append_array: arguments must be arrays", e.raw);
  const ArrayShape& ash = array_shape(a.si);
  const ArrayShape& bsh = array_shape(b.si);
  if (ash.dims.empty() || bsh.dims.empty() ||
      ash.dims.size() != bsh.dims.size() || ash.leaf != bsh.leaf)
    fail("append_array: element shapes must match", e.raw);
  const int64_t a_outer = ash.dims[0], b_outer = bsh.dims[0];
  // stan-math checks element geometry only when both sides contain an
  // element. An empty side contributes no value whose shape could
  // disagree, and the nonempty side supplies the result's suffix.
  if (a_outer != 0 && b_outer != 0 &&
      !std::equal(ash.dims.begin() + 1, ash.dims.end(), bsh.dims.begin() + 1,
                  bsh.dims.end()))
    fail("append_array: element shapes must match", e.raw);
  if (a_outer > std::numeric_limits<int64_t>::max() - b_outer)
    fail("append_array: outer extent overflows", e.raw);
  const int64_t alen = g.slots[a.slot].len;
  const int64_t blen = g.slots[b.slot].len;
  if (alen > std::numeric_limits<int64_t>::max() - blen)
    fail("append_array: storage length overflows", e.raw);
  std::vector<int64_t> dims =
      a_outer == 0 && b_outer != 0 ? bsh.dims : ash.dims;
  dims[0] = a_outer + b_outer;
  const int64_t suffix_count =
      checked_product(std::vector<int64_t>(dims.begin() + 1, dims.end()),
                      "append_array element shape");
  SlotInfo si = array_view(std::move(dims), ash.leaf);
  Val joined = with_layout(emit_value(OP_CONCAT2, {a, b}, alen + blen, si),
                           owning_layout(si));

  // Preserve exact data values for compile-time integer loops and index
  // expressions. Integer arrays are always data-only in Stan, but this
  // also keeps real data arrays available to the ordinary const folder.
  const DataMap::Entry* ao = observation(a);
  const DataMap::Entry* bo = observation(b);
  if (ao && bo && ao->is_int == bo->is_int) {
    DataMap::Entry en;
    en.is_int = ao->is_int;
    en.r.reserve((size_t)(alen + blen));
    // DataMap is first-index-fast, unlike the graph's outer-major array
    // storage. Concatenation along dimension zero therefore interleaves
    // the two outer-axis blocks once for every suffix coordinate.
    const int64_t observation_lanes = a_outer + b_outer == 0 ? 0 : suffix_count;
    for (int64_t lane = 0; lane < observation_lanes; ++lane) {
      const auto ab = ao->r.begin() + lane * a_outer;
      const auto bb = bo->r.begin() + lane * b_outer;
      en.r.insert(en.r.end(), ab, ab + a_outer);
      en.r.insert(en.r.end(), bb, bb + b_outer);
    }
    if (en.is_int) {
      en.i.reserve((size_t)(alen + blen));
      for (int64_t lane = 0; lane < observation_lanes; ++lane) {
        const auto ab = ao->i.begin() + lane * a_outer;
        const auto bb = bo->i.begin() + lane * b_outer;
        en.i.insert(en.i.end(), ab, ab + a_outer);
        en.i.insert(en.i.end(), bb, bb + b_outer);
      }
      set_int_initialized(joined);
      if (!en.i.empty()) {
        const auto bounds = std::minmax_element(en.i.begin(), en.i.end());
        set_int_range(joined, *bounds.first, *bounds.second);
      }
    }
    observe(joined, std::move(en));
  }
  return joined;
}
Lowering::Val Lowering::lower_funapp(const mir::Expr& e) {
  if (const auto intrinsic = mir::stateful_intrinsic_kind(e)) {
    switch (*intrinsic) {
      case mir::StatefulIntrinsicKind::Target: {
        // CmdStan's write_array accumulates from lp__ = 0 without the
        // Jacobian.
        SlotInfo si;
        si.param_free =
            target_terms.empty() && (in_write_array || jac_slots.empty());
        return {
            in_write_array ? reduce_terms(target_terms) : current_target_slot(),
            scalar_autodiff(), si};
      }
    }
  }
  if (const auto value = mir::nullary_constant(e)) return constant(*value);
  if (e.fn_lib == mir::Expr::Lib::UserDefined) {
    if (!region_current)
      if (auto v = fold_const(e)) return *v;
    return lower_call_udf(e);
  }
  if (e.fn_lib == mir::Expr::Lib::Internal &&
      (e.name == "FnMakeArray" || e.name == "FnMakeRowVec")) {
    // Array/row-vector literals are structural values: the interpreter's
    // numeric result does not retain enough information to reconstruct an
    // array of containers, so lower the pieces and attach the view here.
    std::vector<Val> parts;
    for (const auto& a : e.args) parts.push_back(lower_expr(a));
    Val acc;
    if (parts.empty()) {
      SlotInfo empty;
      empty.param_free = true;
      acc = Val{add_slot(0, false), false, empty, owning_layout(empty)};
      out.fills.emplace_back(acc.slot, std::vector<double>{});
    } else {
      acc = parts[0];
      for (size_t i = 1; i < parts.size(); ++i) {
        const int64_t len = g.slots[acc.slot].len + g.slots[parts[i].slot].len;
        acc = emit_value(OP_CONCAT2, {acc, parts[i]}, len);
      }
    }
    if (e.name == "FnMakeRowVec") {
      if (mir::is_unsized(e, mir::UnsizedLeaf::Matrix)) {
        const int64_t rows = (int64_t)parts.size();
        const int64_t cols = parts.empty() ? 0 : g.slots[parts[0].slot].len;
        for (const Val& p : parts)
          if (!is_row_vector(p.si) || g.slots[p.slot].len != cols)
            fail("matrix literal rows have different logical views", e.raw);
        std::vector<int> gather;
        gather.reserve((size_t)(rows * cols));
        for (int64_t j = 0; j < cols; ++j)
          for (int64_t i = 0; i < rows; ++i)
            gather.push_back((int)(i * cols + j));
        acc = emit_value(OP_GATHER, {acc}, rows * cols, matrix_view(rows, cols),
                         gather);
      } else {
        acc.si.kind = ViewKind::RowVector;
        acc.si.shape = 0;
      }
    } else {
      if (parts.empty() && e.unsized.depth != 1)
        fail("empty nested array literal has unknown inner shape", e.raw);
      ViewKind leaf = leaf_kind(e.unsized.leaf);
      std::vector<int64_t> dims{(int64_t)parts.size()};
      if (!parts.empty()) {
        const Val& first = parts.front();
        for (const Val& p : parts)
          if (!same_view(first.si, g.slots[first.slot].len, p.si,
                         g.slots[p.slot].len))
            fail("array literal elements have different logical views", e.raw);
        if (is_array(first.si)) {
          const ArrayShape& child = array_shape(first.si);
          dims.insert(dims.end(), child.dims.begin(), child.dims.end());
          leaf = child.leaf;
        } else if (is_matrix(first.si)) {
          dims.push_back(first.si.rows);
          dims.push_back(first.si.cols);
          leaf = ViewKind::Matrix;
        } else if (is_vector(first.si) || is_row_vector(first.si)) {
          dims.push_back(g.slots[first.slot].len);
          leaf = first.si.kind;
        } else {
          leaf = ViewKind::Flat;
        }
      }
      acc.si = array_view(std::move(dims), leaf, acc.si.param_free);
    }
    if (e.name == "FnMakeArray" && e.unsized.leaf == mir::UnsizedLeaf::Int) {
      bool initialized = true, bounded = !parts.empty();
      IntRange range{std::numeric_limits<int32_t>::max(),
                     std::numeric_limits<int32_t>::min()};
      for (const Val& part : parts) {
        const auto prefix = int_initialized_prefix.find(part.slot);
        initialized = initialized && prefix != int_initialized_prefix.end() &&
                      prefix->second == g.slots[part.slot].len;
        const auto bounds = int_ranges.find(part.slot);
        if (bounds == int_ranges.end()) {
          bounded = false;
        } else {
          range.lo = std::min(range.lo, bounds->second.lo);
          range.hi = std::max(range.hi, bounds->second.hi);
        }
      }
      // Concatenation preserves integer values. Carry the proof only when
      // every child supplies it; an uninitialized or unbounded child must
      // still prevent the guarded integer reduction from compiling.
      if (initialized) {
        if (bounded)
          set_int_range(acc, range.lo, range.hi);
        else
          set_int_initialized(acc);
      }
    }
    if (acc.si.param_free) {
      // MirInterp's scalar-vs-container probe reads child[0], which is not
      // defined for an explicit array of zero-width containers. The view
      // already proves the complete native shape, and an empty value has
      // no bytes to reorder, so record that observation without executing
      // the structurally lossy interpreter path.
      if (g.slots[acc.slot].len == 0) {
        DataMap::Entry en;
        en.is_int = e.unsized.leaf == mir::UnsizedLeaf::Int;
        observe(acc, std::move(en));
      } else if (auto evaluated = try_eval_pure(e)) {
        observe(acc, std::move(*evaluated));
      }
    }
    acc.layout = owning_layout(acc.si);
    return acc;
  }
  if (e.fn_lib != mir::Expr::Lib::StanLib && e.name != "FnLength") {
    if (auto v = fold_const(e)) return *v;
    fail("unsupported function kind for " + e.name, e.raw);
  }
  // Construct the lazy argument state exactly once. Resolver and handlers
  // inspect source metadata freely; values are still acquired only when the
  // selected handler asks for them. Nullary constants above need no call
  // state at all.
  CallArguments actuals(*this, e);
  if (e.name == "dims") return lower_dims(e, actuals);
  if (e.name == "eval" && e.args.size() == 1) return actuals.at(0).value();
  if (const auto wiener = wiener_form(e.name, e.args.size()))
    return lower_wiener_packed(e, actuals, *wiener);
  const BuiltinDispatch dispatch = cached_resolve_builtin(e);

  // One family decision replaces the former chain of optional handlers.
  // A handler can still decline a malformed/unsupported overload so the
  // common constant fallback and diagnostic below remain unchanged.
  switch (dispatch.family) {
    case BuiltinFamily::MapRect:
      if (auto v = lower_empty_map_rect(e, actuals)) return *v;
      return lower_program_expression(e);
    case BuiltinFamily::ReduceSum:
      return lower_reduce_sum(e, actuals);
    case BuiltinFamily::MultiNormalRng:
      return lower_multi_normal_rng(e, actuals);
    case BuiltinFamily::DirichletRng:
      return lower_dirichlet_rng(e, actuals);
    case BuiltinFamily::CategoricalRng:
      return lower_categorical_rng(e, actuals);
    case BuiltinFamily::ScalarRng:
      assert(dispatch.scalar_rng.has_value());
      return lower_scalar_rng(e, actuals, *dispatch.scalar_rng);
    case BuiltinFamily::LibraryRng:
      return lower_library_rng(e, actuals, *library_rng_spec(e.name));
    case BuiltinFamily::Density:
      if (auto v = lower_density_fn(e, actuals, dispatch.density)) return *v;
      break;
    case BuiltinFamily::CallableTransform:
      if (auto v = lower_callable_transform(e, actuals)) return *v;
      break;
    case BuiltinFamily::Elementwise:
      if (auto v = lower_eltwise_fn(e, actuals, dispatch.builtin,
                                    dispatch.unique_builtin))
        return *v;
      break;
    case BuiltinFamily::Matrix:
      if (auto v = lower_matrix_fn(e, actuals)) return *v;
      break;
    case BuiltinFamily::Algebra:
      if (const auto call = mir::algebra_call(e.name); call && !call->legacy)
        return lower_program_expression(e);
      return lower_algebra_fn(e, actuals);
    case BuiltinFamily::Quadrature:
      return lower_quadrature_fn(e, actuals);
    case BuiltinFamily::Ode:
      if (const auto call = mir::ode_call(e.name);
          call && call->method == mir::OdeMethod::Adjoint)
        return lower_program_expression(e);
      if (auto v = lower_ode_fn(e, actuals)) return *v;
      break;
    case BuiltinFamily::Dae:
      return lower_program_expression(e);
    case BuiltinFamily::AppendArray:
      if (e.args.size() == 2) return lower_append_array(e, actuals);
      break;
    case BuiltinFamily::ShapeQuery:
      break;
  }
  // A shape query in a REAL-valued expression. eval_int already answers
  // rows/cols/size from the slot or the data map, but only where an
  // integer was expected; brms's mo() helper writes
  // `rows(scale) * sum(scale[1:i])`, where the same call sits in the
  // middle of arithmetic and reached the failure below instead.
  if (dispatch.family == BuiltinFamily::ShapeQuery && e.args.size() == 1) {
    try {
      return constant((double)eval_int(e));
    } catch (const CompileError&) {
    }
    const Val& a = actuals.at(0).value();
    if (has_runtime_shape(a) &&
        (e.name == "size" || e.name == "num_elements" || e.name == "rows" ||
         e.name == "cols" || e.name == "FnLength")) {
      if (e.name == "num_elements" && a.runtime_dims.size() != 1) {
        const auto width = bounded_outer_width(a);
        const auto range = region_range(e);
        if (!width || !range)
          fail("num_elements: runtime array needs bounded fixed inner extents",
               e.raw);
        Val extent{a.runtime_dims[0], false,
                   view_of(mir::UnsizedView{0, mir::UnsizedLeaf::Int})};
        extent.si.param_free = true;
        Val count = emit_value(OP_MUL, {extent, constant(double(*width))}, 1);
        set_int_range(count, range->lo, range->hi);
        return count;
      }
      const int axis = runtime_shape_axis(a, e.name);
      if (axis < 0) return constant(1);
      if (size_t(axis) < a.runtime_dims.size() && a.runtime_dims[axis] >= 0) {
        Val extent{a.runtime_dims[axis], false,
                   view_of(mir::UnsizedView{0, mir::UnsizedLeaf::Int})};
        extent.si.param_free = true;
        return with_layout(extent, ExpressionLayout::scalar());
      }
    }
  }
  if (e.name == "csr_extract_w" && e.args.size() == 1) {
    if (!e.args[0].data_only)
      fail(e.name +
               ": the number of nonzero entries depends on the values, so the "
               "matrix must be data",
           e.raw);
    mir::Expr data_call = e;
    data_call.data_only = true;
    if (auto v = fold_const(data_call)) return *v;
  }
  if (auto v = fold_const(e)) return *v;
  if (shaped_builtin_spec(e.name, e.args.size(),
                          BuiltinShapePolicy::Predicate) ||
      shaped_builtin_spec(e.name, e.args.size(), BuiltinShapePolicy::Ordering))
    return lower_program_expression(e);
  fail("unsupported function " + e.name);
}
Lowering::Val Lowering::lower_matrix_op(const mir::Expr& e,
                                        CallArguments& actuals,
                                        const BuiltinSpec& spec,
                                        BuiltinMatrixMap* map_out) {
  const BuiltinSpec* matrix = &spec;
  actuals.require_arity(matrix->arity);
  Val a = actuals.at(0).value();
  // A runtime square extent keeps matrix_exp's dynamic kernel: the
  // resolver reasons over static shapes only.
  if (matrix->matrix_op == BuiltinMatrixOp::MatrixExp && has_runtime_shape(a)) {
    if (a.runtime_dims.size() != 2 || a.runtime_dims[0] < 0 ||
        a.runtime_dims[0] != a.runtime_dims[1])
      fail("matrix_exp: needs one runtime square extent", e.raw);
    Val extent{a.runtime_dims[0], false,
               view_of(mir::UnsizedView{0, mir::UnsizedLeaf::Int}),
               ExpressionLayout::scalar()};
    extent.si.param_free = true;
    Val result = emit_value(OP_MATRIX_EXP_DYNAMIC, {a, extent},
                            g.slots[a.slot].len, a.si);
    result.runtime_dims = a.runtime_dims;
    return with_layout(result, owning_layout(a.si));
  }
  std::vector<Val> args{a};
  for (size_t k = 1; k < matrix->arity; ++k)
    args.push_back(actuals.at(k).value());
  BuiltinMatrixMap map;
  try {
    std::vector<BuiltinArgumentShape> shapes;
    shapes.reserve(args.size());
    for (size_t k = 0; k < args.size(); ++k)
      shapes.push_back(builtin_argument_shape(e.args[k], args[k]));
    map = builtin_matrix_map(*matrix, shapes);
  } catch (const std::invalid_argument& error) {
    fail(e.name + ": " + error.what(), e.raw);
  }
  SlotInfo si;
  switch (map.result.container) {
    case FunctionContainerKind::Matrix:
      si = matrix_view(map.result.dimensions[0], map.result.dimensions[1]);
      break;
    case FunctionContainerKind::Vector:
      si = view_of(mir::UnsizedView{0, mir::UnsizedLeaf::Vector});
      break;
    case FunctionContainerKind::Array:
      si = array_view(map.result.dimensions, ViewKind::Flat, true);
      break;
    default:
      break;
  }
  si.param_free = std::all_of(args.begin(), args.end(),
                              [](const Val& v) { return v.si.param_free; });
  std::vector<int> idata;
  idata.reserve(map.idata.size());
  for (const int64_t value : map.idata)
    idata.push_back(checked_immediate(value, e.name + " extent"));
  Val v = matrix->arity == 4
              ? emit_value(matrix->opcode, {args[0], args[1], args[2], args[3]},
                           map.result.storage_size, si, idata)
          : matrix->arity == 3
              ? emit_value(matrix->opcode, {args[0], args[1], args[2]},
                           map.result.storage_size, si, idata)
          : matrix->arity == 2 ? emit_value(matrix->opcode, {args[0], args[1]},
                                            map.result.storage_size, si, idata)
                               : emit_value(matrix->opcode, {args[0]},
                                            map.result.storage_size, si, idata);
  g.ops.back().variant =
      (uint8_t)(map.variant | (v.autodiff ? map.active_variant : 0u));
  if (map_out) *map_out = map;
  return with_layout(v, map.result.container == FunctionContainerKind::Scalar
                            ? ExpressionLayout::scalar()
                            : owning_layout(si));
}
// Density calls: the registry-planned kernels.
std::optional<Lowering::Val> Lowering::lower_density_fn(
    const mir::Expr& e, CallArguments& actuals, const DensitySpec* selected) {
  // Leading integer arguments become idata; the rest become real slots.
  // One integer group is the raw values; the other layouts are in
  // density_layout.hpp.
  const stanli::DensitySpec* density = selected;
  if (density != nullptr && density->opcode == OP_MULTINOMIAL_LPMF)
    if (const mir::Expr* logits = mir::multinomial_softmax_logits(e)) {
      mir::Expr call = e;
      call.args[1] = *logits;
      CallArguments call_actuals(*this, call);
      return lower_density_fn(call, call_actuals,
                              &stanli::multinomial_softmax_density());
    }
  if (density != nullptr) {
    const stanli::DensitySpec& spec = *density;
    if ((int)actuals.size() != spec.arity) {
      // The compact cases below used to decline a bad arity and let the
      // common unsupported-function diagnostic report it.
      if (spec.shape != stanli::DensityShape::Plain || spec.activity_mask >= 0)
        return std::nullopt;
      actuals.require_arity((size_t)spec.arity);
    }
    std::vector<int> ins;
    SlotInfo result_si{0, 0, true};
    bool result_autodiff = false;
    int extent = -1;
    uint8_t dyn_lengths = 0;
    int64_t dyn_capacity = 0;
    std::vector<stanli::DensityCallArgument> plan_arguments;
    plan_arguments.reserve(actuals.size());
    stanli::DensityCallPlan plan;
    if (spec.shape == stanli::DensityShape::Categorical) {
      const Val& outcome = actuals.at(0).value();
      const Val& arg = actuals.at(1).value();
      const bool scalar = e.args[0].unsized.depth == 0;
      if (e.args[0].unsized.leaf != mir::UnsizedLeaf::Int ||
          e.args[0].unsized.depth > 1 ||
          e.args[1].unsized.leaf != mir::UnsizedLeaf::Vector ||
          e.args[1].unsized.depth != 0)
        fail(e.name + ": expected int or array[] int and vector", e.raw);
      const bool array_outcome =
          is_array(outcome.si) &&
          array_shape(outcome.si).leaf == ViewKind::Flat &&
          array_shape(outcome.si).dims.size() == 1;
      if ((scalar && !is_scalar(outcome)) || (!scalar && !array_outcome) ||
          !is_vector(arg.si))
        fail(e.name + ": MIR type does not match lowered values", e.raw);
      if (!e.args[0].data_only || !outcome.si.param_free ||
          arg.autodiff != expression_autodiff(e.args[1]))
        fail(e.name + ": MIR adlevel contradicts lowered dependencies", e.raw);
    }

    if (in_write_array && spec.shape != stanli::DensityShape::Categorical &&
        runtime_integer_arguments(spec, actuals))
      return lower_runtime_int_density(e, spec, actuals);
    try {
      for (size_t i = 0; i < actuals.size(); ++i) {
        LoweredArgument& actual = actuals.at(i);
        const mir::Expr& source = actual.expr();
        stanli::DensityCallArgument argument;
        if (spec.evaluation == stanli::DensityEvaluationPolicy::AllInteger ||
            i < static_cast<size_t>(spec.integer_args)) {
          argument = stanli::integer_density_argument(int_arg_values(actual),
                                                      source.unsized.depth == 0,
                                                      source.data_only);
        } else {
          argument.scalar = source.unsized.depth == 0;
          argument.data_only = source.data_only;
          const Val value = actual.value();
          ins.push_back(value.slot);
          result_si.param_free = result_si.param_free && value.si.param_free;
          result_autodiff = result_autodiff || value.autodiff;
          argument.active = expression_autodiff(source);
          argument.shape = builtin_argument_shape(source, value);
          if (has_runtime_shape(value)) {
            argument.runtime_length = true;
            const int slot = one_runtime_extent(value, e.name);
            if ((extent >= 0 && extent != slot) ||
                (dyn_capacity != 0 && dyn_capacity != g.slots[value.slot].len))
              fail(e.name + ": operands have different runtime extents", e.raw);
            extent = slot;
            dyn_capacity = g.slots[value.slot].len;
            dyn_lengths |= (uint8_t)(1u << (i - spec.integer_args));
          }
        }
        plan_arguments.push_back(std::move(argument));
      }
      plan = stanli::density_call_plan(spec, plan_arguments, propto(e));
    } catch (const CompileError&) {
      throw;
    } catch (const stanli::DensitySizeError& error) {
      emit_error(MessageError::InvalidArgument, e.name + ": " + error.what());
      return constant(0.0);
    } catch (const std::exception& error) {
      fail_builtin(e.name, error, e.raw);
    }
    if (plan.empty_result) return constant(0.0);
    if (extent >= 0) {
      if (!plan.idata.empty() || spec.shape != stanli::DensityShape::Plain)
        fail(e.name + ": no form over a runtime-length operand", e.raw);
      ins.push_back(extent);
    }
    if (plan.data_term) ins.push_back(constant(*plan.data_term).slot);
    Val dv = emit_raw(spec.opcode, ins, 1, result_si, plan.idata, -1,
                      result_autodiff);
    dv.layout = ExpressionLayout::scalar();
    if (extent >= 0) {
      g.ops.back().dyn_capacity = dyn_capacity;
      g.ops.back().dyn_extent_in = (int8_t)(ins.size() - 1);
      g.ops.back().dyn_lengths = dyn_lengths;
    }
    g.ops.back().variant = plan.variant;
    return dv;
  }

  // gaussian_dlm_obs takes seven arguments and Op::in holds six, so the six
  // model matrices travel as one concatenated slot beside y.
  if (e.name == "gaussian_dlm_obs_lpdf") {
    actuals.require_arity(7);
    std::vector<Val> a;
    for (size_t k = 0; k < 7; ++k) a.push_back(actuals.at(k).value());
    if (!is_matrix(a[0].si) || !is_matrix(a[2].si))
      fail(e.name + ": y and G must be matrices", e.raw);
    bool active = false;
    for (const Val& v : a) active = active || v.autodiff;
    Val packed = a[1];
    for (size_t k = 2; k < 7; ++k)
      packed =
          emit_value(OP_CONCAT2, {packed, a[k]},
                     g.slots[packed.slot].len + g.slots[a[k].slot].len,
                     view_of(mir::UnsizedView{0, mir::UnsizedLeaf::Vector}));
    Val dv = emit_value(OP_GAUSSIAN_DLM_OBS_LPDF, {a[0], packed}, 1, {},
                        {checked_immediate(a[0].si.rows, "dlm rows"),
                         checked_immediate(a[0].si.cols, "dlm steps"),
                         checked_immediate(a[2].si.rows, "dlm states"),
                         is_matrix(a[3].si) ? 1 : 0});
    g.ops.back().variant =
        static_cast<uint8_t>((propto(e) ? 1u : 0u) |
                             (propto(e) && active ? kMatrixActiveForward : 0u));
    dv.layout = ExpressionLayout::scalar();
    return dv;
  }

  return std::nullopt;
}
// Elementwise math, reductions, and dot products.
std::optional<Lowering::Val> Lowering::lower_eltwise_fn(
    const mir::Expr& e, CallArguments& actuals, const BuiltinSpec* builtin,
    const BuiltinSpec* unique_builtin) {
  const auto shaped = [&](BuiltinShapePolicy shape) -> const BuiltinSpec* {
    return unique_builtin != nullptr && unique_builtin->shape == shape
               ? unique_builtin
               : nullptr;
  };
  // The register engine already implements Stan's integer division and
  // remainder, including zero-divisor errors. Preserve the selected integer
  // overload even when its result is subsequently promoted to real.
  if (((builtin && builtin->result == FunctionArgumentKind::Integer &&
        builtin->opcode == OP_DIV) ||
       (e.name == "Modulo__" && e.args.size() == 2 &&
        std::all_of(e.args.begin(), e.args.end(), [](const mir::Expr& arg) {
          return arg.unsized.leaf == mir::UnsizedLeaf::Int &&
                 arg.unsized.depth == 0;
        })))) {
    Val result = lower_program_expression(e);
    result.si.param_free = false;
    result.autodiff = false;
    set_int_initialized(result);
    return result;
  }
  if ((e.name == "divide" || e.name == "elt_divide") &&
      mir::is_unsized(e, mir::UnsizedLeaf::Int))
    fail(e.name + ": integer division needs a register expression", e.raw);
  // `A \ B` and `B / A` with a matrix divisor are linear solves, not
  // elementwise division: stanc spells them with the ordinary division
  // operators and lowers them to mdivide_left/mdivide_right. The divisor's
  // type is the whole discriminator -- a scalar divisor is elementwise, and
  // `./` is never a solve -- which is the rule the MIR interpreter applies,
  // kept identical here so a solve does not mean one thing in the model
  // block and another in transformed data.
  //
  // The named spellings share this lowering: they arrive with the same
  // argument order the operators use, divisor first for a left solve and
  // second for a right one. The _spd and _tri_low families get their own
  // opcodes rather than a flag because stan-math answers them by different
  // factorisations -- an LLT of a symmetric positive definite matrix, and
  // a triangular solve that never reads the upper triangle -- so they are
  // different results, not faster routes to the same one.
  const BuiltinSpec* solve = shaped(BuiltinShapePolicy::Solve);
  if (solve == nullptr && e.name == "Divide__" && e.args.size() == 2 &&
      !mir::is_unsized(e.args.at(0), mir::UnsizedLeaf::Real) &&
      !mir::is_unsized(e.args.at(0), mir::UnsizedLeaf::Int) &&
      mir::is_unsized(e.args.at(1), mir::UnsizedLeaf::Matrix))
    solve = shaped_builtin_spec("mdivide_right", 2, BuiltinShapePolicy::Solve);
  if (solve != nullptr) {
    actuals.require_arity(2);
    Val a = actuals.at(0).value();
    Val b = actuals.at(1).value();
    const bool left = solve->solve_left;
    const Val& divisor = left ? a : b;
    const Val& dividend = left ? b : a;
    // rows <= 0 is a matrix view whose shape the lowering never resolved;
    // the kernel would map n x n over the slot and read past it.
    if (!is_matrix(divisor.si) || divisor.si.rows <= 0)
      fail(e.name + ": divisor is not a square matrix of known size", e.raw);
    BuiltinSolveMap map;
    try {
      map = builtin_solve_map(*solve, builtin_argument_shape(e.args[0], a),
                              builtin_argument_shape(e.args[1], b));
    } catch (const std::invalid_argument& error) {
      fail(e.name + ": " + error.what(), e.raw);
    }
    const bool dm = is_matrix(dividend.si);
    Val v = emit_value(solve->opcode, {a, b}, map.order * map.columns,
                       dividend.si, {(int)map.order, (int)map.columns});
    // The kernel solves through the operand types CmdStan's generated code
    // would have used, because stan-math answers differently for each: bit
    // 0 says the result is var, bit 1 says the dividend is a vector rather
    // than a one-column matrix, and bits 2/3 retain the divisor/dividend
    // scalar types so mixed vv/vd/dv overloads do not collapse to vv.
    g.ops.back().variant =
        (uint8_t)((v.autodiff ? 1u : 0u) | (dm ? 0u : 2u) |
                  (divisor.autodiff ? 4u : 0u) | (dividend.autodiff ? 8u : 0u));
    return with_layout(v, owning_layout(dividend.si));
  }
  // multiply is the named spelling of `*`, including its linear algebra.
  // The shared product resolver classifies the scalar/matvec/GEMM/outer/
  // inner forms and validates the inner dimension; this lowering keeps the
  // kernel choices -- a data matrix against a true vector view stays on the
  // fused matvec kernel, everything else shaped goes through GEMM -- and
  // the established layout rules.
  if (e.name == "Times__" || (e.name == "multiply" && e.args.size() == 2)) {
    actuals.require_arity(2);
    Val a = actuals.at(0).value();
    Val b = actuals.at(1).value();
    BuiltinProductMap map;
    try {
      map = builtin_product_map(builtin_argument_shape(e.args[0], a),
                                builtin_argument_shape(e.args[1], b));
    } catch (const std::invalid_argument& error) {
      // Two orientation-free flat views (inlined UDF locals) keep the
      // elementwise broadcast they always lowered to.
      if (a.si.kind == ViewKind::Flat && b.si.kind == ViewKind::Flat) {
        const int64_t len = std::max(g.slots[a.slot].len, g.slots[b.slot].len);
        return with_layout(emit_value(OP_MUL, {a, b}, len),
                           elementwise_layout({a, b}));
      }
      fail_builtin(e.name, error, e.raw);
    }
    switch (map.kind) {
      case BuiltinProductMap::Kind::ScalarScale: {
        const Val& shaped = is_scalar(a) ? b : a;
        SlotInfo si = shaped.si;
        si.param_free = a.si.param_free && b.si.param_free;
        return with_layout(
            emit_value(OP_MUL, {a, b}, g.slots[shaped.slot].len, si),
            elementwise_layout({a, b}));
      }
      case BuiltinProductMap::Kind::MatVec:
        if (has_runtime_shape(a) || has_runtime_shape(b))
          return lower_runtime_rows_matvec(a, b, map);
        if (a.si.param_free && b.si.kind == ViewKind::Vector)
          return with_layout(
              emit_value(OP_MATVEC, {a, b}, map.m,
                         view_of(mir::UnsizedView{0, mir::UnsizedLeaf::Vector}),
                         {(int)map.m, (int)map.k}),
              owning_layout(
                  view_of(mir::UnsizedView{0, mir::UnsizedLeaf::Vector})));
        return with_layout(
            emit_value(OP_GEMM, {a, b}, map.m,
                       view_of(mir::UnsizedView{0, mir::UnsizedLeaf::Vector}),
                       {(int)map.m, (int)map.k, 1}),
            owning_layout(
                view_of(mir::UnsizedView{0, mir::UnsizedLeaf::Vector})));
      case BuiltinProductMap::Kind::Gemm:
      case BuiltinProductMap::Kind::Outer: {
        SlotInfo si =
            map.result.container == FunctionContainerKind::RowVector
                ? view_of(mir::UnsizedView{0, mir::UnsizedLeaf::RowVector})
                : matrix_view(map.m, map.n);
        return with_layout(emit_value(OP_GEMM, {a, b}, map.m * map.n, si,
                                      {(int)map.m, (int)map.k, (int)map.n}),
                           owning_layout(si));
      }
      case BuiltinProductMap::Kind::Inner:
        return with_layout(emit_value(OP_DOT, {a, b}, 1),
                           ExpressionLayout::scalar());
    }
  }
  // fma from --O1 partial evaluation (`c + a*b`) or written explicitly:
  // fused (std::fma), elementwise with scalar broadcast on any argument.
  if (e.name == "fma" && e.args.size() == 3) {
    Val a = actuals.at(0).value();
    Val b = actuals.at(1).value();
    Val c = actuals.at(2).value();
    const int64_t la = g.slots[a.slot].len, lb = g.slots[b.slot].len,
                  lc = g.slots[c.slot].len;
    // A length-1 operand takes the length of the others, as in a binary
    // operator, including a length of 0.
    int64_t n = 1;
    for (int64_t l : {la, lb, lc})
      if (l != 1) {
        if (n != 1 && l != n) fail("fma: incompatible lengths", e.raw);
        n = l;
      }
    // The shape of whichever operand carries one, like the binaries.
    SlotInfo si = shape_of(a, b);
    if (is_scalar(a) && is_scalar(b)) si = shape_of(a, c);
    si.param_free = a.si.param_free && b.si.param_free && c.si.param_free;
    return with_layout(emit_value(OP_FMA, {a, b, c}, n, si),
                       elementwise_layout({a, b, c}));
  }
  // The generic lanes-in/lanes-out blocks below serve only elementwise
  // descriptors; reductions, paired reductions, and constructors have
  // their own policy dispatch further down.
  const bool elementwise_builtin =
      builtin != nullptr && builtin->shape == BuiltinShapePolicy::Elementwise;
  if (elementwise_builtin && builtin->arity == 4) {
    actuals.require_arity(4);
    Val a = actuals.at(0).value(), b = actuals.at(1).value();
    Val c = actuals.at(2).value(), d = actuals.at(3).value();
    const std::vector<Val> values{a, b, c, d};
    const auto layout = resolved_builtin_layout(e, *builtin, values);
    SlotInfo si = view_of(e.unsized);
    si.param_free = a.si.param_free && b.si.param_free && c.si.param_free &&
                    d.si.param_free;
    return with_layout(
        emit_value(builtin->opcode, {a, b, c, d}, layout.lanes, si),
        elementwise_layout({a, b, c, d}));
  }
  if (elementwise_builtin && builtin->arity == 2 &&
      builtin->arguments[0] == BuiltinArgumentKind::Real &&
      builtin->arguments[1] == BuiltinArgumentKind::Real) {
    actuals.require_arity(2);
    Val a = actuals.at(0).value();
    Val b = actuals.at(1).value();
    if (auto mismatch = add_size_error(e, a, b)) {
      emit_error(MessageError::InvalidArgument, *mismatch);
      SlotInfo si = a.si;
      si.param_free = false;
      const int64_t len = g.slots[a.slot].len;
      Val placeholder{add_slot(len, false), a.autodiff || b.autodiff, si,
                      owning_layout(si)};
      out.fills.emplace_back(
          placeholder.slot,
          std::vector<double>(len, std::numeric_limits<double>::quiet_NaN()));
      return placeholder;
    }
    const bool both_scalar = is_scalar(a) && is_scalar(b) &&
                             mir::language_scalar(e.args[0]) &&
                             mir::language_scalar(e.args[1]) &&
                             !has_runtime_shape(a) && !has_runtime_shape(b);
    BuiltinLayout layout;
    SlotInfo si;
    if (both_scalar) {
      layout.lanes = 1;
      layout.result_argument = 0;
      si = a.si;
    } else {
      const std::vector<Val> values{a, b};
      layout = resolved_builtin_layout(e, *builtin, values);
      si = values[layout.result_argument].si;
    }
    si.param_free = a.si.param_free && b.si.param_free;
    if (builtin->opcode == OP_ADD && !in_write_array && a.autodiff &&
        is_matrix(a.si) && a.si.rows == a.si.cols && !g.ops.empty()) {
      const Op& previous = g.ops.back();
      const bool right = previous.out == b.slot && previous.in[0] == a.slot;
      const bool left = previous.out == a.slot && previous.in[0] == b.slot;
      if (previous.opcode == OP_TRANSPOSE && previous.n_in == 1 &&
          (right || left)) {
        Val result = emit_value(OP_ADD, {a, b}, layout.lanes, si,
                                {checked_immediate(a.si.rows, "matrix add")});
        g.ops.back().variant = right ? kAddTransposeRight : kAddTransposeLeft;
        return with_layout(result, elementwise_layout({a, b}));
      }
    }
    // Stan's pow(var, data) overloads, scalar and container, dispatch these
    // exponents to the corresponding unary function. Preserve that
    // arithmetic (and its derivative grouping) before an island or reroll
    // can erase the static argument types. This is overload selection, not
    // an algebraic rewrite.
    if (builtin->opcode == OP_POW && a.autodiff && !b.autodiff &&
        mir::language_scalar(e.args[1])) {
      std::optional<double> known;
      if (const auto* exponent = observation(b);
          exponent && exponent->r.size() == 1)
        known = exponent->r[0];
      else if (const auto exponent = needs_runtime_value(e.args[1])
                                         ? std::nullopt
                                         : try_eval_pure(e.args[1]);
               exponent && exponent->r.size() == 1)
        known = exponent->r[0];
      if (known) {
        const double power = *known;
        if (power == 1.0) return a;
        // inv_square of an Eigen container of var is inv(square(x)), two
        // nodes, where the scalar and std::vector forms have one.
        if (power == -2.0 && mir::eigen_leaf(e.args[0]) &&
            e.args[0].unsized.depth == 0) {
          const Val squared =
              with_layout(emit_value(OP_SQUARE, {a}, layout.lanes, si),
                          elementwise_layout({a}));
          return with_layout(emit_value(OP_INV, {squared}, layout.lanes, si),
                             elementwise_layout({squared}));
        }
        const uint16_t unary = power == 0.5    ? OP_SQRT
                               : power == 2.0  ? OP_SQUARE
                               : power == -2.0 ? OP_INV_SQUARE
                               : power == -1.0 ? OP_INV
                               : power == -0.5 ? OP_INV_SQRT
                                               : OP_NONE_;
        if (unary != OP_NONE_)
          return with_layout(emit_value(unary, {a}, layout.lanes, si),
                             elementwise_layout({a}));
      }
    }
    Val v = emit_value(builtin->opcode, {a, b}, layout.lanes, si);
    if (builtin->opcode == OP_POW) {
      g.ops.back().variant =
          mir::pow_zero_base_law(e.args[0], e.args[1], b.autodiff);
    } else if (builtin->opcode == OP_DIV && e.args[0].unsized.depth == 0 &&
               mir::eigen_leaf(e.args[0]) && mir::language_scalar(e.args[1])) {
      g.ops.back().variant = kDivMatrixScalar |
                             (a.autodiff ? kDivMatrixActive : 0) |
                             (b.autodiff ? kDivScalarActive : 0);
    } else if (builtin->opcode == OP_DIV && mir::language_scalar(e.args[0]) &&
               mir::language_scalar(e.args[1])) {
      g.ops.back().variant = kDivScalarLanes;
    } else if (builtin->opcode == OP_FMAX || builtin->opcode == OP_FMIN) {
      // Operand activity selects the stan-math overload: ties and NaN
      // adjoints differ between the var,var and mixed instantiations, and
      // the register-machine backward needs the same bits the kernel path
      // reads from its adjoint slots.
      g.ops.back().variant =
          (uint8_t)((a.autodiff ? 0x1u : 0u) | (b.autodiff ? 0x2u : 0u));
    }
    return with_layout(v, elementwise_layout({a, b}));
  }

  if (elementwise_builtin && builtin->arity == 2 &&
      (builtin_argument_is_integer(*builtin, 0) !=
       builtin_argument_is_integer(*builtin, 1))) {
    return lower_binary_int(*builtin, actuals);
  }

  if (elementwise_builtin && builtin->arity == 2 &&
      builtin_argument_is_integer(*builtin, 0) &&
      builtin_argument_is_integer(*builtin, 1)) {
    actuals.require_arity(2);
    Val a = actuals.at(0).value();
    Val b = actuals.at(1).value();
    const std::vector<Val> values{a, b};
    const BuiltinLayout layout = resolved_builtin_layout(e, *builtin, values);
    SlotInfo si = values[layout.result_argument].si;
    si.param_free = true;
    return with_layout(emit_value(builtin->opcode, {a, b}, layout.lanes, si),
                       elementwise_layout({a, b}));
  }

  // In a retained loop the extent and endpoints can change every iteration,
  // as in ragged models that build each group's row range. As for a
  // runtime-sized declaration, the result is stored at a proved maximum
  // capacity and its current extent is kept in a separate slot.
  if (region_current && e.name == "linspaced_int_array" && e.args.size() == 3 &&
      !try_eval_pure(e)) {
    actuals.require_arity(3);
    const auto range = region_range(e.args[0]);
    if (!range || range->hi < 0)
      fail(e.name + ": runtime extent needs a finite capacity", e.raw);
    const Val n = actuals.at(0).value(), low = actuals.at(1).value(),
              high = actuals.at(2).value();
    for (const Val& argument : {n, low, high})
      if (!is_scalar(argument) || argument.autodiff)
        fail(e.name + ": runtime argument must be a data integer", e.raw);
    SlotInfo si = array_view({range->hi}, ViewKind::Flat, true);
    si.param_free = n.si.param_free && low.si.param_free && high.si.param_free;
    Val result =
        emit_value(OP_LINSPACED_INT_DYNAMIC, {n, low, high}, range->hi, si);
    if (range->lo != range->hi) result.runtime_dims = {n.slot};
    return with_layout(result, owning_layout(si));
  }

  // Registered constructors: data-only scalar arguments folded through the
  // shared Stan Math evaluator into one constant container. No kernel or
  // graph edge -- the result is param-free by construction, and extents,
  // spacing rules, and domain errors are CmdStan's own.
  if (const BuiltinSpec* ctor = shaped(BuiltinShapePolicy::Constructor)) {
    std::vector<double> ctor_args;
    ctor_args.reserve(e.args.size());
    for (const mir::Expr& argument : e.args) {
      const auto value = try_eval_pure(argument);
      if (!value || value->r.size() != 1)
        fail(e.name + ": argument must be a known data scalar", e.raw);
      ctor_args.push_back(value->r[0]);
    }
    ConstructorValue built;
    try {
      built = evaluate_constructor_builtin(*ctor, ctor_args);
    } catch (const std::domain_error&) {
      // Stan Math's own validation, the rejection CmdStan throws.
      throw;
    } catch (const std::invalid_argument& error) {
      fail(e.name + ": " + error.what(), e.raw);
    }
    const int64_t len = (int64_t)built.values.size();
    const int slot = add_slot(len, false);
    out.fills.emplace_back(slot, built.values);
    SlotInfo si;
    switch (ctor->constructor_container) {
      case FunctionContainerKind::Vector:
        si = view_of(mir::UnsizedView{0, mir::UnsizedLeaf::Vector});
        break;
      case FunctionContainerKind::RowVector:
        si = view_of(mir::UnsizedView{0, mir::UnsizedLeaf::RowVector});
        break;
      case FunctionContainerKind::Matrix:
        si = matrix_view(built.dimensions[0], built.dimensions[1], true);
        break;
      default:
        si = array_view(built.dimensions, ViewKind::Flat, true);
        break;
    }
    si.param_free = true;
    return Val{slot, false, si, owning_layout(si)};
  }

  // Registered slice/view selections: the shared resolver maps result
  // cells to source cells over the graph's outer-major array storage and
  // performs Stan Math's own index checks. Contiguous maps keep the
  // aliasing slice layout; strided and gathered maps land on the same
  // slice/gather kernels the named branches used.
  if (const BuiltinSpec* slice = shaped(BuiltinShapePolicy::SliceView);
      slice != nullptr && !builtin_slice_is_expansion(slice->slice)) {
    // Expansion descriptors fall through to their specialized graph
    // lowerings below and in the matrix/append families: dynamic rep
    // extents, the dedicated broadcast kernels, and append_array's
    // data-value observations have no cell-map equivalent.
    actuals.require_arity(slice->arity);
    Val a = actuals.at(0).value();
    std::vector<int64_t> indexes;
    indexes.reserve(e.args.size() - 1);
    const std::string what = e.name + " index";
    for (size_t k = 1; k < e.args.size(); ++k)
      indexes.push_back(actuals.at(k).require_constant_int(what.c_str()));
    BuiltinSliceMap map;
    try {
      map = builtin_slice_map(*slice, builtin_argument_shape(e.args[0], a),
                              indexes, SliceStorageOrder::OuterMajor);
    } catch (const std::invalid_argument& error) {
      fail(e.name + ": " + error.what(), e.raw);
    } catch (const std::logic_error& error) {
      const bool along_vector = (slice->slice == BuiltinSlice::Head ||
                                 slice->slice == BuiltinSlice::Tail ||
                                 slice->slice == BuiltinSlice::Segment) &&
                                (is_vector(a.si) || is_row_vector(a.si));
      const int64_t length = indexes.back();
      if (!along_vector || length < 0) throw;
      emit_error(dynamic_cast<const std::out_of_range*>(&error)
                     ? MessageError::OutOfRange
                     : MessageError::Domain,
                 error.what());
      SlotInfo si = view_of(
          mir::UnsizedView{0, is_vector(a.si) ? mir::UnsizedLeaf::Vector
                                              : mir::UnsizedLeaf::RowVector});
      Val placeholder{add_slot(length, false), false, si, owning_layout(si)};
      out.fills.emplace_back(
          placeholder.slot,
          std::vector<double>(length,
                              std::numeric_limits<double>::quiet_NaN()));
      return placeholder;
    }
    SlotInfo si;
    switch (map.result.container) {
      case FunctionContainerKind::Vector:
        si = view_of(mir::UnsizedView{0, mir::UnsizedLeaf::Vector});
        break;
      case FunctionContainerKind::RowVector:
        si = view_of(mir::UnsizedView{0, mir::UnsizedLeaf::RowVector});
        break;
      case FunctionContainerKind::Matrix:
        si = matrix_view(map.result.dimensions[0], map.result.dimensions[1]);
        break;
      case FunctionContainerKind::Array:
        si = array_view(map.result.dimensions,
                        function_view_kind(map.result.array_leaf));
        break;
      default:
        break;
    }
    si.param_free = a.si.param_free;
    switch (map.kind) {
      case BuiltinSliceMap::Kind::Contiguous:
        // A reshape's identity map is a relabelling of the same slot:
        // no instruction, as the named branches always lowered these. A
        // whole-container transpose spelling and to_matrix on an
        // already-matching matrix keep the source's layout provenance;
        // the other reshapes historically restarted at lane zero.
        if (builtin_slice_is_reshape(slice->slice)) {
          const bool preserves_view = slice->slice == BuiltinSlice::Transpose ||
                                      (slice->slice == BuiltinSlice::ToMatrix &&
                                       slice->arity == 1 && is_matrix(a.si));
          return Val{a.slot, a.autodiff, si,
                     preserves_view ? a.layout : owning_layout(si)};
        }
        return with_layout(
            emit_value(OP_SLICE, {a}, map.count, si,
                       {checked_immediate(map.offset, e.name + " offset")}),
            contiguous_layout(a, map.offset, e.name));
      case BuiltinSliceMap::Kind::Strided:
        return with_layout(
            emit_value(OP_SLICE_STRIDED, {a}, map.count, si,
                       {checked_immediate(map.offset, e.name + " offset"),
                        checked_immediate(map.stride, e.name + " stride")}),
            ExpressionLayout::scalar());
      case BuiltinSliceMap::Kind::Transpose: {
        // The native transpose kernel; idata names the source's rows and
        // columns, which are the result's columns and rows.
        const int source_rows =
            checked_immediate(map.result.dimensions[1], e.name + " rows");
        const int source_cols =
            checked_immediate(map.result.dimensions[0], e.name + " cols");
        const ExpressionLayout layout = slice->slice == BuiltinSlice::Transpose
                                            ? ExpressionLayout::unknown()
                                            : owning_layout(si);
        return with_layout(emit_value(OP_TRANSPOSE, {a}, map.count, si,
                                      {source_rows, source_cols}),
                           layout);
      }
      case BuiltinSliceMap::Kind::Gather:
        break;
    }
    std::vector<int> gather;
    gather.reserve(map.gather.size());
    for (const int64_t source : map.gather)
      gather.push_back(checked_immediate(source, e.name + " gather offset"));
    return with_layout(emit_value(OP_GATHER, {a}, map.count, si, gather),
                       ExpressionLayout::scalar());
  }

  // Registered paired reductions: two equal-length containers (or one,
  // paired with itself) folded to one scalar through the dot kernel.
  // squared_distance subtracts first: two kernels that already carry
  // native adjoints, so no new opcode. Neither form goes through
  // shape_of -- the language pairs a vector with a row_vector here, and
  // the only thing the difference could change, element order, is the
  // same on both sides because a length is all either view carries.
  if (const BuiltinSpec* paired = shaped(BuiltinShapePolicy::PairedReduction)) {
    actuals.require_arity(paired->arity);
    Val a = actuals.at(0).value();
    Val b = paired->arity == 2 ? actuals.at(1).value() : a;
    (void)resolved_builtin_layout(
        e, *paired,
        paired->arity == 2 ? std::vector<Val>{a, b} : std::vector<Val>{a});
    if (paired->difference) {
      const int64_t la = g.slots[a.slot].len;
      SlotInfo si;
      si.param_free = a.si.param_free && b.si.param_free;
      if (la > 1) si.kind = ViewKind::Vector;
      Val d = with_layout(emit_value(OP_SUB, {a, b}, la, si),
                          elementwise_layout({a, b}));
      return with_layout(emit_value(OP_DOT, {d, d}, 1),
                         ExpressionLayout::scalar());
    }
    Val result = emit_value(OP_DOT, {a, b}, 1);
    // The Matrix<var> dot_self overload sums squares in source order and
    // contributes (2 * seed) * x once, unlike a two-input dot product.
    if (paired->arity == 1 && a.autodiff && !in_write_array &&
        mir::eigen_leaf(e.args[0]))
      g.ops.back().variant = 1;
    return with_layout(result, ExpressionLayout::scalar());
  }

  // Registered grouped reductions: one dot per column or row through the
  // shared kernel, whose in-order accumulation matches the AoS
  // reverse-mode overloads CmdStan's model block instantiates (the old
  // ones-vector GEMM lowering grouped by Eigen's product packets instead).
  if (const BuiltinSpec* grouped =
          shaped(BuiltinShapePolicy::GroupedReduction)) {
    actuals.require_arity(grouped->arity);
    Val a = actuals.at(0).value();
    Val b = grouped->arity == 2 ? actuals.at(1).value() : a;
    BuiltinGroupedDotMap map;
    try {
      map = builtin_grouped_dot_map(
          *grouped, builtin_argument_shape(e.args[0], a),
          builtin_argument_shape(e.args[grouped->arity == 2 ? 1 : 0], b));
    } catch (const std::invalid_argument& error) {
      fail(e.name + ": " + error.what(), e.raw);
    }
    SlotInfo si = view_of(mir::UnsizedView{
        0, map.result.container == FunctionContainerKind::RowVector
               ? mir::UnsizedLeaf::RowVector
               : mir::UnsizedLeaf::Vector});
    si.param_free = a.si.param_free && b.si.param_free;
    return with_layout(
        emit_value(OP_GROUP_DOT, {a, b}, map.groups, si,
                   {checked_immediate(map.groups, "grouped dot groups"),
                    checked_immediate(map.width, "grouped dot width"),
                    checked_immediate(map.group_stride, "grouped dot stride"),
                    checked_immediate(map.cell_stride, "grouped dot stride")}),
        owning_layout(si));
  }

  // Registered matrix operations: one dedicated kernel per name, with the
  // shared resolver supplying the shape checks, the idata block, and the
  // shape half of the variant; the autodiff half comes from the emitted
  // value, the same bit the named branches always stamped.
  if (const BuiltinSpec* matrix = shaped(BuiltinShapePolicy::MatrixOp))
    return lower_matrix_op(e, actuals, *matrix);

  // Registered reductions: one container argument, one scalar result,
  // through the registry-declared kernel. Resolution by name and arity
  // tolerates hand-built MIR without numeric metadata. sum keeps its
  // integer-surface and runtime-extent specializations here; prod, min,
  // and max stay below on their provenance-aware phased lowerings.
  if (const BuiltinSpec* reduction = shaped(BuiltinShapePolicy::Reduction);
      reduction != nullptr) {
    if (e.name == "sum") {
      const bool int_surface =
          e.unsized.leaf == mir::UnsizedLeaf::Int ||
          (!e.args.empty() && e.args[0].unsized.leaf == mir::UnsizedLeaf::Int);
      if (int_surface && bounded_output)
        return lower_runtime_int_sum(e, actuals);
      if (int_surface && write_array_unregioned()) {
        if (runtime_int_sum_candidate(e) ||
            (is_int_sum_surface(e) && e.args[0].kind != mir::Expr::Var))
          return lower_runtime_int_sum(e, actuals);
        if (!is_int_sum_surface(e, true))
          fail(
              "runtime integer sum needs one one-dimensional int-array "
              "argument and a scalar int result",
              e.raw);
        // A param-free named array retains the legacy OP_SUM_VEC/fold path.
      }
    }
    actuals.require_arity(1);
    Val a = actuals.at(0).value();
    (void)resolved_builtin_layout(e, *reduction, std::vector<Val>{a});
    const bool grouped_sum =
        reduction->opcode == OP_SUM_VEC || reduction->opcode == OP_MEAN;
    const bool eigen_value =
        mir::eigen_leaf(e.args[0]) && e.args[0].unsized.depth == 0;
    if (grouped_sum && (!a.autodiff || in_write_array) &&
        (eigen_value || reduction->opcode == OP_MEAN)) {
      // Stan Math's mean maps a std::vector<double> as an aligned Eigen
      // vector, while its sum of one adds in order.
      const ReductionGrouping grouping = eigen_value
                                             ? reduction_grouping(a, false)
                                             : ReductionGrouping::Packet;
      Val result = emit_value(reduction->opcode, {a}, 1, {},
                              reduction_phase_idata(a, grouping, e.name));
      const SumGrouping sum =
          grouping == ReductionGrouping::Packet   ? SumGrouping::Packet
          : grouping == ReductionGrouping::Phased ? SumGrouping::Phased
                                                  : SumGrouping::InOrder;
      g.ops.back().variant = static_cast<uint8_t>(sum);
      return with_layout(result, ExpressionLayout::scalar());
    }
    Val result = emit_value(reduction->opcode, {a}, 1);
    if (reduction->opcode == OP_VARIANCE && e.args[0].unsized.depth == 1 &&
        a.autodiff && !in_write_array)
      g.ops.back().variant = kVarianceOfVarArray;
    return with_layout(result, ExpressionLayout::scalar());
  }

  if (builtin != nullptr && builtin->arity == 1 &&
      (builtin->shape == BuiltinShapePolicy::Elementwise ||
       builtin->shape == BuiltinShapePolicy::WholeValue) &&
      !(builtin->ordering != BuiltinOrdering::None &&
        builtin->result == FunctionArgumentKind::Integer)) {
    actuals.require_arity(1);
    Val a = actuals.at(0).value();
    if (builtin->shape == BuiltinShapePolicy::Elementwise &&
        builtin->arguments[0] == BuiltinArgumentKind::Real && is_scalar(a) &&
        mir::language_scalar(e.args[0]) && !has_runtime_shape(a)) {
      SlotInfo si = a.si;
      stamp_kind(&si, e.unsized);
      si.param_free = a.si.param_free;
      return with_layout(emit_value(builtin->opcode, {a}, 1, si),
                         ExpressionLayout::scalar());
    }
    const BuiltinLayout resolved =
        resolved_builtin_layout(e, *builtin, std::vector<Val>{a});
    SlotInfo si = a.si;
    // Every registered unary preserves its complete logical result view.
    // Whole-value kernels such as softmax and cumulative_sum can themselves
    // be vectorized over arrays, including one-lane leaves, so rebuilding a
    // view from the shallow MIR result spelling would discard outer axes.
    if (mir::is_unsized(e, mir::UnsizedLeaf::Matrix) && !is_matrix(si))
      fail(e.name + ": matrix result has unknown logical extents", e.raw);
    stamp_kind(&si, e.unsized);
    si.param_free = a.si.param_free;
    // These functions return freshly allocated Eigen containers. Their
    // result starts at lane zero independently of the input's provenance;
    // the other unary operations are elementwise evaluator expressions.
    const ExpressionLayout layout =
        builtin->shape != BuiltinShapePolicy::WholeValue
            ? elementwise_layout({a})
            : owning_layout(si);
    return with_layout(
        emit_value(
            builtin->opcode, {a}, g.slots[a.slot].len, si,
            resolved.groups < 0
                ? std::vector<int>{}
                : std::vector<int>{checked_immediate(resolved.groups,
                                                     "softmax groups"),
                                   checked_immediate(resolved.group_width,
                                                     "softmax width"),
                                   0}),
        layout);
  }
  // plus, and its operator spelling, are the identity on every shape.
  if (e.name == "PPlus__" || (e.name == "plus" && e.args.size() == 1)) {
    actuals.require_arity(1);
    return actuals.at(0).value();
  }
  if (e.name == "min" || e.name == "max") {
    // Preserve the construction-time path for well-formed data-only
    // extrema, including the scalar two-argument overload.  Dynamic
    // lowering now uses the lowered argument's layout rather than
    // re-deriving its provenance from MIR syntax.
    if (e.args.size() == 1 || e.args.size() == 2)
      if (auto v = fold_const(e)) return *v;
    // Stan Math rejects an empty int array when the call runs, so a model
    // that never reaches the call still loads.
    if (e.args.size() == 1 && e.args[0].unsized.leaf == mir::UnsizedLeaf::Int &&
        e.args[0].unsized.depth == 1 &&
        g.slots[actuals.at(0).value().slot].len == 0) {
      try {
        (void)(e.name == "min" ? stan::math::min(std::vector<int>{})
                               : stan::math::max(std::vector<int>{}));
      } catch (const std::invalid_argument& error) {
        emit_error(MessageError::InvalidArgument, error.what());
      }
      return constant(0.0);
    }
    const mir::ExtremaCall call = mir::extrema_call(e);
    if (call.kind == mir::ExtremaKind::Legacy)
      fail("min/max expression surface is not supported", e.raw);
    return call.surface == mir::ExtremaSurface::IntPair
               ? lower_extrema_pair(e, actuals, call.kind)
               : lower_extrema_reduction(e, actuals, call);
  }
  if (e.name == "prod") {
    // Preserve the pre-existing construction-time behavior for data-only
    // products. Dynamic products use OP_PROD_VEC in either graph.
    if (auto v = fold_const(e)) return *v;
    if (e.args.size() != 1 || !mir::is_unsized(e, mir::UnsizedLeaf::Real) ||
        e.unsized.leaf != mir::UnsizedLeaf::Real || e.unsized.depth != 0)
      fail("prod needs exactly one scalar-real result", e.raw);
    actuals.require_arity(1);
    Val a = actuals.at(0).value();
    if (!is_vector(a.si) && !is_row_vector(a.si))
      fail("prod needs a vector or row-vector argument", e.raw);
    // Stan Math's product of an empty container is 1.
    if (g.slots[a.slot].len == 0) return constant(1.0);
    const bool active = a.autodiff && !in_write_array;
    const ReductionGrouping grouping = reduction_grouping(a, active);
    if (grouping == ReductionGrouping::Unknown)
      fail("prod expression grouping is not native", e.raw);
    Val result =
        with_layout(emit_value(OP_PROD_VEC, {a}, 1, {},
                               reduction_phase_idata(a, grouping, "prod")),
                    ExpressionLayout::scalar());
    // The active bit already selects scalar Matrix<var> traversal. Keep
    // the explicit scalar bit for inactive strided/gathered values so the
    // established active-vector variant remains 2.
    const bool scalar = grouping == ReductionGrouping::Scalar && !active;
    const bool phased = grouping == ReductionGrouping::Phased;
    g.ops.back().variant = static_cast<uint8_t>(
        (scalar ? 1u : 0u) | (active ? 2u : 0u) | (phased ? 4u : 0u));
    return result;
  }
  if (e.name == "rep_vector" || e.name == "rep_row_vector") {
    actuals.require_arity(2);
    Val a = actuals.at(0).value();
    if (region_current && needs_runtime_value(actuals.at(1).expr())) {
      const auto range = region_range(actuals.at(1).expr());
      if (!range || range->hi < 0)
        fail(e.name + ": runtime extent needs a finite capacity", e.raw);
      Val extent = actuals.at(1).value();
      if (!is_scalar(extent) || extent.autodiff)
        fail(e.name + ": runtime extent must be a data integer", e.raw);
      Val result = emit_value(OP_REP_VEC_DYNAMIC, {a, extent}, range->hi,
                              view_of(e.unsized));
      result.runtime_dims = {extent.slot};
      return with_layout(result, owning_layout(view_of(e.unsized)));
    }
    const long n = actuals.at(1).require_constant_int("rep_vector extent");
    return with_layout(emit_value(OP_REP_VEC, {a}, n, view_of(e.unsized)),
                       owning_layout(view_of(e.unsized)));
  }
  if (e.name == "rep_array" && e.args.size() >= 2 && e.args.size() <= 4) {
    // The element keeps its shape; rep_array prepends up to three outer
    // dimensions and tiles the element buffer once per outer cell. That
    // is a gather that walks 0..w-1 repeatedly.
    actuals.require_arity(2, 4);
    Val a = actuals.at(0).value();
    const int64_t w = g.slots[a.slot].len;
    std::vector<int64_t> dims;
    for (size_t k = 1; k < e.args.size(); ++k)
      dims.push_back(actuals.at(k).require_constant_int("rep_array extent"));
    const int64_t copies = checked_container_size(dims, e.name);
    ViewKind leaf = ViewKind::Flat;
    if (is_matrix(a.si)) {
      dims.push_back(a.si.rows);
      dims.push_back(a.si.cols);
      leaf = ViewKind::Matrix;
    } else if (is_vector(a.si)) {
      dims.push_back(w);
      leaf = ViewKind::Vector;
    } else if (is_row_vector(a.si)) {
      dims.push_back(w);
      leaf = ViewKind::RowVector;
    } else if (is_array(a.si)) {
      const ArrayShape& sh = array_shape(a.si);
      dims.insert(dims.end(), sh.dims.begin(), sh.dims.end());
      leaf = sh.leaf;
    }
    const int64_t size = checked_container_size({copies, w}, e.name);
    std::vector<int> gather;
    gather.reserve((size_t)size);
    for (int64_t k = 0; k < size; ++k)
      gather.push_back(checked_immediate(k % w, "rep_array gather offset"));
    const SlotInfo result_si = array_view(dims, leaf, a.si.param_free);
    return with_layout(emit_value(OP_GATHER, {a}, size, result_si, gather),
                       owning_layout(result_si));
  }
  if (e.name == "log_mix" && e.args.size() == 3) {
    Val a = actuals.at(0).value();
    Val b = actuals.at(1).value();
    Val c = actuals.at(2).value();
    return with_layout(emit_value(OP_LOG_MIX, {a, b, c}, 1),
                       ExpressionLayout::scalar());
  }
  if (e.name == "csr_matrix_times_vector" && e.args.size() == 6) {
    actuals.require_arity(6);
    const int64_t rows = actuals.at(0).require_constant_int("csr rows");
    const int64_t cols = actuals.at(1).require_constant_int("csr columns");
    if (rows <= 0 || cols <= 0)
      fail(e.name + ": row and column counts must be positive", e.raw);
    Val weights = actuals.at(2).value();
    Val vector = actuals.at(5).value();
    if (!is_vector(weights.si) || !is_vector(vector.si))
      fail(e.name + ": w and b must be vectors", e.raw);
    if (g.slots[vector.slot].len != cols)
      fail(e.name + ": column count does not match vector size", e.raw);
    const std::vector<int> columns =
        actuals.at(3).require_constant_ints("csr columns");
    const std::vector<int> starts =
        actuals.at(4).require_constant_ints("csr row starts");
    const int64_t nnz = g.slots[weights.slot].len;
    if ((int64_t)columns.size() != nnz)
      fail(e.name + ": w and v sizes differ", e.raw);
    if ((int64_t)starts.size() != rows + 1 || starts.front() != 1 ||
        starts.back() != nnz + 1)
      fail(e.name + ": u does not describe the requested rows", e.raw);
    for (int column : columns)
      if (column < 1 || column > cols)
        fail(e.name + ": v contains an out-of-range column", e.raw);

    std::vector<int> offsets;
    offsets.reserve((size_t)rows + 1);
    for (int64_t row = 0; row < rows; ++row) {
      const int64_t begin = starts[(size_t)row] - 1;
      const int64_t end = starts[(size_t)row + 1] - 1;
      if (begin < 0 || end < begin || end > nnz)
        fail(e.name + ": u is not monotone or is out of range", e.raw);
      offsets.push_back(checked_immediate(begin, "csr row offset"));
    }
    offsets.push_back(checked_immediate(nnz, "csr row offset"));

    if (nnz == 0)
      return with_layout(
          emit_value(OP_REP_VEC, {constant(0.0)}, rows,
                     view_of(mir::UnsizedView{0, mir::UnsizedLeaf::Vector})),
          owning_layout(
              view_of(mir::UnsizedView{0, mir::UnsizedLeaf::Vector})));
    std::vector<int> gather;
    gather.reserve((size_t)nnz);
    for (int column : columns) gather.push_back(column - 1);
    Val picked = emit_value(
        OP_GATHER, {vector}, nnz,
        view_of(mir::UnsizedView{0, mir::UnsizedLeaf::Vector}), gather);
    Val products = with_layout(
        emit_value(OP_MUL, {weights, picked}, nnz,
                   view_of(mir::UnsizedView{0, mir::UnsizedLeaf::Vector})),
        elementwise_layout({weights, picked}));
    return with_layout(
        emit_value(OP_SEGMENT_SUM, {products}, rows,
                   view_of(mir::UnsizedView{0, mir::UnsizedLeaf::Vector}),
                   offsets),
        owning_layout(view_of(mir::UnsizedView{0, mir::UnsizedLeaf::Vector})));
  }
  if (e.name == "csr_to_dense_matrix" && e.args.size() == 5) {
    actuals.require_arity(5);
    const int64_t rows = actuals.at(0).require_constant_int("csr rows");
    const int64_t cols = actuals.at(1).require_constant_int("csr columns");
    if (rows <= 0 || cols <= 0)
      fail(e.name + ": row and column counts must be positive", e.raw);
    Val weights = actuals.at(2).value();
    if (!is_vector(weights.si)) fail(e.name + ": w must be a vector", e.raw);
    const std::vector<int> columns =
        actuals.at(3).require_constant_ints("csr columns");
    const std::vector<int> starts =
        actuals.at(4).require_constant_ints("csr row starts");
    const int64_t nnz = g.slots[weights.slot].len;
    if ((int64_t)columns.size() != nnz)
      fail(e.name + ": w and v sizes differ", e.raw);
    if ((int64_t)starts.size() != rows + 1 || starts.front() != 1 ||
        starts.back() != nnz + 1)
      fail(e.name + ": u does not describe the requested rows", e.raw);
    const SlotInfo si = matrix_view(rows, cols);
    if (nnz == 0)
      return with_layout(emit_value(OP_REP_MAT, {constant(0.0)}, rows * cols,
                                    si, {(int)rows, (int)cols, 0}),
                         owning_layout(si));
    std::vector<int> gather((size_t)(rows * cols),
                            checked_immediate(nnz, "csr entry"));
    for (int64_t row = 0; row < rows; ++row) {
      const int64_t begin = starts[(size_t)row] - 1;
      const int64_t end = starts[(size_t)row + 1] - 1;
      if (begin < 0 || end < begin || end > nnz)
        fail(e.name + ": u is not monotone or is out of range", e.raw);
      for (int64_t k = begin; k < end; ++k) {
        const int column = columns[(size_t)k];
        if (column < 1 || column > cols)
          fail(e.name + ": v contains an out-of-range column", e.raw);
        gather[(size_t)((column - 1) * rows + row)] =
            checked_immediate(k, "csr entry");
      }
    }
    Val padded =
        emit_value(OP_CONCAT2, {weights, constant(0.0)}, nnz + 1,
                   view_of(mir::UnsizedView{0, mir::UnsizedLeaf::Vector}));
    return with_layout(emit_value(OP_GATHER, {padded}, rows * cols, si, gather),
                       owning_layout(si));
  }

  return std::nullopt;
}

// Matrix shape and algebra: transposes, reshapes, factorizations,
// slices, and concatenations.
std::optional<Lowering::Val> Lowering::lower_matrix_fn(const mir::Expr& e,
                                                       CallArguments& actuals) {
  if (e.name == "tcrossprod" && e.args.size() == 1) {
    Val a = actuals.at(0).value();
    if (!is_matrix(a.si)) fail("tcrossprod: needs a matrix", e.raw);
    SlotInfo transpose_si = matrix_view(a.si.cols, a.si.rows, a.si.param_free);
    Val transpose =
        with_layout(emit_value(OP_TRANSPOSE, {a}, g.slots[a.slot].len,
                               transpose_si, {(int)a.si.rows, (int)a.si.cols}),
                    a.layout);
    SlotInfo si = matrix_view(a.si.rows, a.si.rows, a.si.param_free);
    return with_layout(
        emit_value(OP_GEMM, {a, transpose}, a.si.rows * a.si.rows, si,
                   {(int)a.si.rows, (int)a.si.cols, (int)a.si.rows}),
        owning_layout(si));
  }
  if ((e.name == "diag_pre_multiply" || e.name == "diag_post_multiply") &&
      e.args.size() == 2) {
    // diag_pre_multiply(v, M) = diag_matrix(v) * M (and the mirror);
    // the explicit zeros contribute exactly nothing to each sum.
    const bool pre = e.name.find("_pre_") != std::string::npos;
    Val v = actuals.at(pre ? 0 : 1).value();
    Val m = actuals.at(pre ? 1 : 0).value();
    const int64_t n = g.slots[v.slot].len;
    SlotInfo dsi = matrix_view(n, n, v.si.param_free);
    Val d = with_layout(emit_value(OP_DIAG_MATRIX, {v}, n * n, dsi),
                        owning_layout(dsi));
    Val a = pre ? d : m, b = pre ? m : d;
    SlotInfo si = matrix_view(a.si.rows, b.si.cols);
    return with_layout(
        emit_value(OP_GEMM, {a, b}, si.rows * si.cols, si,
                   {(int)a.si.rows, (int)a.si.cols, (int)b.si.cols}),
        owning_layout(si));
  }
  if (e.name == "rep_matrix") {
    SlotInfo si;
    if (e.args.size() == 3) {
      Val x = actuals.at(0).value();  // scalar fill
      const long R = actuals.at(1).require_constant_int("rep_matrix rows");
      const long C = actuals.at(2).require_constant_int("rep_matrix cols");
      si = matrix_view(R, C);
      return with_layout(
          emit_value(OP_REP_MAT, {x}, R * C, si, {(int)R, (int)C, 0}),
          owning_layout(si));
    }
    if (e.args.size() == 2) {
      Val v = actuals.at(0).value();
      const long n = actuals.at(1).require_constant_int("rep_matrix extent");
      const bool rowvec =
          mir::is_unsized(actuals.at(0).expr(), mir::UnsizedLeaf::RowVector);
      const long R = rowvec ? n : g.slots[v.slot].len;
      const long C = rowvec ? g.slots[v.slot].len : n;
      si = matrix_view(R, C);
      return with_layout(emit_value(OP_REP_MAT, {v}, R * C, si,
                                    {(int)R, (int)C, rowvec ? 2 : 1}),
                         owning_layout(si));
    }
    fail("rep_matrix arity", e.raw);
  }
  if (const std::optional<GpCov> gp = gp_cov_family(e.name);
      gp && ((int)e.args.size() == 1 + gp_cov_hyperparameters(*gp) ||
             (int)e.args.size() == 2 + gp_cov_hyperparameters(*gp))) {
    const bool cross = (int)e.args.size() == 2 + gp_cov_hyperparameters(*gp);
    const int h = cross ? 2 : 1;
    Val x = actuals.at(0).value();
    Val alpha = actuals.at(h).value();
    Val rho = actuals.at(h + 1).value();
    // x may be data or a parameter: gp_cov_bwd rebuilds the points from
    // the promoted input, so a parameter x gets its adjoints too.
    // x is array[N] real (D == 1) or array[N] vector[D], stored
    // array-major, so N and D fall out of the declared dims.
    const auto points = [&](const Val& v) -> std::pair<int64_t, int64_t> {
      if (is_array(v.si) && array_shape(v.si).dims.size() == 2)
        return {array_shape(v.si).dims[0], array_shape(v.si).dims[1]};
      return {g.slots[v.slot].len, 1};
    };
    const auto [N, D] = points(x);
    std::optional<Val> x2;
    int64_t M = N;
    if (cross) {
      x2 = actuals.at(1).value();
      const auto [M2, D2] = points(*x2);
      if (D2 != D)
        fail(e.name + ": the two location arrays need the same dimension",
             e.raw);
      M = M2;
    }
    std::vector<int> idata = {(int)N, (int)D};
    if (cross) idata.push_back((int)M);
    SlotInfo si = matrix_view(N, M);
    const bool periodic = *gp == kGpPeriodic;
    Val v = cross ? (periodic ? emit_value(OP_GP_COV,
                                           {x, *x2, alpha, rho,
                                            actuals.at(h + 2).value()},
                                           N * M, si, idata)
                              : emit_value(OP_GP_COV, {x, *x2, alpha, rho},
                                           N * M, si, idata))
            : periodic
                ? emit_value(OP_GP_COV, {x, alpha, rho, actuals.at(3).value()},
                             N * N, si, idata)
                : emit_value(OP_GP_COV, {x, alpha, rho}, N * N, si, idata);
    // The declared type picks the overload: array[1] real with D == 1 is
    // still the per-dimension form, which rounds differently.
    const bool per_dimension =
        e.args[h + 1].unsized.depth == 1 || g.slots[rho.slot].len != 1;
    if (per_dimension && periodic)
      fail(e.name + ": the length scale must be a scalar", e.raw);
    g.ops.back().variant = GpCovMode{*gp, per_dimension, cross}.byte();
    return with_layout(v, owning_layout(si));
  }
  if (e.name == "quad_form_diag" && e.args.size() == 2) {
    // quad_form_diag(M, v) = diag(v) * M * diag(v).
    Val m = actuals.at(0).value();
    Val v = actuals.at(1).value();
    if (!is_matrix(m.si)) fail("quad_form_diag: needs a matrix", e.raw);
    const int64_t n = g.slots[v.slot].len;
    SlotInfo dsi = matrix_view(n, n, v.si.param_free);
    Val d = with_layout(emit_value(OP_DIAG_MATRIX, {v}, n * n, dsi),
                        owning_layout(dsi));
    SlotInfo si = matrix_view(n, n);
    Val left = with_layout(
        emit_value(OP_GEMM, {d, m}, n * n, si, {(int)n, (int)n, (int)n}),
        owning_layout(si));
    return with_layout(
        emit_value(OP_GEMM, {left, d}, n * n, si, {(int)n, (int)n, (int)n}),
        owning_layout(si));
  }

  if ((e.name == "append_row" || e.name == "append_col") &&
      e.args.size() == 2) {
    Val a = actuals.at(0).value();
    Val b = actuals.at(1).value();
    const int64_t la = g.slots[a.slot].len, lb = g.slots[b.slot].len;
    const LogicalDims da = logical_dims(a.si, la, e.name);
    const LogicalDims db = logical_dims(b.si, lb, e.name);
    if (e.name == "append_col") {
      if (da.rows != db.rows) fail("append_col row mismatch", e.raw);
      const LogicalDims out_dims{da.rows, da.cols + db.cols};
      const SlotInfo si = view_for_dims(e.unsized, out_dims);
      // Every supported value is column-major under this logical view;
      // adding columns is therefore always a contiguous concatenation.
      return with_layout(emit_value(OP_CONCAT2, {a, b}, la + lb, si),
                         owning_layout(si));
    }
    if (da.cols != db.cols) fail("append_row column mismatch", e.raw);
    const LogicalDims out_dims{da.rows + db.rows, da.cols};
    const SlotInfo si = view_for_dims(e.unsized, out_dims);
    if (out_dims.cols == 1)
      return with_layout(emit_value(OP_CONCAT2, {a, b}, la + lb, si),
                         owning_layout(si));

    // Adding rows interleaves the two column-major operands one column at
    // a time. The same gather handles row-vectors and mixed matrix+row.
    Val cat = emit_value(OP_CONCAT2, {a, b}, la + lb, {});
    std::vector<int> idx;
    idx.reserve((size_t)(la + lb));
    for (int64_t j = 0; j < out_dims.cols; ++j) {
      for (int64_t i = 0; i < da.rows; ++i)
        idx.push_back((int)(j * da.rows + i));
      for (int64_t i = 0; i < db.rows; ++i)
        idx.push_back((int)(la + j * db.rows + i));
    }
    return with_layout(emit_value(OP_GATHER, {cat}, la + lb, si, idx),
                       owning_layout(si));
  }
  return std::nullopt;
}

}  // namespace lower_detail
}  // namespace stanli
